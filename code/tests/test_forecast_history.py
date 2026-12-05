# -*- coding: utf-8 -*-
import json
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import ANY, patch

import numpy as np
import pandas as pd

import modules.forecast_engine as forecast_engine
from modules.annual_forecast import ANNUAL_FORECAST_MODE, prepare_annual_features
from modules.forecast_engine import (
    CRU_SOURCE_VERSION, LongTermValidator, StandardForecaster, read_prediction_csv, read_validation_csv,
)
from modules.forecast_metrics import (
    calculate_climatology_comparison, calculate_forecast_metrics, paired_predictions, station_month_climatology,
)
from modules.monthly_features import create_forecast_features, prepare_forecast_period, select_model_rows
from modules.project_settings import cru_csv_path, forecast_filename, validation_filename
from modules.run_progress import RunProgress, run_step


class ForecastMetricsTest(unittest.TestCase):
    def test_regional_metrics_use_paired_stations_and_distinct_calendar_months(self):
        predictions = pd.DataFrame([
            ('2024-01-01', 20.0, 30.0),
            ('2024-01-01', 40.0, 30.0),
            ('2024-01-01', 0.0, 0.0),
            ('2024-01-01', np.nan, 300.0),
            ('2024-01-01', 200.0, np.nan),
            ('2024-02-01', 5.0, np.inf),
            ('2025-01-01', 10.0, 14.0),
        ], columns=['Date', 'Fact', 'Forecast'])

        regional, station = calculate_forecast_metrics(paired_predictions(predictions), 'Precip')

        self.assertEqual((regional['N'], station['N']), (2, 4))
        self.assertAlmostEqual(regional['MAE'], 2.0)
        self.assertAlmostEqual(station['MAE'], 6.0)
        self.assertAlmostEqual(regional['RMSE'], np.sqrt(8))
        self.assertAlmostEqual(station['RMSE'], np.sqrt(54))
        self.assertEqual(regional['Ед. ошибки'], 'мм')

    def test_empty_and_single_pair(self):
        predictions = pd.DataFrame({
            'Date': pd.to_datetime(['2024-01-01']),
            'Fact': [0.0],
            'Forecast': [2.0],
        })

        for metric in calculate_forecast_metrics(paired_predictions(predictions.iloc[:0]), 'DTR'):
            self.assertEqual(metric['N'], 0)
            self.assertTrue(all(np.isnan(metric[name]) for name in ['R2', 'MAE', 'RMSE']))
        for metric in calculate_forecast_metrics(paired_predictions(predictions), 'DTR'):
            self.assertEqual(metric['N'], 1)
            self.assertEqual(metric['MAE'], 2.0)
            self.assertTrue(np.isnan(metric['R2']))
            self.assertEqual(metric['Ед. ошибки'], '°C')

    def test_climatology_uses_only_prior_years_for_each_station_month_and_target(self):
        history = pd.DataFrame([
            ('A', '2018-01-01', 4., 0.),
            ('A', '2019-01-01', 6., 20.),
            ('A', '2019-06-01', 8., 9.),
            ('A', '2020-01-01', 12., 40.),
            ('A', '2020-06-01', 90., 900.),
            ('A', '2021-01-01', 99., 999.),
            ('B', '2019-01-01', np.nan, 60.),
            ('B', '2018-01-01', np.inf, np.nan),
            ('C', '2020-01-01', 1., 1.),
        ], columns=['WMO', 'Date', 'DTR', 'Precip'])
        history['Date'] = pd.to_datetime(history['Date'])
        climate = station_month_climatology(history, [2020, 2021])

        self.assertEqual(climate.loc[('A', pd.Timestamp('2020-01-01'))].tolist(), [5., 10.])
        self.assertEqual(climate.loc[('A', pd.Timestamp('2020-06-01'))].tolist(), [8., 9.])
        self.assertEqual(climate.loc[('A', pd.Timestamp('2021-01-01')), 'Precip'], 20.)
        self.assertTrue(np.isnan(climate.loc[('B', pd.Timestamp('2020-01-01')), 'DTR']))
        self.assertEqual(climate.loc[('B', pd.Timestamp('2020-01-01')), 'Precip'], 60.)
        self.assertNotIn(('C', pd.Timestamp('2020-01-01')), climate.index)

    def test_climatology_comparison_scores_the_same_finite_pairs_at_both_levels(self):
        history = pd.DataFrame([
            ('A', '2019-01-01', 0.), ('B', '2019-01-01', 14.), ('A', '2019-02-01', 10.),
            ('D', '2019-01-01', 50.), ('E', '2019-01-01', 55.), ('F', '2019-01-01', 8.),
        ], columns=['WMO', 'Date', 'Precip']).assign(DTR=np.nan)
        history['Date'] = pd.to_datetime(history['Date'])
        climate = station_month_climatology(history, [2020])
        predictions = pd.DataFrame([
            ('A', '2020-01-01', 10., 4.), ('B', '2020-01-01', 20., 24.),
            ('C', '2020-01-01', 999., 0.), ('D', '2020-01-01', np.nan, 0.),
            ('E', '2020-01-01', 90., np.nan), ('F', '2020-01-01', 90., np.inf),
            ('A', '2020-02-01', 14., 12.),
        ], columns=['WMO', 'Date', 'Fact', 'Forecast'])
        regional, station = calculate_climatology_comparison(predictions, climate, 'Precip')

        self.assertEqual((regional['N'], station['N']), (2, 3))
        self.assertEqual((regional['MAE'], regional['MAE климатологии']), (1.5, 6.))
        self.assertEqual((station['MAE'], station['MAE климатологии']), (4., 20. / 3))
        self.assertAlmostEqual(station['RMSE климатологии'], np.sqrt(152 / 3))
        self.assertAlmostEqual(regional['R2 климатологии'], -159.)
        self.assertAlmostEqual(regional['Снижение MAE, %'], 75.)
        self.assertAlmostEqual(station['Снижение MAE, %'], 40.)

        exact_climate = predictions.iloc[:1].assign(Fact=0.)
        for row in calculate_climatology_comparison(exact_climate, climate, 'Precip'):
            self.assertEqual(row['MAE климатологии'], 0.)
            self.assertTrue(np.isnan(row['Снижение MAE, %']))


class ForecastHistoryTest(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range('2022-01-01', '2024-01-01', freq='MS')
        january = dates[-1]
        self.source = pd.DataFrame(
            [("A", date, 10.0, 0.0) for date in dates if date != pd.Timestamp('2023-06-01')]
            + [("B", date, 900.0, 90.0) for date in dates if date != pd.Timestamp('2023-12-01')]
            + [("C", date, 20.0, 1.0) for date in dates[-4:]]
            + [("D", january, 900.0, 90.0)],
            columns=['WMO', 'Date', 'DTR', 'Precip'],
        )
        self.source['Year'] = self.source['Date'].dt.year
        self.source['Month'] = self.source['Date'].dt.month
        self.source['Latitude'] = 45.0
        self.source['Longitude'] = 60.0
        self.output_dir = self.enterContext(TemporaryDirectory())
        self.cru = cru_csv_path(Path(self.output_dir))
        self.cru.parent.mkdir(parents=True)
        self.source.to_csv(self.cru, index=False)

    def use_knn(self, forecaster):
        forecaster.model_classes = {'K-Neighbors': forecaster.model_classes['K-Neighbors']}
        self.enterContext(patch.object(forecaster, 'load_data', return_value=self.source))

    def run_with_cp1251_stdout(self, run, *args, **kwargs):
        with BytesIO() as buffer, TextIOWrapper(buffer, encoding='cp1251') as stream, redirect_stdout(stream):
            run(*args, **kwargs)
            stream.flush()
            return buffer.getvalue().decode('cp1251')

    def test_future_rows_require_history_but_allow_unknown_targets_and_zero_lags(self):
        forecast_date = pd.Timestamp('2024-01-01')
        features = create_forecast_features(self.source, forecast_date)
        future = features.loc[features['Date'] == forecast_date].set_index('WMO')

        self.assertTrue(future[['DTR', 'Precip']].isna().all().all())
        self.assertTrue(pd.isna(future.loc['B', 'DTR_lag_1']))
        self.assertTrue(pd.isna(future.loc['C', 'DTR_lag_12']))
        self.assertEqual(select_model_rows(future).index.tolist(), ['A'])
        self.assertEqual(future.loc['A', 'Precip_lag_1'], 0.0)
        self.assertTrue(select_model_rows(future, 'DTR').empty)

    def test_period_matches_individual_cutoffs_with_new_stations_and_missing_months(self):
        dates = pd.date_range('2023-11-01', periods=5, freq='MS')
        history, candidates = prepare_forecast_period(self.source, dates)
        for date in dates:
            with self.subTest(date=date):
                expected = create_forecast_features(self.source, date)
                for actual, reference in (
                    (history.loc[history['Date'] < date], expected.loc[expected['Date'] < date]),
                    (candidates.loc[candidates['Date'] == date], expected.loc[expected['Date'] == date]),
                ):
                    pd.testing.assert_frame_equal(
                        actual.reset_index(drop=True), reference.reset_index(drop=True),
                        check_exact=True, check_dtype=False,
                    )

    def test_meteo_keeps_one_known_indicator_for_targets_and_lags(self):
        base_dir = Path(self.output_dir)
        meteo_dir = base_dir / 'meteo_ru'
        meteo_dir.mkdir()
        (meteo_dir / 'all_steppe_data.txt').touch()
        (meteo_dir / 'stations_coords.txt').touch()
        monthly = self.source.drop(columns='Date').copy()
        january = monthly['Year'].eq(2024) & monthly['Month'].eq(1) & monthly['WMO'].eq('A')
        monthly.loc[january, 'Precip'] = None
        forecaster = StandardForecaster(base_dir, base_dir)

        with patch('modules.forecast_engine.load_monthly_meteo', return_value=monthly):
            data = forecaster.load_data('METEO_RU')

        features = forecaster.create_features(data)
        targets = features.loc[features['Year'] == 2024]
        self.assertEqual(select_model_rows(targets, 'DTR')['WMO'].tolist(), ['A'])
        self.assertTrue(select_model_rows(targets, 'Precip').empty)

        february = pd.Timestamp('2024-02-01')
        forecast = create_forecast_features(data, february)
        next_month = forecast.loc[forecast['Date'] == february].set_index('WMO').loc['A']
        self.assertEqual(next_month['DTR_lag_1'], 10.0)
        self.assertTrue(pd.isna(next_month['Precip_lag_1']))

    def test_meteo_forecast_cache_requires_calendar_coverage(self):
        forecaster = StandardForecaster(self.output_dir, self.output_dir)
        hashes = {'Input_Data_Hash': 'data', 'Forecast_Code_Hash': 'code'}
        filename = 'METEO_RU_DTR_2024.csv'
        forecast = self.source.iloc[:1].assign(
            Forecast=10.0, Fact=10.0, Model='K-Neighbors', Target_Var='DTR',
            History_Policy='complete_features',
        )
        forecast.to_csv(forecaster.output_dir / filename, index=False)

        with self.assertRaisesRegex(ValueError, 'изменились правила отбора истории'):
            forecaster._load_cached_predictions(filename, 'METEO_RU', 'DTR', hashes)
        forecaster._save_predictions(
            [forecast], filename, 'METEO_RU', hashes, source={'dataset': 'METEO_RU'}, target='DTR',
            evaluation_period=('2024-01', '2024-12'), models={},
        )
        self.assertFalse(forecaster._load_cached_predictions(filename, 'METEO_RU', 'DTR', hashes).empty)

    def test_standard_forecast_replaces_legacy_cache_and_preserves_missing_facts(self):
        forecaster = StandardForecaster(self.output_dir, self.output_dir)
        self.use_knn(forecaster)
        filename = 'CRU_CEDA_Precip_2024.csv'
        output = forecaster.output_dir / filename
        self.source.loc[(self.source['WMO'] == 'B') & (self.source['Year'] == 2024)].assign(
            Forecast=90.0, Fact=90.0, Model='K-Neighbors', Target_Var='Precip'
        ).to_csv(output, index=False)

        output_text = self.run_with_cp1251_stdout(forecaster.run, 2024, 'CRU_CEDA')

        self.assertEqual(output_text.count(
            'кандидатов: 47, допущено: 2, исключено: 45, прогнозов: 2, пар с фактом: 1'
        ), 2)
        self.assertRegex(output_text, r'Региональные месячные средние\s+1\s+месяцы\s+—\s+0\.0000')
        self.assertRegex(output_text, r'Станция — месяц\s+1\s+пары\s+—\s+0\.0000')
        self.assertEqual(output_text.count('MAE климатологии'), 2)
        results = pd.read_csv(output, parse_dates=['Date']).set_index('Date')
        january = results.loc['2024-01-01']
        self.assertEqual(january['WMO'], 'A')
        self.assertEqual(january['Fact'], 0.0)
        self.assertEqual(results.loc['2024-02-01', 'WMO'], 'A')
        self.assertTrue(pd.isna(results.loc['2024-02-01', 'Fact']))
        saved = output.read_bytes()
        with patch.object(forecaster, '_fit_predict_model', side_effect=AssertionError('CSV cache was ignored')):
            cached_output = self.run_with_cp1251_stdout(forecaster.run, 2024, 'CRU_CEDA')
        self.assertEqual(cached_output.count('[SKIP]'), 2)
        self.assertEqual(cached_output.count('MAE климатологии'), 2)
        self.assertRegex(cached_output, r'Региональные месячные средние\s+1\s+месяцы')
        self.assertRegex(cached_output, r'Станция — месяц\s+1\s+пары')
        self.assertEqual(output.read_bytes(), saved)

        with patch.object(forecaster, 'load_data', return_value=pd.DataFrame()):
            cached_only = self.run_with_cp1251_stdout(forecaster.run, 2024, 'CRU_CEDA')
        self.assertEqual(cached_only.count('[SKIP]'), 2)
        self.assertEqual(cached_only.count('Для сравнения с климатологией нужны исходные месячные ряды.'), 2)

    def test_standard_forecast_can_cache_december_separately_from_the_calendar_year(self):
        meteo_dir = Path(self.output_dir) / 'meteo_ru'
        meteo_dir.mkdir()
        (meteo_dir / 'all_steppe_data.txt').touch()
        (meteo_dir / 'stations_coords.txt').touch()
        forecaster = StandardForecaster(self.output_dir, self.output_dir)
        self.use_knn(forecaster)
        for target in ('DTR', 'Precip'):
            forecaster.model_parameters('K-Neighbors', target, 'METEO_RU')['n_neighbors'] = 3
        self.run_with_cp1251_stdout(forecaster.run, 2024, 'METEO_RU')
        annual_csv = forecaster.output_dir / 'METEO_RU_Precip_2024.csv'
        annual_contents = annual_csv.read_bytes()

        with patch.object(forecaster, '_fit_predict_model', wraps=forecaster._fit_predict_model) as fit:
            self.run_with_cp1251_stdout(forecaster.run, 2023, 'METEO_RU', target_month=12)
        self.assertEqual(fit.call_count, 2)
        for call in fit.call_args_list:
            train, forecast = call.args[:2]
            self.assertTrue(train['Date'].lt('2023-12-01').all())
            self.assertTrue(forecast['Date'].eq('2023-12-01').all())

        december_csv = forecaster.output_dir / 'METEO_RU_Precip_2023-12.csv'
        december = pd.read_csv(december_csv)
        self.assertEqual(december['Date'].unique().tolist(), ['2023-12-01'])
        self.assertEqual(december['Fact'].dropna().tolist(), [0.0])
        self.assertEqual(annual_csv.read_bytes(), annual_contents)
        self.assertFalse((forecaster.output_dir / 'METEO_RU_Precip_2023.csv').exists())
        with patch.object(forecaster, '_fit_predict_model', side_effect=AssertionError('CSV cache was ignored')):
            results = self.run_with_cp1251_stdout(forecaster.run, 2023, 'METEO_RU', target_month=12)
        self.assertEqual(results.count('[SKIP]'), 2)

    def test_validation_forecasts_full_year_and_trains_only_on_completed_years(self):
        validator = LongTermValidator(self.output_dir, self.output_dir)
        validator.model_classes = {'Random Forest': validator.model_classes['Random Forest']}
        dates = pd.date_range('2020-01-01', '2025-12-01', freq='MS')
        data = pd.DataFrame({
            'Date': dates, 'WMO': 'A', 'Latitude': 45.0, 'Longitude': 60.0,
            'DTR': dates.year * 100. + dates.month, 'Precip': dates.month - 1.,
            'Year': dates.year, 'Month': dates.month,
        })
        data = pd.concat([data, data.loc[data['Date'] != '2024-06-01'].assign(WMO='B')])
        data.to_csv(self.cru, index=False)
        old_file = validator.output_dir / 'Validation_CRU_CEDA_DTR_2024-2025.csv'
        legacy = data.iloc[:1].assign(
            Forecast=10.0, Fact=10.0, Model='Random Forest', Target_Var='DTR',
            History_Policy='complete_features', Source_Version=CRU_SOURCE_VERSION,
        )
        legacy.to_csv(old_file, index=False)
        with self.assertRaisesRegex(ValueError, 'пересчитайте валидацию'):
            read_validation_csv(old_file, 'CRU_CEDA')

        changed = data.copy()
        changed.loc[changed['Year'] >= 2024, ['DTR', 'Precip']] = 999.
        before = prepare_annual_features(data, 2025).loc[lambda rows: rows['Date'].dt.year == 2024]
        after = prepare_annual_features(changed, 2025).loc[lambda rows: rows['Date'].dt.year == 2024]
        pd.testing.assert_frame_equal(before, after, check_exact=True)

        def predict(train, test, model_name, target_var, dataset_name, *, y_train, mode, timings, prepared):
            self.assertEqual(mode, ANNUAL_FORECAST_MODE)
            self.assertIsNotNone(timings)
            year = test['Date'].dt.year.unique().item()
            self.assertTrue((train['Date'].dt.year < year).all())
            months = np.tile(np.arange(1, 13), (len(train), 1))
            offset = train['Date'].dt.year.to_numpy()[:, None] * 100 if target_var == 'DTR' else -1
            np.testing.assert_array_equal(y_train, months + offset)
            np.testing.assert_array_equal(prepared[2], y_train)
            years_and_stations = set(zip(train['Date'].dt.year, train['WMO']))
            self.assertEqual((2024, 'A') in years_and_stations, year == 2025)
            self.assertNotIn((2024, 'B'), years_and_stations)
            self.assertTrue(test[target_var].isna().all())
            return np.tile(np.arange(1.0, 13.0), (len(test), 1))

        with (
            patch.object(validator, 'load_data', return_value=data),
            patch.object(validator, '_fit_predict_model', side_effect=predict) as fit_predict,
        ):
            output = self.run_with_cp1251_stdout(validator.run, 2024, 'CRU_CEDA', end_year=2025)
        self.assertEqual(fit_predict.call_count, 4)
        self.assertIn('Месячных прогнозов: 48, пар с фактом: 47', output)
        self.assertRegex(output, r'Региональные месячные средние\s+24\s+месяцы')
        self.assertRegex(output, r'Станция — месяц\s+47\s+пары')
        self.assertEqual(output.count('MAE климатологии'), 2)
        results = pd.read_csv(
            validator.output_dir / validation_filename('CRU_CEDA', 'Precip', 2024, 2025),
            parse_dates=['Date'],
        )
        self.assertEqual(results.groupby(['WMO', results['Date'].dt.year]).size().tolist(), [12] * 4)
        self.assertTrue(results.loc[results['Fact'].isna(), 'Date'].eq('2024-06-01').item())
        np.testing.assert_array_equal(results['Forecast'], results['Date'].dt.month)
        replaced = read_validation_csv(old_file, 'CRU_CEDA')
        self.assertEqual(len(replaced), 48)
        _, hashes, _ = validator._load_data_and_hashes('CRU_CEDA')
        self.assertFalse(validator._load_cached_predictions(old_file.name, 'CRU_CEDA', 'DTR', hashes).empty)
        mixed = pd.concat([replaced, legacy], ignore_index=True)
        mixed.to_csv(old_file, index=False)
        with self.assertRaisesRegex(ValueError, 'пересчитайте валидацию'):
            validator._load_cached_predictions(old_file.name, 'CRU_CEDA', 'DTR', hashes)

    def test_standard_forecast_handles_a_year_with_no_history(self):
        forecaster = StandardForecaster(self.output_dir, self.output_dir)
        self.use_knn(forecaster)

        forecaster.run(2021, 'CRU_CEDA')

        results = pd.read_csv(forecaster.output_dir / 'CRU_CEDA_DTR_2021.csv')
        self.assertTrue(results.empty)
        self.assertIn('Forecast', results.columns)

    def test_cru_cache_requires_current_source_version(self):
        validator = LongTermValidator(self.output_dir, self.output_dir)
        hashes = {'Input_Data_Hash': 'data', 'Forecast_Code_Hash': 'code'}
        filename = validation_filename('CRU_CEDA', 'DTR')
        output = validator.output_dir / filename
        forecast = self.source.iloc[:1].assign(
            Forecast=10.0, Fact=10.0, Model='K-Neighbors', Target_Var='DTR',
            History_Policy='complete_features',
        )
        old_version = forecast.assign(Source_Version='CRU TS 4.06')
        mixed = pd.concat([forecast.assign(Source_Version=CRU_SOURCE_VERSION), old_version], ignore_index=True)
        for stale in (forecast, old_version, mixed):
            stale.to_csv(output, index=False)
            with self.assertRaisesRegex(ValueError, 'требуется результат расчёта'):
                validator._load_cached_predictions(filename, 'CRU_CEDA', 'DTR', hashes)
            with self.assertRaisesRegex(ValueError, 'требуется результат расчёта'):
                read_prediction_csv(output, 'CRU_CEDA')

        validator._save_predictions(
            [forecast], filename, 'CRU_CEDA', hashes, source={'dataset': 'CRU_CEDA'}, target='DTR',
            evaluation_period=('1990-01', '2020-12'), models={},
        )
        self.assertFalse(validator._load_cached_predictions(filename, 'CRU_CEDA', 'DTR', hashes).empty)
        result = read_prediction_csv(output, 'CRU_CEDA')
        self.assertEqual(result['Source_Version'].tolist(), [CRU_SOURCE_VERSION])


class ForecastCacheFreshnessTest(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.cru = cru_csv_path(self.base)
        self.cru.parent.mkdir(parents=True)
        dates = pd.date_range('2019-01-01', '2024-12-01', freq='MS')
        self.monthly = pd.DataFrame({
            'Year': dates.year, 'Month': dates.month, 'WMO': 'A',
            'Latitude': 45.0, 'Longitude': 60.0, 'DTR': 8.0, 'Precip': 20.0,
        })
        self.monthly.to_csv(self.cru, index=False)
        meteo_dir = self.base / 'meteo_ru'
        meteo_dir.mkdir()
        days = pd.date_range('2019-01-01', '2024-12-31', freq='D')
        (meteo_dir / 'all_steppe_data.txt').write_text(
            ''.join(f'A {day.year} {day.month} {day.day} 0 0 4 8 1\n' for day in days), encoding='utf-8',
        )
        self.coords = meteo_dir / 'stations_coords.txt'
        self.coords.write_text('WMO Lat Lon\nA 45.0 60.0\n', encoding='utf-8')
        self.enterContext(redirect_stdout(StringIO()))

    def create_engines(self):
        standard = StandardForecaster(self.base, self.base)
        validator = LongTermValidator(self.base, self.base)
        for engine in (standard, validator):
            model = 'K-Neighbors'
            engine.model_classes = {model: engine.model_classes[model]}
            for dataset in ('CRU_CEDA', 'METEO_RU'):
                for target in ('DTR', 'Precip'):
                    engine.model_parameters(model, target, dataset)['n_neighbors'] = 1
        return standard, validator

    def run_engines(self, dataset, **kwargs):
        standard, validator = self.create_engines()
        log = StringIO()
        with redirect_stdout(log):
            standard.run(2024, dataset, **kwargs)
            validator.run(2024, dataset, end_year=2024, **kwargs)
        return SimpleNamespace(
            log=log.getvalue(),
            standard=standard.output_dir / forecast_filename(dataset, 'DTR', 2024),
            annual=validator.output_dir / validation_filename(dataset, 'DTR', 2024, 2024),
        )

    def test_full_run_reports_the_same_metrics_for_fresh_and_cached_forecasts(self):
        standard, validator = self.create_engines()
        logs = []
        stages = ('Помесячный прогноз', 'Годовая валидация')
        for label in ('fresh', 'cached'):
            log_path = self.base / f'{label}.txt'
            with RunProgress(log_path, stages):
                with run_step(stages[0]):
                    standard.run(2024, 'CRU_CEDA', target_month=12)
                with run_step(stages[1]):
                    validator.run(2024, 'CRU_CEDA', end_year=2024)
            logs.append(log_path.read_text(encoding='utf-8'))

        fresh, cached = logs
        fresh_metrics = [line for line in fresh.splitlines() if ' · регион MAE ' in line]
        cached_metrics = [line for line in cached.splitlines() if ' · регион MAE ' in line]
        self.assertEqual(len(fresh_metrics), 4)
        self.assertEqual(fresh_metrics, cached_metrics)
        self.assertIn('RMSE 0.0000 °C, R² —', fresh)
        self.assertIn('RMSE 0.0000 мм', fresh)
        self.assertEqual(cached.count('[SKIP]'), 4)

    def test_recalculates_after_input_changes_under_the_same_name(self):
        initial = self.run_engines('CRU_CEDA')
        self.run_engines('METEO_RU')
        self.assertEqual(self.run_engines('CRU_CEDA').log.count('[SKIP]'), 4)

        january = self.monthly['Year'].eq(2024) & self.monthly['Month'].eq(1)
        self.monthly.loc[january, 'DTR'] = 18.0
        self.monthly.to_csv(self.cru, index=False)
        updated = self.run_engines('CRU_CEDA')
        self.assertEqual(updated.log.count('изменились входные данные'), 4)
        self.assertEqual(self.run_engines('METEO_RU').log.count('[SKIP]'), 4)
        for path in (initial.standard, initial.annual):
            rows = pd.read_csv(path)
            self.assertEqual(rows.loc[rows['Date'].eq('2024-01-01'), 'Fact'].item(), 18.0)

        self.coords.write_text('WMO Lat Lon\nA 46.0 60.0\n', encoding='utf-8')
        updated_meteo = self.run_engines('METEO_RU')
        self.assertEqual(updated_meteo.log.count('изменились входные данные'), 4)
        self.assertEqual(self.run_engines('CRU_CEDA').log.count('[SKIP]'), 4)
        for path in (updated_meteo.standard, updated_meteo.annual):
            self.assertTrue(pd.read_csv(path)['Latitude'].eq(46.0).all())

    def test_shared_input_preserves_full_history_and_detects_changes_mid_run(self):
        historical = self.monthly.iloc[:1].assign(Year=1901)
        pd.concat([historical, self.monthly]).to_csv(self.cru, index=False)
        inputs = forecast_engine.MonthlyInputs(self.base)
        raw, source = inputs.raw('CRU_CEDA')
        forecast, forecast_source = inputs.forecast_snapshot('CRU_CEDA')
        self.assertEqual(raw['Year'].min(), 1901)
        self.assertEqual(forecast['Year'].min(), 2019)
        self.assertIs(source, forecast_source)
        self.assertIs(raw, inputs.raw('CRU_CEDA')[0])
        self.assertIs(forecast, inputs.forecast_snapshot('CRU_CEDA')[0])

        self.monthly.to_csv(self.cru, index=False)
        with self.assertRaisesRegex(ValueError, 'изменились во время расчёта'):
            inputs.forecast_snapshot('CRU_CEDA')
        fresh = forecast_engine.MonthlyInputs(self.base)
        self.assertNotEqual(fresh.raw('CRU_CEDA')[1]['files_sha256'], source['files_sha256'])

    def test_scales_once_for_all_models_in_monthly_and_annual_releases(self):
        standard = StandardForecaster(self.base, self.base)
        annual = LongTermValidator(self.base, self.base)
        for engine, args, kwargs in (
            (standard, (2024, 'CRU_CEDA'), {'target_month': 1}),
            (annual, (2024, 'CRU_CEDA'), {'end_year': 2024}),
        ):
            for target in ('DTR', 'Precip'):
                engine.model_parameters('K-Neighbors', target, 'CRU_CEDA')['n_neighbors'] = 1
                engine.model_parameters('Random Forest', target, 'CRU_CEDA')['n_estimators'] = 2
                engine.model_parameters('MLP Neural Network', target, 'CRU_CEDA')['max_iter'] = 2

            with (
                patch.object(forecast_engine, 'prepare_regression_inputs',
                             wraps=forecast_engine.prepare_regression_inputs) as prepare,
                patch.object(engine, '_fit_predict_model', wraps=engine._fit_predict_model) as fit,
            ):
                engine.run(*args, **kwargs)
            self.assertEqual(prepare.call_count, 2)
            self.assertEqual(fit.call_count, 6)
            for first, second, third in zip(fit.call_args_list[::3], fit.call_args_list[1::3], fit.call_args_list[2::3]):
                shared = first.kwargs['prepared']
                self.assertIs(shared, second.kwargs['prepared'])
                self.assertIs(shared, third.kwargs['prepared'])

    def test_recalculates_after_code_change_or_when_forced(self):
        source = self.base / 'monthly_features.py'
        source.write_text('LAG = 1\n', encoding='utf-8')
        before = forecast_engine.files_digest((source,))
        with patch.object(forecast_engine, 'FORECAST_CODE_HASH', before):
            result = self.run_engines('CRU_CEDA')
            self.assertEqual(self.run_engines('CRU_CEDA').log.count('[SKIP]'), 4)
            self.assertEqual(pd.read_csv(result.standard)['Forecast_Code_Hash'].iat[0], before)

        source.write_text('LAG = 2\n', encoding='utf-8')
        after = forecast_engine.files_digest((source,))
        self.assertNotEqual(before, after)
        with patch.object(forecast_engine, 'FORECAST_CODE_HASH', after):
            recalculated = self.run_engines('CRU_CEDA')
            self.assertEqual(recalculated.log.count('изменился код расчёта'), 4)
            self.assertEqual(pd.read_csv(result.standard)['Forecast_Code_Hash'].iat[0], after)
            forced = self.run_engines('CRU_CEDA', force=True)
            self.assertEqual(forced.log.count('задан --force'), 4)
            self.assertNotIn('[SKIP]', forced.log)

    def test_recalculates_legacy_csv_once(self):
        initial = self.run_engines('CRU_CEDA')
        for path in (initial.standard, initial.annual):
            pd.read_csv(path).drop(columns=['Input_Data_Hash', 'Forecast_Code_Hash']).to_csv(path, index=False)

        updated = self.run_engines('CRU_CEDA')
        self.assertEqual(updated.log.count('в CSV отсутствует поле Input_Data_Hash'), 2)
        self.assertEqual(updated.log.count('[SKIP]'), 2)
        self.assertEqual(self.run_engines('CRU_CEDA').log.count('[SKIP]'), 4)

    def test_records_training_windows_parameters_and_source_for_both_modes(self):
        result = self.run_engines('CRU_CEDA')
        for path, mode, end, examples in (
            (result.standard, 'monthly', '2023-12', 48),
            (result.annual, 'direct_annual', '2023-12', 4),
        ):
            with self.subTest(mode=mode):
                metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
                self.assertEqual(metadata['source'], {
                    'dataset': 'CRU_CEDA', 'version': CRU_SOURCE_VERSION,
                    'files_sha256': {self.cru.relative_to(self.base).as_posix(): sha256(self.cru.read_bytes()).hexdigest()},
                })
                self.assertEqual(metadata['forecast_mode'], mode)
                self.assertEqual(metadata['csv_sha256'], sha256(path.read_bytes()).hexdigest())
                model = metadata['models']['K-Neighbors']
                self.assertEqual(model['parameter_source'], 'BEST_PARAMS')
                self.assertEqual(model['parameters']['n_neighbors'], 1)
                self.assertEqual(model['training'][0], {
                    'release_month': '2024-01', 'target_start_month': '2020-01',
                    'target_end_month': end, 'examples': examples,
                })
                self.assertEqual(metadata['evaluation'], {
                    'requested_start_month': '2024-01', 'requested_end_month': '2024-12',
                    'months_with_pairs_by_model': {'K-Neighbors': [f'2024-{m:02d}' for m in range(1, 13)]},
                })

    def test_reused_cache_preserves_json_and_rebuilds_missing_or_unmatched_json(self):
        result = self.run_engines('CRU_CEDA')
        monthly = result.standard.with_suffix('.json')
        annual = result.annual.with_suffix('.json')
        saved = monthly.read_bytes()
        self.assertEqual(self.run_engines('CRU_CEDA').log.count('[SKIP]'), 4)
        self.assertEqual(monthly.read_bytes(), saved)

        monthly.unlink()
        metadata = json.loads(annual.read_text(encoding='utf-8'))
        metadata['csv_sha256'] = 'invalid'
        annual.write_text(json.dumps(metadata), encoding='utf-8')
        update = self.run_engines('CRU_CEDA')
        self.assertIn('отсутствует JSON со сведениями о расчёте', update.log)
        self.assertIn('контрольная сумма CSV не совпадает', update.log)
        self.assertEqual(update.log.count('[SKIP]'), 2)
        self.assertEqual(self.run_engines('CRU_CEDA').log.count('[SKIP]'), 4)

    def test_main_forces_all_csv_and_passes_the_available_validation_period_to_maps(self):
        import main
        from modules.visualizer import ValidationVisualizer

        self.monthly.loc[self.monthly['Year'].le(2023)].to_csv(self.cru, index=False)
        standard, validator = self.create_engines()
        old_path = validator.output_dir / validation_filename('CRU_CEDA', 'DTR', 2022, 2024)
        old_path.touch()
        with (
            patch.object(main, 'PROJECT_DIR', self.base),
            patch.object(main, 'RESULTS_DIR', self.base),
            patch.object(main.tuning_lab, 'main') as tune,
            patch.object(main, 'run_additional_stages') as stages,
            patch.object(forecast_engine, '_read_monthly_inputs', wraps=forecast_engine._read_monthly_inputs) as read_monthly,
            patch.object(main, 'VALIDATION_START_YEAR', 2022),
            patch.object(main, 'VALIDATION_END_YEAR', 2024),
            patch.object(main, 'StandardForecaster', return_value=standard),
            patch.object(main, 'LongTermValidator', return_value=validator),
            patch.object(main, 'render_forecast_outputs') as visualizer,
            redirect_stdout(StringIO()) as output,
        ):
            main.main([])
            output.truncate(0)
            output.seek(0)
            (self.base / main.MODEL_PARAMS_FILENAME).touch()
            main.main(['--force', '--lstm-cudnn'])
            stages.assert_called_with(
                force=True, inputs=ANY, build_station_map=True, geography=ANY, validation=ANY, lstm_no_cudnn=False,
            )
            tune.assert_called_once_with(['--mlp-workers', str(main.DEFAULT_MLP_WORKERS)], inputs=ANY)
            self.assertIsNot(tune.call_args.kwargs['inputs'], stages.call_args.kwargs['inputs'])
            self.assertEqual(
                [call.args[1] for call in read_monthly.call_args_list],
                ['METEO_RU', 'CRU_CEDA', 'METEO_RU', 'CRU_CEDA'],
            )

        log = output.getvalue()
        self.assertEqual(log.count('задан --force'), 12)
        self.assertNotIn('[SKIP]', log)
        validation = stages.call_args.kwargs['validation']
        self.assertEqual(validation.period('METEO_RU'), (2022, 2024))
        self.assertEqual(validation.period('CRU_CEDA'), (2022, 2023))
        self.assertIs(visualizer.call_args.kwargs['validation'], validation)

        viz = ValidationVisualizer(self.base, self.base)
        with patch('modules.validation_results.read_validation_csv', wraps=read_validation_csv) as read_csv:
            with patch.object(viz, '_plot_full_graph'), patch.object(viz, '_save_map_netcdf_and_png'):
                viz.run(start_year=2022, end_year_by_dataset={'METEO_RU': 2024, 'CRU_CEDA': 2023})
        self.assertTrue(any(call.args[0].name.endswith('2022-2023.csv') for call in read_csv.call_args_list))
        self.assertFalse(any(call.args[0] == old_path for call in read_csv.call_args_list))
