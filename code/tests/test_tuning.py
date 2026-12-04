from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from forecast_report import ForecastReporter
from modules import mlp_check, tuning_lab
from modules.annual_forecast import ANNUAL_FORECAST_MODE
from modules.forecast_engine import ForecastTimings, LongTermValidator, StandardForecaster
from modules.forecast_metrics import calculate_climatology_comparison, station_month_climatology
from modules.mlp_check import MLP, RF, compare_releases, summarize_seeds
from modules.mlp_diagnostics import MlpDiagnostics
from modules.model_parameters import (
    BEST_PARAMS, MODEL_PARAMS_FILENAME, MONTHLY_FORECAST_MODE, read_model_parameters, save_model_parameters,
)
from modules.project_settings import cru_csv_path
from modules.tuning_lab import TUNING_YEARS, parameter_candidates, prepare_tuning_splits, select_parameters


def monthly_data(first_year, last_year):
    dates = pd.date_range(f'{first_year}-01-01', f'{last_year}-12-01', freq='MS')
    return pd.DataFrame({
        'Date': dates, 'WMO': 'A', 'Latitude': 45.0, 'Longitude': 60.0,
        'Year': dates.year, 'Month': dates.month,
        'DTR': dates.year * 100. + dates.month, 'Precip': dates.month - 1.,
    })


class TuningTest(TestCase):
    def test_monthly_precipitation_tuning_averages_targets_in_millimeters(self):
        release = pd.Timestamp('2023-01-01')
        train = pd.DataFrame({'Precip': [0.0, 80.0], 'Precip_lag_1': [20.0, 20.0]})
        test = pd.DataFrame({'Date': [release], 'Precip_lag_1': [20.0]})
        splits = [(train, test, None, np.array([40.0]), test['Date'].to_numpy())]

        result = select_parameters(
            splits, 'Precip', 'K-Neighbors', [{'n_neighbors': 2, 'weights': 'uniform'}],
        )

        self.assertEqual(result['score'], 0.0)
        self.assertEqual(result['target_scale'], 'mm')

    def test_monthly_tuning_uses_only_history_before_each_month_and_ends_in_november(self):
        data = monthly_data(2020, 2024)
        years = TUNING_YEARS[MONTHLY_FORECAST_MODE]
        splits = prepare_tuning_splits(data, MONTHLY_FORECAST_MODE, years, last_month=11)
        dates_seen = []
        for train, test, targets, facts, dates in splits('DTR'):
            date = pd.Timestamp(dates.item())
            dates_seen.append(date)
            self.assertTrue((train['Date'] < date).all())
            self.assertTrue(test['DTR'].isna().all())
            self.assertIsNone(targets)
            self.assertEqual(facts.item(), date.year * 100. + date.month)
        self.assertEqual(dates_seen, list(pd.date_range('2022-01-01', '2023-11-01', freq='MS')))

    def test_monthly_tuning_replaces_old_selection_with_a_clean_run_through_november(self):
        dataset, target, model = 'CRU_CEDA', 'DTR', 'K-Neighbors'
        baseline = BEST_PARAMS[dataset][target][model]
        old_record = {'parameters': {'n_neighbors': 4}, 'selection': 'tuning', 'years': [2022, 2023]}
        annual_record = {'parameters': {'n_neighbors': 5}, 'selection': 'tuning', 'years': [1989]}
        with TemporaryDirectory() as temp:
            base_dir = Path(temp)
            path = base_dir / 'output' / MODEL_PARAMS_FILENAME
            save_model_parameters(path, {
                (MONTHLY_FORECAST_MODE, dataset, target, model): old_record,
                (ANNUAL_FORECAST_MODE, dataset, target, model): annual_record,
            })
            with (
                patch.object(tuning_lab, 'BASE_DIR', base_dir),
                patch.object(tuning_lab, 'BEST_PARAMS', {dataset: {target: {model: baseline}}}),
                patch.object(tuning_lab, 'load_forecast_data', return_value=monthly_data(2017, 2024)),
                patch.object(tuning_lab, 'parameter_candidates', return_value=[baseline]) as candidates,
                patch.object(sys, 'argv', ['tuning_lab.py', '--mode', MONTHLY_FORECAST_MODE]),
                redirect_stdout(StringIO()),
            ):
                tuning_lab.main()
            records = read_model_parameters(path)

        candidates.assert_called_once_with(model, baseline)
        monthly_record = records[MONTHLY_FORECAST_MODE][dataset][target][model]
        self.assertEqual(monthly_record['parameters'], baseline)
        self.assertEqual(monthly_record['n_months'], 23)
        self.assertEqual(monthly_record['start_month'], '2022-01')
        self.assertEqual(monthly_record['end_month'], '2023-11')
        self.assertEqual(records[ANNUAL_FORECAST_MODE][dataset][target][model], annual_record)

    def test_annual_tuning_uses_only_complete_previous_years(self):
        data = monthly_data(1977, 1990)
        complete_months = data['Date'] != '1988-06-01'
        data = pd.concat([data, data.loc[complete_months].assign(WMO='B')], ignore_index=True)
        years = TUNING_YEARS[ANNUAL_FORECAST_MODE]
        splits = list(prepare_tuning_splits(data, ANNUAL_FORECAST_MODE, years)('DTR'))
        self.assertEqual(len(splits), 10)
        for year, (train, test, targets, facts, dates) in zip(years, splits, strict=True):
            self.assertTrue((train['Date'].dt.year < year).all())
            self.assertTrue(test['DTR'].isna().all())
            self.assertEqual(targets.shape, (len(train), 12))
            self.assertTrue(np.isfinite(targets).all())
            self.assertEqual(len(facts.ravel()), len(dates))
            np.testing.assert_array_equal(pd.DatetimeIndex(dates).month, np.tile(np.arange(1, 13), len(test)))
        last_train = splits[-1][0]
        stations_and_years = set(zip(last_train['Date'].dt.year, last_train['WMO']))
        self.assertNotIn((1988, 'B'), stations_and_years)
        self.assertIn((1988, 'A'), stations_and_years)

    def test_candidates_include_baseline_and_share_dates_and_known_facts(self):
        target, model = 'DTR', 'K-Neighbors'
        active = {'n_neighbors': 22, 'weights': 'distance'}
        self.assertEqual(parameter_candidates(model, active)[0], active)
        train = pd.DataFrame({'Feature': [0., 2.], target: [1., 9.]})
        test = pd.DataFrame({'Feature': [0., 2.]})
        dates = pd.DatetimeIndex(['2022-01-01'] * 2).to_numpy()
        candidates = [{'n_neighbors': 2}, {'n_neighbors': 1}]
        splits = [
            (train.iloc[:1], test, None, np.array([30., 30.]), dates),
            (train, test, None, np.array([1., np.nan]), dates + np.timedelta64(31, 'D')),
        ]
        result = select_parameters(splits, target, model, candidates)
        self.assertEqual(result['parameters'], candidates[1])
        self.assertEqual(result['score'], 0.)
        self.assertEqual(result['n_months'], 1)
        self.assertEqual(result['n_station_months'], 1)

    def test_parallel_annual_mlp_keeps_candidate_and_release_order(self):
        source = pd.concat([monthly_data(1980, 1989).assign(WMO=i) for i in range(3)], ignore_index=True)
        splits = prepare_tuning_splits(source, ANNUAL_FORECAST_MODE, (1987, 1988, 1989))
        candidates = [
            {'hidden_layer_sizes': (4,), 'alpha': alpha, 'max_iter': 4}
            for alpha in (0.1, 1)
        ]
        results, recorded = [], []
        for workers in (1, 2):
            diagnostics = MlpDiagnostics()
            results.append(select_parameters(
                splits('Precip'), 'Precip', MLP, candidates, diagnostics=diagnostics,
                mode=ANNUAL_FORECAST_MODE, dataset='CRU_CEDA', mlp_workers=workers,
            ))
            recorded.append([(fit['release'], fit['parameters']['alpha'], fit['n_iter_']) for fit in diagnostics.fits])
        first, second = results
        self.assertAlmostEqual(first.pop('score'), second.pop('score'), places=10)
        self.assertEqual(first, second)
        self.assertEqual(*recorded)


class MlpDiagnosticsTest(TestCase):
    def setUp(self):
        self.base_dir = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.base_dir / 'output'
        self.diagnostics = self.base_dir / 'diagnostics' / 'mlp'
        self.source = monthly_data(1985, 1989)
        cru = cru_csv_path(self.base_dir)
        cru.parent.mkdir(parents=True)
        self.source.to_csv(cru, index=False)
        self.dataset = 'CRU_CEDA'
        self.params = {'hidden_layer_sizes': (2,), 'max_iter': 1}
        self.enterContext(redirect_stdout(StringIO()))

    def test_diagnostics_written_by_forecasters_report_and_tuning(self):
        updates = {
            (mode, self.dataset, target, MLP): {'parameters': self.params}
            for mode in (MONTHLY_FORECAST_MODE, ANNUAL_FORECAST_MODE) for target in ('DTR', 'Precip')
        }
        save_model_parameters(self.output / MODEL_PARAMS_FILENAME, updates)
        monthly = StandardForecaster(self.base_dir, self.output)
        annual = LongTermValidator(self.base_dir, self.output)
        reporter = ForecastReporter(self.base_dir, self.output)
        for engine in (monthly, annual, reporter.standard, reporter.validator):
            engine.model_classes = {MLP: engine.model_classes[MLP]}
            self.enterContext(patch.object(engine, 'load_data', return_value=self.source))

        active = {target: {MLP: {'parameters': self.params}} for target in ('DTR', 'Precip')}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            monthly.run(1989, self.dataset)
            annual.run(1989, self.dataset, end_year=1989)
            with patch.object(reporter.standard, '_fit_regressor', side_effect=AssertionError('unexpected fit')):
                reporter.run(self.dataset, 1989, 1989, 1989)
            with (
                patch.object(tuning_lab, 'BASE_DIR', self.base_dir),
                patch.object(tuning_lab, 'BEST_PARAMS', {self.dataset: active}),
                patch.dict(tuning_lab.TUNING_YEARS, {ANNUAL_FORECAST_MODE: (1989,)}),
                patch.object(tuning_lab, 'load_forecast_data', return_value=self.source),
                patch.object(tuning_lab, 'parameter_candidates', return_value=[self.params]),
                patch.object(sys, 'argv', ['tuning_lab.py', '--mode', ANNUAL_FORECAST_MODE]),
            ):
                tuning_lab.main()

        exports = {
            'Стандартный прогноз (1989)': (monthly.output_dir, 'CRU_CEDA_{}_1989.csv'),
            'Валидация (1989-1989)': (annual.output_dir, 'Validation_CRU_CEDA_{}_1989-1989.csv'),
        }
        self.assertEqual(len(reporter.summary_table), 4)
        report_metrics = pd.DataFrame(reporter.accuracy_table)
        climatology = station_month_climatology(self.source, [1989])
        for summary in reporter.summary_table:
            block, target = summary['Блок'], summary['Параметр']
            folder, pattern = exports[block]
            path = folder / pattern.format(target)
            saved = pd.read_csv(path)
            expected = pd.DataFrame(calculate_climatology_comparison(saved, climatology, target))
            actual = report_metrics.loc[report_metrics['Блок'].eq(block) & report_metrics['Параметр'].eq(target)]
            pd.testing.assert_frame_equal(actual[expected.columns].reset_index(drop=True), expected)
            timing = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))['models'][MLP]['timing']
            self.assertGreater(timing['fit_seconds'], 0)
            self.assertEqual(summary['Fit Time (с)'], timing['fit_seconds'])
            self.assertEqual(timing['predictions'], len(saved))

        # Новый отчёт восстанавливается из сохранённых пар, включая старый JSON без времени.
        from modules.reporting import DualLogger
        legacy = monthly.output_dir / 'CRU_CEDA_DTR_1989.json'
        record = json.loads(legacy.read_text(encoding='utf-8'))
        del record['models'][MLP]['timing']
        legacy.write_text(json.dumps(record), encoding='utf-8')
        report_path = self.output / 'forecast_report.txt'
        with patch.object(StandardForecaster, '_fit_regressor', side_effect=AssertionError('unexpected fit')), \
             patch.object(LongTermValidator, '_fit_regressor', side_effect=AssertionError('unexpected fit')):
            for _ in range(2):
                report_path.unlink(missing_ok=True)
                with DualLogger(report_path):
                    restored = ForecastReporter(self.base_dir, self.output)
                    restored.run(self.dataset, 1989, 1989, 1989)
                    restored.print_final_summary()
                self.assertIn('Время не записано', report_path.read_text(encoding='utf-8'))
        previous_report = report_path.read_bytes()
        legacy.unlink()
        with self.assertRaisesRegex(ValueError, 'main.py'), DualLogger(report_path):
            restored.run(self.dataset, 1989, 1989, 1989)
        self.assertEqual(report_path.read_bytes(), previous_report)
        legacy.write_text(json.dumps(record), encoding='utf-8')

        files = (
            ('standard_forecast/CRU_CEDA_DTR_1989.json', MONTHLY_FORECAST_MODE, 12),
            ('validation_results/Validation_CRU_CEDA_DTR_1989-1989.json', ANNUAL_FORECAST_MODE, 1),
            ('tuning/direct_annual_CRU_CEDA_DTR_1989-1989.json', ANNUAL_FORECAST_MODE, 1),
        )
        for name, mode, count in files:
            path = self.diagnostics / name
            with self.subTest(path=path):
                record = json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual(record['summary'], {
                    'fits': count, 'reached_limit': count, 'with_convergence_warning': count,
                })
                self.assertEqual(len(record['fits']), count)
                first = record['fits'][0]
                self.assertEqual(first['release'], '1989-01-01')
                self.assertEqual(first['mode'], mode)
                self.assertEqual(first['dataset'], self.dataset)
                self.assertEqual(first['target'], 'DTR')
                self.assertEqual(first['seed'], 42)
                self.assertEqual(first['n_iter_'], 1)
                self.assertEqual(first['max_iter'], 1)
                self.assertTrue(first['convergence_warnings'])
                self.assertEqual(len(first['loss_curve_']), 1)

        self.assertFalse((self.output / 'mlp_diagnostics').exists())
        self.assertTrue((self.output / 'standard_forecast/csv_data/CRU_CEDA_DTR_1989.csv').is_file())
        self.assertTrue((self.output / 'validation_results/csv_data/Validation_CRU_CEDA_DTR_1989-1989.csv').is_file())
        records = read_model_parameters(self.output / MODEL_PARAMS_FILENAME)
        self.assertEqual(records[ANNUAL_FORECAST_MODE][self.dataset]['DTR'][MLP]['selection'], 'tuning')
        self.assertFalse((self.diagnostics / MODEL_PARAMS_FILENAME).exists())

        cache_file = self.diagnostics / files[0][0]
        original = cache_file.read_bytes()
        with patch.object(monthly, '_fit_predict_model', side_effect=AssertionError('cache must be reused')):
            monthly.run(1989, self.dataset)
        self.assertEqual(cache_file.read_bytes(), original)

    def test_short_check_default_and_explicit_output_directories(self):
        config = self.output / MODEL_PARAMS_FILENAME
        save_model_parameters(config, {
            (MONTHLY_FORECAST_MODE, self.dataset, 'DTR', MLP): {'parameters': self.params},
        })
        original_config = config.read_bytes()
        custom = self.base_dir / 'manual_check'
        names = {'comparison.csv', 'seed_summary.csv', 'mlp_fits.json'}
        locations = (
            ([], self.diagnostics / 'short_check' / MONTHLY_FORECAST_MODE),
            (['--output-dir', str(custom)], custom),
        )
        with (
            patch.object(mlp_check, 'BASE_DIR', self.base_dir),
            patch.object(mlp_check, 'load_forecast_data', return_value=monthly_data(2020, 2023)),
            patch.object(mlp_check, 'EPOCH_LIMITS', (1, 2)),
        ):
            for options, directory in locations:
                with patch.object(sys, 'argv', ['mlp_check.py', '--mode', MONTHLY_FORECAST_MODE, *options]):
                    mlp_check.main()
                self.assertEqual({path.name for path in directory.iterdir()}, names)
                comparison = pd.read_csv(directory / 'comparison.csv')
                self.assertEqual(set(comparison['mode']), {MONTHLY_FORECAST_MODE})

        self.assertEqual({path.name for path in self.output.iterdir()}, {MODEL_PARAMS_FILENAME})
        self.assertEqual(config.read_bytes(), original_config)

    def test_short_check_uses_common_pairs_and_summarizes_only_active_seed_runs(self):
        self.source.loc[self.source['Date'].eq('1989-06-01'), 'Precip'] = np.nan
        diagnostics = MlpDiagnostics()
        with patch('modules.mlp_check.EPOCH_LIMITS', (1, 2)):
            rows = compare_releases(
                self.source, mode=ANNUAL_FORECAST_MODE, dataset=self.dataset, target='Precip',
                releases=('1989-01-01',), active_params={
                    MLP: {'parameters': self.params},
                    RF: {'parameters': {'n_estimators': 2}},
                }, diagnostics=diagnostics,
            )

        comparison = pd.DataFrame(rows)
        self.assertEqual(len(comparison), 8)
        self.assertEqual(len(diagnostics.fits), 4)
        self.assertEqual(set(comparison['n_months']), {11})
        self.assertEqual(set(comparison['n_station_months']), {11})
        cap_one = comparison.loc[comparison['variant'].eq('epochs_1')].iloc[0]
        active = comparison.loc[comparison['variant'].eq('active') & comparison['model'].eq(MLP)]
        self.assertEqual(cap_one['regional_mae'], active.iloc[0]['regional_mae'])
        summary = summarize_seeds(comparison)
        self.assertEqual(len(summary), 4)
        self.assertEqual(set(summary['num_seeds']), {3})
        values = active['regional_mae'].to_numpy()
        regional = summary.loc[summary['model'].eq(MLP) & summary['metric'].eq('regional_mae')].iloc[0]
        self.assertAlmostEqual(regional['mean'], np.mean(values))
        self.assertAlmostEqual(regional['std'], np.std(values, ddof=1))
        self.assertAlmostEqual(regional['min'], min(values))
        self.assertAlmostEqual(regional['max'], max(values))


class ModelParametersTest(TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.output / MODEL_PARAMS_FILENAME
        self.dataset, self.target, self.model = 'CRU_CEDA', 'DTR', 'K-Neighbors'
        self.key = (self.dataset, self.target, self.model)

    def save_neighbors(self, mode, count):
        save_model_parameters(self.path, {(mode, *self.key): {'parameters': {'n_neighbors': count}}})

    def test_loads_by_mode_preserves_other_mode_and_falls_back_without_file(self):
        default = BEST_PARAMS[self.dataset][self.target][self.model]
        initial = StandardForecaster(self.output, self.output)
        self.assertEqual(initial.model_parameters(self.model, self.target, self.dataset), default)

        self.save_neighbors(MONTHLY_FORECAST_MODE, 21)
        annual = LongTermValidator(self.output, self.output)
        self.assertEqual(annual.model_parameters(self.model, self.target, self.dataset), default)

        self.save_neighbors(ANNUAL_FORECAST_MODE, 42)
        engine = StandardForecaster(self.output, self.output)
        features = pd.DataFrame({'Feature': [0., 1.], self.target: [1., 2.]})
        timings = ForecastTimings()
        with (
            patch('modules.forecast_engine.build_regressor') as build,
            patch('modules.forecast_engine.perf_counter', side_effect=(1, 3, 5, 8, 10, 14, 17, 22)),
        ):
            build.return_value.predict.return_value = np.array([1.])
            for mode in (MONTHLY_FORECAST_MODE, ANNUAL_FORECAST_MODE):
                engine._fit_predict_model(
                    features, features.iloc[:1], self.model, self.target, self.dataset, mode=mode, timings=timings,
                )
        self.assertEqual([call.args[2]['n_neighbors'] for call in build.call_args_list], [21, 42])
        self.assertEqual(timings, ForecastTimings(fit_seconds=6, predict_seconds=8))
        self.path.write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'не удалось прочитать параметры'):
            read_model_parameters(self.path)

    def test_only_changed_parameters_invalidate_the_matching_cache(self):
        standard = StandardForecaster(self.output, self.output)
        annual = LongTermValidator(self.output, self.output)
        filename = 'predictions.csv'
        hashes = {'Input_Data_Hash': 'data', 'Forecast_Code_Hash': 'code'}
        rows = monthly_data(2024, 2024).iloc[:1].assign(
            Forecast=1., Fact=1., Model=self.model, Target_Var=self.target,
        )
        metadata = dict(source={'dataset': self.dataset}, target=self.target, evaluation_period=('2024-01', '2024-12'), models={})
        for engine in (standard, annual):
            engine._save_predictions([rows], filename, self.dataset, hashes, **metadata)
            self.assertFalse(engine._load_cached_predictions(filename, self.dataset, self.target, hashes).empty)
        self.save_neighbors(ANNUAL_FORECAST_MODE, 42)

        standard = StandardForecaster(self.output, self.output)
        annual = LongTermValidator(self.output, self.output)
        self.assertFalse(standard._load_cached_predictions(filename, self.dataset, self.target, hashes).empty)
        with self.assertRaisesRegex(ValueError, 'изменились параметры моделей'):
            annual._load_cached_predictions(filename, self.dataset, self.target, hashes)
        annual._save_predictions([rows], filename, self.dataset, hashes, **metadata)
        self.assertFalse(annual._load_cached_predictions(filename, self.dataset, self.target, hashes).empty)
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, 'изменились параметры моделей'):
            LongTermValidator(self.output, self.output)._load_cached_predictions(
                filename, self.dataset, self.target, hashes,
            )
