"""Проверки сезонных расчётов на неполных входных данных."""

import calendar
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd

import cross_correlation as correlation
import eof
from modules.annual_forecast import ANNUAL_FORECAST_MODE
from modules.forecast_engine import mark_prediction_source, read_validation_csv
from modules.project_settings import cru_csv_path, validation_filename
from modules.validation_results import ValidationResults, standalone_validation


def write_validation(root, dataset, variable, rows, *years):
    folder = root / 'validation_results' / 'csv_data'
    folder.mkdir(parents=True, exist_ok=True)
    rows = rows.assign(Target_Var=variable, Forecast_Mode=ANNUAL_FORECAST_MODE)
    mark_prediction_source(rows, dataset)
    rows.to_csv(folder / validation_filename(dataset, variable, *years), index=False)


class SeasonalPostprocessingTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / 'output'
        self.log = StringIO()
        self.enterContext(redirect_stdout(self.log))

    def test_validation_reuses_rows_and_rejects_replaced_csv(self):
        rows = pd.DataFrame({'Date': ['2019-01-01'], 'Fact': [1.0]})
        write_validation(self.output, 'METEO_RU', 'DTR', rows, 1990, 2019)
        validation = standalone_validation(self.output, 'Аналитика', ['--meteo-end-year', '2019'])
        path = validation.path('METEO_RU', 'DTR')
        with patch('modules.validation_results.read_validation_csv', wraps=read_validation_csv) as read_csv:
            first = validation.read(path, 'METEO_RU')
            self.assertIs(validation.read(path, 'METEO_RU'), first)
            read_csv.assert_called_once_with(path, 'METEO_RU')
        path.write_text('замена исходного CSV', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'CSV изменился во время постобработки'):
            validation.read(path, 'METEO_RU')

    def test_imports_preserve_external_warnings(self):
        script = """
from importlib import import_module
import sys
import warnings

message = 'warning from code outside the project'
hidden = []
for module in sys.argv[1:]:
    with warnings.catch_warnings(record=True) as seen:
        warnings.filterwarnings('always', message=message, category=UserWarning)
        import_module(module)
        warnings.warn(message, UserWarning)
        if not any(str(item.message) == message for item in seen):
            hidden.append(module)
if hidden:
    sys.exit('External warning hidden by: ' + ', '.join(hidden))
"""
        result = subprocess.run(
            [sys.executable, '-B', '-X', 'utf8', '-c', script, 'main', 'analytics',
             'cross_correlation', 'eof', 'forecast_report', 'lstm'],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, encoding='utf-8', check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_correlation_preserves_pair_counts_for_constant_series(self):
        rows = pd.DataFrame({
            'WMO': [1] * 12, 'Latitude_meteo': 52, 'Longitude_meteo': 48,
            'Fact_meteo': 5.0, 'Fact_cru': np.arange(12, dtype=float),
        })
        for column in ('Fact_meteo', 'Fact_cru'):
            with self.subTest(constant_column=column), warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                data = rows if column == 'Fact_meteo' else rows.assign(
                    Fact_meteo=rows['Fact_cru'], Fact_cru=rows['Fact_meteo'],
                )
                stations, summary = correlation.summarize_correlations(data, 'Fact_cru')
                self.assertTrue(stations.empty)
                self.assertEqual(summary['n_pairs'], 12)
                self.assertTrue(np.isnan(summary['overall_r']))
                self.assertTrue(np.isnan(summary['mean_station_r']))

    def test_correlation_pairs_are_independent_of_meteo_validation_and_cru_forecast_facts(self):
        meteo = self.root / 'meteo_ru'
        meteo.mkdir()
        (meteo / 'stations_coords.txt').write_text('WMO Name Lat Lon\n1 Station 52 48\n', encoding='utf-8')
        with (meteo / 'all_steppe_data.txt').open('w', encoding='utf-8') as daily:
            for year in (1989, 2019, 2020, 2021):
                for month in (6, 7, 8):
                    for day in range(1, calendar.monthrange(year, month)[1] + 1):
                        daily.write(f'1 {year} {month} {day} 0 0 4 {month} {month - 6}\n')

        cru_csv = cru_csv_path(self.root)
        cru_csv.parent.mkdir(parents=True)
        pd.DataFrame([
            (1, year, month, 52, 48, month, np.nan if month == 6 else 10 * month)
            for year in (1989, 2019, 2020, 2021) for month in (6, 7)
        ], columns=['WMO', 'Year', 'Month', 'Latitude', 'Longitude', 'DTR', 'Precip']).to_csv(cru_csv, index=False)

        predictions = pd.DataFrame([
            ('2020-06-01', 1, 'K-Neighbors', 0.0, np.nan),
            ('2020-07-01', 1, 'K-Neighbors', 12.0, 70.0),
            ('2020-08-01', 1, 'K-Neighbors', np.nan, 80.0),
            ('2020-06-01', 1, 'Random Forest', 1.0, np.nan),
            ('2021-07-01', 1, 'K-Neighbors', 12.0, 70.0),
        ], columns=['Date', 'WMO', 'Model', 'Forecast', 'Fact'])
        write_validation(self.output, 'CRU_CEDA', 'Precip', predictions)

        with patch('modules.visualizer.MapGeography') as geography:
            analyzer = correlation.CrossCorrelationAnalyzer(self.root, self.output)
        geography.assert_called_once_with(self.root)
        observations, forecasts = analyzer.load_and_merge_data()
        self.assertEqual(len(observations['DTR']), 4)
        self.assertEqual(len(observations['Precip']), 2)
        self.assertTrue(forecasts['DTR'].empty)
        knn = forecasts['Precip'].loc[forecasts['Precip']['Model'] == 'K-Neighbors']
        self.assertEqual(knn['Date'].tolist(), pd.to_datetime(['2020-06-01', '2020-07-01']).tolist())
        self.assertEqual(knn['Fact_meteo'].tolist(), [0, 31])
        self.assertEqual(knn['Forecast_cru'].tolist(), [0, 12])

        with patch.object(analyzer, 'plot_scatter'), patch.object(analyzer, 'plot_correlation_map'):
            analyzer.run_analysis(observations, forecasts)
        summary = (analyzer.work_dir / 'correlation_summary.txt').read_text(encoding='utf-8')
        observations_summary, forecasts_summary = summary.split('БЛОК 2')
        self.assertIn('Число пар: 4', observations_summary)
        self.assertIn('Число пар: 2', forecasts_summary)
        self.assertIn('Число пар: 1', forecasts_summary)
        self.assertIn('Число пар: 0', forecasts_summary)

        validation = standalone_validation(self.output, 'Корреляции', ['--cru-end-year', '2019'])
        selected = predictions.iloc[:2].assign(Date=['2019-06-01', '2019-07-01'])
        write_validation(self.output, 'CRU_CEDA', 'Precip', selected, 1990, 2019)
        analyzer.validation = validation
        observations, forecasts = analyzer.load_and_merge_data()
        self.assertEqual(len(observations['DTR']), 4)
        self.assertEqual(forecasts['Precip']['Date'].tolist(), pd.to_datetime(selected['Date']).tolist())
        with patch.object(analyzer, 'plot_scatter') as plot, patch.object(analyzer, 'plot_correlation_map'):
            analyzer.run_analysis(observations, forecasts)
        summary = (analyzer.work_dir / 'correlation_summary.txt').read_text(encoding='utf-8')
        self.assertIn('Период прогнозов CRU: 1990-2019', summary)
        self.assertTrue(any('1990-2019' in call.args[5] for call in plot.call_args_list))

    def test_eof_skips_missing_season_and_small_matrix_but_processes_other_slices(self):
        rng = np.random.default_rng(42)
        rows = pd.DataFrame([
            (date, wmo, 52 + wmo / 10, 48 + wmo / 10, rng.normal())
            for date in pd.date_range('2017-01-01', '2020-12-01', freq='MS')
            for wmo in range(4)
        ], columns=['Date', 'WMO', 'Latitude', 'Longitude', 'Fact'])
        rows = rows.assign(Model='K-Neighbors')
        selected = rows.loc[rows['Date'].dt.year.le(2019)]
        write_validation(self.output, 'METEO_RU', 'DTR', selected.loc[selected['Date'].dt.month != 2], 2017, 2019)
        write_validation(self.output, 'METEO_RU', 'DTR', rows, 2017, 2020)
        write_validation(self.output, 'METEO_RU', 'Precip', selected.loc[selected['WMO'] < 2], 2017, 2019)
        eof_dir = self.output / 'eof'
        validation = ValidationResults(self.output, start_year=2017, end_year_by_dataset={'METEO_RU': 2019})
        with (
            patch.multiple(eof, EOF_DIR=eof_dir, HAS_VISUALIZER=False),
            patch.object(eof, 'export_historical_eof_series'),
            patch.object(eof.plt, 'savefig'),
            patch('modules.validation_results.read_validation_csv', wraps=read_validation_csv) as read_csv,
        ):
            eof.main(validation=validation)

        self.assertEqual([call.args[0].name for call in read_csv.call_args_list], [
            validation_filename('METEO_RU', 'DTR', 2017, 2019),
            validation_filename('METEO_RU', 'Precip', 2017, 2019),
        ])
        self.assertIn('Нет наблюдений для календарных месяцев: 2', self.log.getvalue())
        self.assertIn('Недостаточно данных для 3 компонент', self.log.getvalue())
        summary = (eof_dir / 'variance_summary.txt').read_text(encoding='utf-8')
        winter, other_seasons = summary.split('СЕЗОН: Весна')
        self.assertNotIn('ЕОФ-1:', winter)
        self.assertIn('ЕОФ-1:', other_seasons)
        self.assertIn('ПЕРИОД: 2017-2019', summary)
        dtr = pd.read_excel(eof_dir / 'Meteo_RU_DTR_EOF_Variance_All_2017-2019.xlsx')
        precip = pd.read_excel(eof_dir / 'Meteo_RU_Precip_EOF_Variance_All_2017-2019.xlsx')
        self.assertIn('календарных месяцев: 2', dtr.loc[0, 'Статус'])
        self.assertEqual(precip['Компонента'].tolist(), ['ЕОФ-1', 'ЕОФ-2'])

        history = rows.assign(Year=rows['Date'].dt.year, DTR=rows['Fact'])
        absent_june = history['Date'] == '2018-06-01'
        history = history.loc[~absent_june].copy()
        four_gaps = history['Date'].dt.year.eq(2017) & history['Date'].dt.month.le(4)
        history.loc[history['WMO'].eq(3) & four_gaps, 'DTR'] = np.nan
        matrix = eof.eof_calendar_matrix(history, 'DTR', 2017, 2020)
        _, _, stations = eof.fit_eof(matrix, n_components=3)
        self.assertEqual(stations.tolist(), [0, 1, 2])
        pcs = eof.calculate_regional_pcs(history, 'DTR', start_year=2017, end_year=2020)
        self.assertEqual(len(pcs), 47)
        self.assertNotIn(pd.Timestamp('2018-06-01'), pcs.index)
