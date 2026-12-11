"""Регрессионные проверки Excel-отчётов и карт атласа."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from openpyxl import load_workbook

import analytics


class AnalyticsTest(unittest.TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(analytics, 'ANALYTICS_DIR', self.output))

    def test_fact_only_report_leaves_incomplete_annual_values_blank(self):
        source = pd.DataFrame([
            (year, month, 4.0, float(month - 1), 'Западная Сибирь')
            for year in (2019, 2020, 2021)
            for month in range(1, 13)
        ], columns=['Year', 'Month', 'DTR', 'Precip', 'Region'])
        source.loc[(source['Year'] == 2020) & (source['Month'] > 9), ['DTR', 'Precip']] = np.nan
        source.loc[source['Year'] == 2021, ['DTR', 'Precip']] = np.nan

        analytics.generate_fact_only_excel_reports({'METEO_RU': source})

        for variable, complete_value in [('DTR', 4.0), ('Precip', 66.0)]:
            with self.subTest(variable=variable):
                path = self.output / f'Meteo_RU_{variable}_Fact_2019-2021.xlsx'
                with path.open('rb') as file:
                    workbook = load_workbook(file, read_only=True, data_only=True)
                    self.addCleanup(workbook.close)
                    annual = workbook['Западная Сибирь'].iter_rows(
                        min_col=8, max_col=10, max_row=4, values_only=True,
                    )
                    self.assertEqual(list(annual), [
                        ('Year', 'Fact', 'N_Months'),
                        (2019, complete_value, 12),
                        (2020, None, 9),
                        (2021, None, 0),
                    ])

    def test_comparative_report_uses_common_stations_and_shows_empty_months(self):
        records = []
        for month in (1, 2, 3, 5):
            for station, longitude, fact in [('A', 55.0, 0.0), ('B', 70.0, 100.0)]:
                for model in analytics.FORECAST_MODELS:
                    if model == 'K-Neighbors' and (month == 2 or (month == 1 and station == 'B')):
                        continue
                    actual = np.nan if month == 5 else fact
                    records.append((pd.Timestamp(2020, month, 1), station, 45.0, longitude, actual, fact, model))
        source = pd.DataFrame(records, columns=['Date', 'WMO', 'Latitude', 'Longitude', 'Fact', 'Forecast', 'Model'])
        analytics.generate_excel_reports({
            'meteo_precip': {'raw': source, 'var': 'Precip', 'dataset': 'METEO_RU', 'period': (1990, 2020)},
        }, ('2020-01', '2020-06'))

        path = self.output / 'Meteo_RU_Precip_1990-2020.xlsx'
        with path.open('rb') as file:
            workbook = load_workbook(file, read_only=True, data_only=True)
            self.addCleanup(workbook.close)
            whole_region = list(workbook['Вся зона степей'].iter_rows(max_col=8, values_only=True))
            west_siberia = list(workbook['Западная Сибирь'].iter_rows(max_col=8, values_only=True))
            self.assertEqual(whole_region[0], (
                'Year', 'Month', 'Fact', 'Random Forest', 'K-Neighbors', 'MLP Neural Network', 'LSTM Neural Network', 'N_Stations',
            ))
            self.assertEqual(whole_region[1:], [
                (2020, 1, 0, 0, 0, 0, 0, 1),
                (2020, 2, None, None, None, None, None, 0),
                (2020, 3, 50, 50, 50, 50, 50, 2),
                (2020, 4, None, None, None, None, None, 0),
                (2020, 5, None, None, None, None, None, 0),
            ])
            self.assertEqual(west_siberia[1:], [
                (2020, 1, None, None, None, None, None, 0),
                (2020, 2, None, None, None, None, None, 0),
                (2020, 3, 100, 100, 100, 100, 100, 1),
                (2020, 4, None, None, None, None, None, 0),
                (2020, 5, None, None, None, None, None, 0),
            ])

            coverage = {model: (period, gaps) for model, period, gaps in list(workbook['Покрытие'].values)[1:]}
            period, gaps = coverage['K-Neighbors']
            self.assertIn('Запрошено 2020-01 — 2020-06', period)
            self.assertIn('2020-01 — 2020-03 (2 из 6 мес.)', period)
            self.assertEqual(gaps, '2020-02, 2020-04 — 2020-06')

    def test_pivot_joins_serialized_facts_but_rejects_conflicts(self):
        rows = pd.DataFrame([
            ('2020-01-01', 1, 52., 49., 7.525806, 4., model)
            for model in analytics.FORECAST_MODELS
        ], columns=['Date', 'WMO', 'Latitude', 'Longitude', 'Fact', 'Forecast', 'Model'])
        rows.loc[3, 'Fact'] = 7.5258
        result = analytics.pivot_forecasts(rows)
        self.assertEqual(len(result), 1)
        self.assertTrue(result[list(analytics.FORECAST_MODELS)].notna().all().all())
        rows.loc[3, 'Fact'] = 8.
        with self.assertRaisesRegex(ValueError, 'Fact'):
            analytics.pivot_forecasts(rows)

    def test_lstm_loader_uses_requested_root_and_filters_period(self):
        from modules.validation_results import ValidationResults
        validation = ValidationResults(self.output)
        expected = self.output / 'lstm' / 'validation_results' / 'csv_data' / validation.path('METEO_RU', 'DTR').name
        source = pd.DataFrame({'Date': ['1989-12-01', '2020-01-01', '2021-01-01'],
                               'Model': ['LSTM Neural Network'] * 3})
        with patch.object(analytics.ValidationResults, 'read', return_value=source) as read:
            rows = analytics.load_lstm_validation(validation, 'METEO_RU', 'DTR', (1990, 2020))
        self.assertEqual(read.call_args.args[0], expected)
        self.assertEqual(list(rows.Date.dt.year), [2020])
        with patch.object(analytics.ValidationResults, 'read', side_effect=FileNotFoundError), patch.object(analytics, 'progress_warning') as warn:
            self.assertIsNone(analytics.load_lstm_validation(validation, 'METEO_RU', 'DTR', (1990, 2020)))
        warn.assert_called_once()

    def test_excel_missing_lstm_preserves_column_and_empty_comparison(self):
        rows = pd.DataFrame([
            ('2020-01-01', 1, 52., 49., 5., 4., model)
            for model in analytics.FORECAST_MODELS[:-1]
        ], columns=['Date', 'WMO', 'Latitude', 'Longitude', 'Fact', 'Forecast', 'Model'])
        with patch.object(analytics, 'progress_warning') as warn:
            analytics.generate_excel_reports({'x': {'raw': rows, 'dataset': 'METEO_RU', 'var': 'DTR', 'period': (1990, 2020)}}, ('1990-01', '2020-12'))
        warn.assert_called_once()
        report = pd.read_excel(self.output / 'Meteo_RU_DTR_1990-2020.xlsx')
        self.assertIn('LSTM Neural Network', report)
        self.assertEqual(report.loc[0, 'N_Stations'], 0)
        self.assertTrue(pd.isna(report.loc[0, 'LSTM Neural Network']))

    def atlas_inputs(self):
        rows = pd.DataFrame([
            (pd.Timestamp(year, month, 1), station, 52.0 + station, 48.0 + station,
             5.0, 4.0, model)
            for year in (2018, 2019, 2020) for month in range(1, 13)
            for station in (1, 2) for model in analytics.FORECAST_MODELS
        ], columns=['Date', 'WMO', 'Latitude', 'Longitude', 'Fact', 'Forecast', 'Model'])
        return {(dataset, var): {
            'pivoted': analytics.pivot_forecasts(rows), 'var': var, 'dataset': dataset,
            'period': (1990, 2020),
        } for dataset in analytics.RU_DATASETS for var in analytics.RU_VARS}

    def test_atlas_requires_full_year_all_sources_targets_models(self):
        info = self.atlas_inputs()
        rows = info['CRU_CEDA', 'Precip']['pivoted']
        rows.loc[(rows.Year == 2020) & (rows.Month == 12), 'LSTM Neural Network'] = np.inf
        year, selected = analytics.select_atlas_year(info)
        self.assertEqual(year, 2019)
        self.assertTrue(all(len(rows) == 24 for _, rows in selected))
        del info['METEO_RU', 'DTR']
        self.assertIsNone(analytics.select_atlas_year(info))

    def test_atlas_retains_only_full_common_station_series(self):
        info = self.atlas_inputs()
        rows = info['METEO_RU', 'DTR']['pivoted']
        rows.loc[(rows.Year == 2020) & (rows.Month == 12) & (rows.WMO == 2), 'Random Forest'] = np.nan
        year, selected = analytics.select_atlas_year(info)
        self.assertEqual(year, 2020)
        selected_rows = next(rows for meta, rows in selected if meta['dataset'] == 'METEO_RU' and meta['var'] == 'DTR')
        self.assertEqual(set(selected_rows.WMO), {1})
        self.assertEqual(len(selected_rows), 12)

    def test_atlas_missing_lstm_warns_and_skips(self):
        info = self.atlas_inputs()
        info['CRU_CEDA', 'DTR']['pivoted']['LSTM Neural Network'] = np.nan
        with patch.object(analytics, 'MapGeography') as geography, patch.object(analytics, 'progress_warning') as warn:
            analytics.generate_map_atlas(info)
        geography.assert_not_called()
        self.assertIn('LSTM', warn.call_args.args[0])

    def test_atlas_separates_facts_and_forecasts_in_both_formats(self):
        info = self.atlas_inputs()
        with (
            patch.object(analytics, 'MapGeography') as geography,
            patch.object(analytics, 'save_map_images') as save,
            patch.object(analytics, 'plot_interpolated_map', return_value=analytics.plt.cm.ScalarMappable()),
        ):
            geography.return_value.world_map = None
            geography.return_value.clip_map.side_effect = lambda data, name: data
            analytics.generate_map_atlas(info)
        self.assertEqual(save.call_count, 4 * 13 * 5)
        paths = [(call.args[1].relative_to(self.output), call.args[2].relative_to(self.output))
                 for call in save.call_args_list]
        for png, tiff in paths:
            self.assertEqual(png.parts[0], 'maps_png')
            self.assertEqual(tiff.parts[0], 'maps_tiff')
            self.assertEqual(png.parts[1], '2020')
            self.assertEqual(png.parts[4], 'facts' if '_Факт_' in png.name else 'forecasts')
            self.assertEqual(png.parts[1:-1], tiff.parts[1:-1])
