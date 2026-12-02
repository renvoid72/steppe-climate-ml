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
                for model in ('Random Forest', 'K-Neighbors', 'MLP Neural Network'):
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
            whole_region = list(workbook['Вся зона степей'].iter_rows(max_col=7, values_only=True))
            west_siberia = list(workbook['Западная Сибирь'].iter_rows(max_col=7, values_only=True))
            self.assertEqual(whole_region[0], (
                'Year', 'Month', 'Fact', 'Random Forest', 'K-Neighbors', 'MLP Neural Network', 'N_Stations',
            ))
            self.assertEqual(whole_region[1:], [
                (2020, 1, 0, 0, 0, 0, 1),
                (2020, 2, None, None, None, None, 0),
                (2020, 3, 50, 50, 50, 50, 2),
                (2020, 4, None, None, None, None, 0),
                (2020, 5, None, None, None, None, 0),
            ])
            self.assertEqual(west_siberia[1:], [
                (2020, 1, None, None, None, None, 0),
                (2020, 2, None, None, None, None, 0),
                (2020, 3, 100, 100, 100, 100, 1),
                (2020, 4, None, None, None, None, 0),
                (2020, 5, None, None, None, None, 0),
            ])

            coverage = {model: (period, gaps) for model, period, gaps in list(workbook['Покрытие'].values)[1:]}
            period, gaps = coverage['K-Neighbors']
            self.assertIn('Запрошено 2020-01 — 2020-06', period)
            self.assertIn('2020-01 — 2020-03 (2 из 6 мес.)', period)
            self.assertEqual(gaps, '2020-02, 2020-04 — 2020-06')

    def test_atlas_saves_fact_and_available_model_only(self):
        rows = pd.DataFrame([
            (pd.Timestamp(2019, 6, 1), 1, 52, 48, 0.0, 0.0, 'K-Neighbors'),
            (pd.Timestamp(2019, 6, 1), 2, 53, 49, 5.0, 4.0, 'K-Neighbors'),
            (pd.Timestamp(2020, 6, 1), 2, 53, 49, 50.0, 4.0, 'K-Neighbors'),
        ], columns=['Date', 'WMO', 'Latitude', 'Longitude', 'Fact', 'Forecast', 'Model'])
        pivoted = analytics.pivot_forecasts(rows)
        with (
            patch.object(analytics, 'MapGeography') as geography,
            patch.object(analytics, 'plot_interpolated_map', wraps=analytics.plot_interpolated_map) as plot,
            patch('matplotlib.figure.Figure.savefig') as save,
        ):
            geography.return_value.world_map = None
            geography.return_value.clip_map.side_effect = lambda data, name: data
            analytics.generate_map_atlas({
                'meteo': {'pivoted': pivoted, 'var': 'Precip', 'dataset': 'METEO_RU', 'period': (1990, 2019)},
            })

        self.assertEqual(plot.call_count, 2)
        self.assertEqual(save.call_count, 4)
        geography.assert_called_once_with(analytics.PROJECT_DIR)
        self.assertEqual([call.args[1] for call in geography.return_value.clip_map.call_args_list], [
            'Метео_РФ_Осадки_Факт_Июнь_2019',
            'Метео_РФ_Осадки_Ближайшие_Соседи_Июнь_2019',
        ])

    def test_atlas_chooses_year_with_a_common_paired_month(self):
        def result(dataset, dates):
            rows = pd.DataFrame({
                'Date': pd.to_datetime(dates), 'WMO': 1, 'Latitude': 52.0, 'Longitude': 49.0,
                'Fact': 5.0, 'Forecast': 4.0, 'Model': 'K-Neighbors',
            })
            return {'pivoted': analytics.pivot_forecasts(rows), 'var': 'DTR', 'dataset': dataset,
                    'period': (2019, 2021)}

        meteo = result('METEO_RU', ['2019-06-01', '2020-06-01'])
        cru = result('CRU_CEDA', ['2019-06-01', '2020-07-01', '2021-06-01'])
        with (
            patch.object(analytics, 'MapGeography') as geography,
            patch.object(analytics, 'save_map_images') as save,
        ):
            geography.return_value.world_map = None
            geography.return_value.clip_map.side_effect = lambda data, name: data
            analytics.generate_map_atlas({'meteo': meteo, 'cru': cru})

        self.assertEqual(save.call_count, 4)
        paths = [call.args[1].relative_to(self.output) for call in save.call_args_list]
        self.assertEqual({path.parts[1:3] for path in paths}, {('2019', 'meteo_ru'), ('2019', 'cru_ceda')})
        self.assertTrue(all(path.stem.endswith('_2019') for path in paths))

        with patch.object(analytics, 'MapGeography') as geography, patch('builtins.print') as report:
            analytics.generate_map_atlas({
                'meteo': meteo, 'cru': result('CRU_CEDA', ['2020-07-01']),
            })
        geography.assert_not_called()
        self.assertTrue(any('Нет общего месяца' in call.args[0] for call in report.call_args_list))
