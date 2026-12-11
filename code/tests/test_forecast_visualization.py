"""Регрессионные тесты графиков и карт прогноза."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from modules.annual_forecast import ANNUAL_FORECAST_MODE
from modules.forecast_engine import CRU_SOURCE_VERSION
from modules.project_settings import forecast_filename, validation_filename


class ForecastGraphTest(unittest.TestCase):
    def plot_from_csv(self, visualizer_class, filename, rows):
        from modules.visualizer import plt

        results = pd.DataFrame(rows, columns=['Date', 'WMO', 'Model', 'Fact', 'Forecast'])
        results['Forecast_Mode'] = ANNUAL_FORECAST_MODE
        plotted = {}

        def capture_graph(*args, **kwargs):
            for line in plt.gca().lines:
                dates = pd.DatetimeIndex(line.get_xdata())
                plotted[line.get_label()] = pd.Series(line.get_ydata(), index=dates)

        with TemporaryDirectory() as output:
            visualizer = visualizer_class(output, output)
            visualizer.csv_dir.mkdir()
            results.to_csv(visualizer.csv_dir / filename, index=False)
            with (
                patch.object(visualizer, '_calculate_metrics'),
                patch.object(visualizer, '_save_map_netcdf_and_png'),
                patch.object(plt, 'savefig', side_effect=capture_graph),
            ):
                visualizer.run()

        return pd.DataFrame(plotted)

    def test_standard_graph_uses_paired_stations_and_keeps_monthly_gaps(self):
        from modules.visualizer import RU_TITLES, StandardForecastVisualizer

        model = 'K-Neighbors'
        rows = [
            ('2024-01-01', 'A', model, 0., 4.),
            ('2024-01-01', 'B', model, 60., 40.),
            ('2024-01-01', 'C', model, np.nan, 100.),
            ('2024-02-01', 'A', model, 10., np.nan),
            ('2024-02-01', 'C', model, np.nan, 120.),
            ('2024-04-01', 'B', model, 12., 11.),
        ]
        plotted = self.plot_from_csv(StandardForecastVisualizer, forecast_filename('METEO_RU', 'Precip'), rows)

        expected = pd.DataFrame({
            RU_TITLES['Fact']: [30., np.nan, np.nan, 12.],
            RU_TITLES[model]: [22., np.nan, np.nan, 11.],
        }, index=pd.date_range('2024-01-01', periods=4, freq='MS'))
        pd.testing.assert_frame_equal(plotted, expected, check_freq=False)

    def test_validation_graph_uses_intersection_of_stations_for_all_models(self):
        from modules.visualizer import RU_TITLES, ValidationVisualizer

        rf, knn = 'Random Forest', 'K-Neighbors'
        rows = [
            ('2019-01-01', 'A', rf, 60., 40.),
            ('2019-01-01', 'A', knn, 60., 45.),
            ('2019-01-01', 'B', rf, 90., 80.),
            ('2019-01-01', 'C', knn, 20., 10.),
            ('2019-02-01', 'A', rf, 15., 10.),
            ('2019-02-01', 'B', knn, 15., 10.),
            ('2019-03-01', 'B', rf, 20., 15.),
            ('2019-03-01', 'B', knn, 20., 18.),
            ('2019-04-01', 'B', rf, np.nan, 15.),
            ('2019-04-01', 'B', knn, np.nan, 18.),
        ]
        plotted = self.plot_from_csv(ValidationVisualizer, validation_filename('METEO_RU', 'Precip'), rows)

        expected = pd.DataFrame({
            RU_TITLES['Fact']: [60., np.nan, 20., np.nan],
            RU_TITLES[rf]: [40., np.nan, 15., np.nan],
            RU_TITLES[knn]: [45., np.nan, 18., np.nan],
        }, index=pd.date_range('2019-01-01', periods=4, freq='MS'))
        pd.testing.assert_frame_equal(plotted, expected, check_freq=False)


class ForecastMapTest(unittest.TestCase):
    def test_maps_read_only_requested_period_and_current_cru(self):
        from modules.visualizer import StandardForecastVisualizer, ValidationVisualizer

        output = Path(self.enterContext(TemporaryDirectory()))
        forecast = pd.DataFrame([{
            'WMO': 'A', 'Latitude': 45.0, 'Longitude': 60.0, 'Forecast': 10.0,
            'Fact': 10.0, 'Model': 'K-Neighbors', 'Target_Var': 'DTR', 'Source_Version': CRU_SOURCE_VERSION,
        }])
        cases = (
            (StandardForecastVisualizer, '{dataset}_{variable}_{period}.csv', '2024', '2023', '2024-04-01'),
            (ValidationVisualizer, 'Validation_{dataset}_{variable}_{period}.csv', '1990-2020', '1990-2024', '2020-01-01'),
        )
        for visualize, pattern, period, other_period, date in cases:
            with self.subTest(visualize=visualize):
                visualizer = visualize(output, output / period)
                visualizer.csv_dir.mkdir()
                records = forecast.assign(Date=date)
                if visualize is ValidationVisualizer:
                    records = records.assign(Forecast_Mode=ANNUAL_FORECAST_MODE)
                for dataset in ('METEO_RU', 'CRU_CEDA'):
                    name = pattern.format(dataset=dataset, variable='DTR', period=period)
                    records.to_csv(visualizer.csv_dir / name, index=False)
                old_period = pattern.format(dataset='METEO_RU', variable='Precip', period=other_period)
                records.to_csv(visualizer.csv_dir / old_period, index=False)
                old_cru = pattern.format(dataset='CRU_CEDA', variable='Precip', period=period)
                records.assign(Source_Version='CRU TS 4.06').to_csv(visualizer.csv_dir / old_cru, index=False)
                if visualize is ValidationVisualizer:
                    legacy = pattern.format(dataset='METEO_RU', variable='Precip', period=period)
                    records.drop(columns='Forecast_Mode').to_csv(visualizer.csv_dir / legacy, index=False)

                with (
                    patch.object(visualizer, '_plot_full_graph') as graph,
                    patch.object(visualizer, '_calculate_metrics'),
                    patch.object(visualizer, '_save_map_netcdf_and_png') as save_map,
                ):
                    visualizer.run()

                self.assertEqual([call.args[1:3] for call in graph.call_args_list], [
                    ('METEO_RU', 'DTR'), ('CRU_CEDA', 'DTR'),
                ])
                self.assertEqual({call.args[3] for call in save_map.call_args_list}, {'METEO_RU', 'CRU_CEDA'})
                if visualize is ValidationVisualizer:
                    self.assertTrue(all(
                        'Запрошено 1990-01 — 2020-12' in call.args[6] and '(1 из 372 мес.)' in call.args[6]
                        for call in save_map.call_args_list
                    ))

    def test_map_inputs_report_csv_failures_and_continue(self):
        from modules.visualizer import StandardForecastVisualizer, ValidationVisualizer

        cases = (
            (StandardForecastVisualizer, forecast_filename, 2024, (2024,)),
            (ValidationVisualizer, validation_filename, 2020, (1990, 2020)),
        )
        for visualizer_class, filename, year, run_args in cases:
            with self.subTest(mode=visualizer_class.__name__), TemporaryDirectory() as output:
                visualizer = visualizer_class(output, output)
                visualizer.csv_dir.mkdir()
                missing = visualizer.csv_dir / filename('METEO_RU', 'DTR', *run_args)
                missing_column = visualizer.csv_dir / filename('METEO_RU', 'Precip', *run_args)
                malformed = visualizer.csv_dir / filename('CRU_CEDA', 'DTR', *run_args)
                valid = visualizer.csv_dir / filename('CRU_CEDA', 'Precip', *run_args)
                rows = pd.DataFrame([{
                    'Date': f'{year}-06-01', 'WMO': 1, 'Latitude': 52, 'Longitude': 49,
                    'Fact': 1, 'Forecast': 2, 'Model': 'K-Neighbors',
                    'Forecast_Mode': ANNUAL_FORECAST_MODE, 'Source_Version': CRU_SOURCE_VERSION,
                }])
                rows.drop(columns='Fact').to_csv(missing_column, index=False)
                malformed.write_text('Date,Fact\n"1,2\n', encoding='utf-8')
                rows.to_csv(valid, index=False)

                with (
                    self.assertLogs('modules.visualizer', level='WARNING') as messages,
                    patch.object(visualizer, '_plot_full_graph') as plot,
                    patch.object(visualizer, '_save_map_netcdf_and_png') as save,
                ):
                    visualizer.run(*run_args)

                for path, reason in ((missing, 'не найден'), (missing_column, 'Fact'), (malformed, 'tokenizing')):
                    self.assertTrue(any(
                        str(path) in message and reason in message for message in messages.output
                    ), messages.output)
                self.assertEqual(plot.call_count, 1)
                self.assertEqual(save.call_count, 2)

    def test_seasonal_pearson_skips_failed_masks_and_keeps_sparse_station_markers(self):
        import geopandas as gpd
        from matplotlib.collections import PathCollection, QuadMesh
        from matplotlib.figure import Figure
        from rioxarray.raster_array import RasterArray
        from shapely.geometry import box

        from modules.visualizer import BaseVisualizer

        metrics = pd.DataFrame({
            'WMO': ['A', 'B'], 'Latitude': [50., 51.], 'Longitude': [40., 41.],
            'N_Pairs': [3, 2], 'Correlation': [0.5, -1.],
        })

        with TemporaryDirectory() as output:
            visualizer = BaseVisualizer(output, output, 'maps_test')
            rendered = {}

            def capture_map(figure, path, **kwargs):
                ax, panel = figure.axes
                rendered[Path(path).name] = (
                    [text.get_text() for text in panel.texts], [type(item) for item in ax.collections],
                )

            def save(name):
                visualizer._save_map_netcdf_and_png(
                    metrics, 'Correlation', name, 'METEO_RU', 'DTR', 'K-Neighbors', seasonal=True,
                )

            with (
                patch.object(Figure, 'savefig', capture_map),
                self.assertLogs('modules.visualizer', level='WARNING') as messages,
            ):
                save('missing_mask')
                visualizer.geography.mask = gpd.GeoSeries([box(39, 49, 42, 52)], crs='EPSG:4326')
                with patch.object(RasterArray, 'clip', side_effect=ValueError('invalid geometry')):
                    save('failed_clip')
                save('sparse_stations')

            logs = '\n'.join(messages.output)
            self.assertIn('missing_mask', logs)
            self.assertIn('не найден слой стран', logs)
            self.assertIn('failed_clip', logs)
            self.assertIn('invalid geometry', logs)
            self.assertEqual(set(rendered), {'sparse_stations.png', 'sparse_stations.tif'})
            self.assertEqual(list(visualizer.out_maps_nc.glob('*.nc')), [visualizer.out_maps_nc / 'sparse_stations.nc'])
            for notes, collection_types in rendered.values():
                self.assertIn('Показаны только точки', '\n'.join(notes))
                self.assertNotIn('0,05°', '\n'.join(notes))
                self.assertEqual(collection_types.count(PathCollection), 2)
                self.assertNotIn(QuadMesh, collection_types)

    def test_winter_maps_and_graph_use_december_from_the_previous_year(self):
        from modules.visualizer import StandardForecastVisualizer

        records = pd.DataFrame([
            ('2023-01-01', 5., 50.),
            ('2023-12-01', 10., 10.),
            ('2024-01-01', 20., 20.),
            ('2024-02-01', 30., 30.),
            ('2024-04-01', 40., 40.),
            ('2024-12-01', 50., 90.),
        ], columns=['Date', 'Fact', 'Forecast']).assign(
            WMO='A', Latitude=50., Longitude=40., Model='K-Neighbors', Source_Version=CRU_SOURCE_VERSION,
        )
        cases = (('2023-12', True), ('2023', True), (None, True), ('2023-12', False))
        for december_file, has_february in cases:
            with self.subTest(december_file=december_file, has_february=has_february), TemporaryDirectory() as output:
                visualizer = StandardForecastVisualizer.__new__(StandardForecastVisualizer)
                visualizer.csv_dir = Path(output)
                current_year = records.loc[records.Date.str.startswith('2024')]
                if not has_february:
                    current_year = current_year.loc[current_year.Date.ne('2024-02-01')]
                current_year.to_csv(visualizer.csv_dir / 'CRU_CEDA_Precip_2024.csv', index=False)
                if december_file is not None:
                    records.loc[records.Date.str.startswith(december_file)].to_csv(
                        visualizer.csv_dir / f'CRU_CEDA_Precip_{december_file}.csv', index=False,
                    )

                with (
                    patch.object(visualizer, '_plot_full_graph') as graph,
                    patch.object(visualizer, '_save_map_netcdf_and_png') as save_map,
                    self.assertLogs('modules.visualizer', level='WARNING') as messages,
                ):
                    visualizer.run(2024)

                annual_dates = graph.call_args_list[0].args[0].Date.dt.strftime('%Y-%m-%d').tolist()
                self.assertEqual(annual_dates, current_year.Date.tolist())
                maps = {call.args[2]: call.args for call in save_map.call_args_list}
                self.assertIn('CRU_CEDA_Precip_K-Neighbors_2024_Spring_Accuracy', maps)
                winter_maps = {name for name in maps if '_Winter_' in name}
                if december_file is None or not has_february:
                    self.assertFalse(winter_maps)
                    self.assertEqual(graph.call_count, 1)
                    self.assertIn('зима пропущена', '\n'.join(messages.output))
                    continue

                winter_prefix = 'CRU_CEDA_Precip_K-Neighbors_2023-2024_Winter'
                self.assertEqual(winter_maps, {f'{winter_prefix}_Accuracy', f'{winter_prefix}_Correlation'})
                winter_accuracy = maps[f'{winter_prefix}_Accuracy']
                self.assertEqual(winter_accuracy[0].N_Pairs.tolist(), [3])
                self.assertEqual(winter_accuracy[0].Accuracy.tolist(), [100.])
                period = 'Зима 2023/24 (декабрь 2023 — февраль 2024)'
                self.assertIn(period, winter_accuracy[6])
                self.assertEqual(graph.call_count, 2)
                winter_graph = graph.call_args_list[1].args
                self.assertEqual(winter_graph[0].Date.dt.strftime('%Y-%m').tolist(), ['2023-12', '2024-01', '2024-02'])
                self.assertEqual(winter_graph[3:], (period, 'Graph_CRU_CEDA_Precip_2023-2024_Winter'))

    def test_lstm_visualization_combines_saved_winter_and_uses_the_validation_period(self):
        import main

        from modules.validation_results import ValidationResults
        from modules.visualizer import BaseVisualizer

        with TemporaryDirectory() as output:
            base = Path(output)
            work = base / 'lstm'
            seasonal = work / 'standard_forecast' / 'csv_data'
            validation = ValidationResults(work, start_year=2019, end_year=2020,
                                           end_year_by_dataset={'METEO_RU': 2019})
            seasonal.mkdir(parents=True)
            validation.csv_dir.mkdir(parents=True)
            template = pd.DataFrame({
                'Date': pd.date_range('2023-12-01', periods=13, freq='MS'),
                'WMO': 'A', 'Latitude': 50., 'Longitude': 40., 'Model': 'LSTM Neural Network',
                'Fact': np.arange(13.), 'Forecast': np.arange(13.) + 1,
            })
            template.iloc[1:].to_csv(seasonal / forecast_filename('METEO_RU', 'DTR', 2024), index=False)
            template.iloc[:1].to_csv(seasonal / forecast_filename('METEO_RU', 'DTR', 2023, month=12), index=False)
            template.iloc[1:4].assign(
                Date=pd.date_range('2019-01-01', periods=3, freq='MS'), Forecast_Mode=ANNUAL_FORECAST_MODE,
            ).to_csv(validation.path('METEO_RU', 'DTR'), index=False)

            with (
                patch.object(BaseVisualizer, '_plot_full_graph') as graphs,
                patch.object(BaseVisualizer, '_save_map_netcdf_and_png') as maps,
                patch.object(main, 'PROJECT_DIR', base),
                patch.object(main, 'RESULTS_DIR', base),
                patch.object(main, 'VALIDATION_START_YEAR', 2019),
                patch.object(main, 'run_pipeline') as pipeline,
                self.assertLogs('modules.visualizer', level='WARNING'),
            ):
                main.main(['--lstm-maps', '--meteo-end-year', '2019'])

            pipeline.assert_not_called()
            graph_names = {call.args[4]: call for call in graphs.call_args_list}
            winter_graph = graph_names['Graph_METEO_RU_DTR_2023-2024_Winter']
            self.assertEqual(winter_graph.args[0].Date.dt.strftime('%Y-%m').tolist(), ['2023-12', '2024-01', '2024-02'])
            self.assertEqual(graph_names['ValidGraph_METEO_RU_DTR'].kwargs['evaluation_period'],
                             ('2019-01', '2020-12'))
            map_names = {call.args[2]: call for call in maps.call_args_list}
            winter = map_names['METEO_RU_DTR_LSTM Neural Network_2023-2024_Winter_Correlation']
            self.assertEqual(winter.args[0]['N_Pairs'].tolist(), [3])
            self.assertIn('3 из 24 мес.', map_names['ValidMap_METEO_RU_DTR_LSTM Neural Network_Accuracy'].args[6])
            self.assertTrue((work / 'standard_forecast' / 'maps').is_dir())
            self.assertTrue((work / 'validation_results' / 'plots').is_dir())

    def test_station_metrics_keep_existing_tolerances_and_score_colocated_stations_separately(self):
        from modules.visualizer import BaseVisualizer

        records = pd.DataFrame({
            'WMO': list('ABCDE'), 'Latitude': 50, 'Longitude': 40, 'Date': '2024-01-01',
            'Fact': [0., 50., 50., 0., np.nan], 'Forecast': [3., 60., 60.01, 5.01, 0.],
        })
        visualizer = BaseVisualizer.__new__(BaseVisualizer)
        for target, accuracy in [('Precip', [100., 100., 0., 0., np.nan]), ('DTR', [100., 0., 0., 0., np.nan])]:
            with self.subTest(target=target):
                metrics = visualizer._calculate_metrics(records, target).set_index('WMO')
                self.assertEqual(metrics['N_Pairs'].tolist(), [1, 1, 1, 1, 0])
                np.testing.assert_allclose(metrics['Accuracy'], accuracy)
                self.assertTrue(metrics['Correlation'].isna().all())

    def test_forecast_map_interpolation_leaves_large_gaps_and_keeps_linear_values(self):
        from modules.visualizer import interpolate_forecast_map

        stations = pd.DataFrame([
            (48., 40., 0.), (48., 40., 20.), (48., 41., 20.), (49., 40., 40.),
            (48., 49., 40.), (48., 50., 60.), (49., 49., 80.),
        ], columns=['Latitude', 'Longitude', 'Accuracy'])
        grid_lat, grid_lon = np.mgrid[47.5:49.6:0.25, 39.5:50.6:0.25]
        grid = interpolate_forecast_map(stations, 'Accuracy', grid_lat, grid_lon)
        self.assertAlmostEqual(grid.sel(latitude=48., longitude=40.).item(), 10.)
        self.assertAlmostEqual(grid.sel(latitude=48.25, longitude=40.25).item(), 20.)
        self.assertAlmostEqual(grid.sel(latitude=48.25, longitude=49.25).item(), 55.)
        self.assertTrue(grid.sel(latitude=48.25, longitude=45.).isnull().item())
        self.assertTrue(grid.sel(latitude=47.75, longitude=40.).isnull().item())

        collinear = stations.loc[stations.Latitude.eq(48.)]
        self.assertTrue(interpolate_forecast_map(collinear, 'Accuracy', grid_lat, grid_lon).isnull().all().item())

    def test_maps_use_available_pairs_and_store_station_data_in_both_modes(self):
        import xarray as xr
        import geopandas as gpd
        from matplotlib.collections import PathCollection, QuadMesh
        from matplotlib.figure import Figure
        from matplotlib.text import Annotation
        from PIL import Image
        from shapely.geometry import box

        from modules.visualizer import StandardForecastVisualizer, ValidationVisualizer

        records = pd.DataFrame([
            (6, 'A', 50, 40, 0., 0.),
            (7, 'A', 50, 40, np.nan, 1.),
            (8, 'A', 50, 40, 5., np.nan),
            (6, 'B', 52, 40, 0., 1.),
            (7, 'B', 52, 40, 0., 2.),
            (8, 'B', 52, 40, 5., np.inf),
            (6, 'C', 51, 43.25, np.nan, 1.),
            (6, 'D', 50, 43, 0., 1.),
            (7, 'D', 50, 43, 5., 6.),
            (6, 'E', 52, 43, 5., 5.),
            (7, 'E', 52, 43, 6., 6.),
            (8, 'E', 52, 43, 7., 5.),
            (6, 'F', 51, 44, 1., 5.),
            (7, 'F', 51, 44, 5., 1.),
        ], columns=['Month', 'WMO', 'Latitude', 'Longitude', 'Fact', 'Forecast'])
        records = records.assign(Model='K-Neighbors', Forecast_Mode=ANNUAL_FORECAST_MODE)
        cases = (
            (StandardForecastVisualizer, forecast_filename('METEO_RU', 'Precip'), 2024,
             'METEO_RU_Precip_K-Neighbors_2024_Summer'),
            (ValidationVisualizer, validation_filename('METEO_RU', 'Precip'), 2020,
             'ValidMap_METEO_RU_Precip_K-Neighbors'),
        )
        expected_counts = {(40, 50): '1', (40, 52): '2', (43.25, 51): '0', (43, 50): '2', (44, 51): '2'}
        original_savefig = Figure.savefig

        cases = tuple((*case, model_root) for case in cases for model_root in ('', 'lstm'))
        for visualizer_class, filename, year, prefix, model_root in cases:
            with self.subTest(mode=visualizer_class.__name__, model_root=model_root), TemporaryDirectory() as output:
                visualizer = visualizer_class(output, Path(output) / model_root)
                visualizer.geography.mask = gpd.GeoSeries([box(39, 49, 43.5, 53)], crs='EPSG:4326')
                visualizer.csv_dir.mkdir()
                dates = pd.to_datetime(records[['Month']].assign(Year=year, Day=1))
                records.assign(Date=dates).to_csv(visualizer.csv_dir / filename, index=False)
                rendered = {}

                def capture_map(figure, path, **kwargs):
                    if Path(path).parent.parent in (visualizer.out_maps_png, visualizer.out_maps_tiff):
                        ax, panel = figure.axes
                        rendered[Path(path).name] = (
                            {text.xy: text.get_text() for text in ax.texts if isinstance(text, Annotation)},
                            {
                                collection.get_label(): set(map(tuple, collection.get_offsets()))
                                for collection in ax.collections
                                if collection.get_label() in ('Нет оценки', 'Две пары, r = ±1')
                            },
                            '\n'.join(text.get_text() for text in panel.texts),
                            ax.get_xlabel(),
                            any(isinstance(collection, QuadMesh) for collection in ax.collections),
                            {
                                tuple(point): value for collection in ax.collections
                                if isinstance(collection, PathCollection) and collection.get_array() is not None
                                for point, value in zip(collection.get_offsets(), collection.get_array())
                            },
                        )
                    return original_savefig(figure, path, **kwargs)

                with (
                    patch.object(Figure, 'savefig', capture_map),
                    patch.object(visualizer, '_save_map_netcdf_and_png', wraps=visualizer._save_map_netcdf_and_png)
                    as save_map,
                ):
                    visualizer.run()

                self.assertEqual(list(visualizer.out_maps_png.glob('*.png')), [])
                self.assertEqual(list(visualizer.out_maps_tiff.glob('*.tif')), [])
                metrics = save_map.call_args_list[0].args[0].set_index('WMO').sort_index()
                self.assertEqual(metrics['N_Pairs'].tolist(), [1, 2, 0, 2, 3, 2])
                np.testing.assert_allclose(metrics['Accuracy'], [100., 100., np.nan, 100., 100., 100.])
                np.testing.assert_allclose(metrics['Correlation'], [np.nan, np.nan, np.nan, 1., 0., -1.], atol=1e-12)

                for metric in ('Correlation', 'Accuracy'):
                    stem = f'{prefix}_{metric}'
                    with Image.open(visualizer.out_maps_png / metric.lower() / f'{stem}.png') as png:
                        self.assertEqual(png.format, 'PNG')
                        self.assertAlmostEqual(png.info['dpi'][0], 200, places=1)
                    with Image.open(visualizer.out_maps_tiff / metric.lower() / f'{stem}.tif') as tiff:
                        self.assertEqual(tiff.format, 'TIFF')
                        self.assertEqual(tiff.info['dpi'], (300, 300))
                        self.assertEqual(tiff.info['compression'], 'tiff_lzw')
                    is_pearson = metric == 'Correlation'
                    seasonal = visualizer_class is StandardForecastVisualizer
                    for ext in ('png', 'tif'):
                        counts, markers, notes, xlabel, has_fill, colored = rendered[f'{stem}.{ext}']
                        self.assertEqual(counts, expected_counts if seasonal else {})
                        expected_markers = {'Нет оценки': {(43.25, 51)}}
                        if is_pearson:
                            expected_markers['Нет оценки'].update({(40, 50), (40, 52)})
                            expected_markers['Две пары, r = ±1'] = {(43, 50), (44, 51)}
                            self.assertEqual(colored.keys(), {(43, 52)})
                            self.assertAlmostEqual(colored[(43, 52)], 0.)
                        self.assertEqual(markers, expected_markers)
                        self.assertIn('Пар на станцию: 0–3', notes)
                        self.assertEqual('Число у точки' in notes, seasonal)
                        self.assertEqual('0,05°' in notes, not is_pearson)
                        self.assertEqual(xlabel, 'Долгота')
                        self.assertEqual(has_fill, not is_pearson)
                    with xr.open_dataset(visualizer.out_maps_nc / f'{stem}.nc', decode_coords='all') as dataset:
                        grid = dataset[metric]
                        finite = grid.values[np.isfinite(grid.values)]
                        self.assertEqual(grid.attrs['interpolation'], 'linear')
                        self.assertEqual(grid.attrs['grid_step_degrees'], 0.05)
                        self.assertEqual(grid.attrs['max_triangle_edge_km'], 450)
                        self.assertEqual(grid.attrs['min_pairs_for_interpolation'], 3 if is_pearson else 1)
                        np.testing.assert_array_equal(dataset.station_id, metrics.index)
                        np.testing.assert_array_equal(dataset.station_latitude, metrics.Latitude)
                        np.testing.assert_array_equal(dataset.station_longitude, metrics.Longitude)
                        np.testing.assert_array_equal(dataset.N_Pairs, metrics.N_Pairs)
                        np.testing.assert_allclose(dataset.station_value, metrics[metric])
                        self.assertTrue(grid.where(grid.longitude > 43.5, drop=True).isnull().all().item())
                        if is_pearson:
                            np.testing.assert_array_equal(dataset.station_interpolation_eligible, [0, 0, 0, 0, 1, 0])
                            self.assertEqual(finite.size, 0)
                        else:
                            np.testing.assert_array_equal(dataset.station_interpolation_eligible, [1, 1, 0, 1, 1, 1])
                            self.assertGreater(finite.size, 0)
                            self.assertTrue(grid.sel(latitude=51, longitude=43.25, method='nearest').notnull().item())
                            np.testing.assert_allclose(finite, 100.)
