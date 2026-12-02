import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import DEFAULT, patch

import pandas as pd

from eof import load_meteo_ru_monthly
from modules.meteo_loader import SteppeClimateLoader


class MonthlyReaderImportTest(unittest.TestCase):
    def test_readers_import_without_download_and_mapping_libraries(self):
        script = """
import sys
from modules.cru_loader import load_monthly_cru
from modules.meteo_loader import load_monthly_meteo

unexpected = {'geopandas', 'matplotlib', 'meteostat', 'xarray'}.intersection(sys.modules)
assert not unexpected, sorted(unexpected)
"""
        result = subprocess.run(
            [sys.executable, '-B', '-X', 'utf8', '-c', script], cwd=Path(__file__).resolve().parents[1],
            capture_output=True, encoding='utf-8', check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class MeteoPrecipitationTest(unittest.TestCase):
    def setUp(self):
        self.base_dir = Path(self.enterContext(TemporaryDirectory()))
        self.loader = SteppeClimateLoader(self.base_dir)
        self.enterContext(redirect_stdout(StringIO()))

    def test_main_stops_after_mandatory_meteo_step_fails(self):
        import main

        with (
            patch.object(main, 'PROJECT_DIR', self.base_dir),
            patch.object(main, 'RESULTS_DIR', self.base_dir),
            patch.object(main, 'ensure_cru_csv') as prepare_cru,
            self.assertLogs('modules.meteo_loader', level='ERROR') as messages,
            self.assertRaises(FileNotFoundError),
        ):
            main.main([])

        prepare_cru.assert_not_called()
        self.assertIn('подготовка степной маски', messages.output[0])
        self.assertIn(str(self.loader.path_eco), messages.output[0])

    def test_full_run_builds_station_map_once_and_shares_map_geography(self):
        import main

        cases = (
            (False, 'win32', [], True),
            (True, 'linux', [], False),
            (True, 'win32', ['--lstm-cudnn'], False),
            (True, 'linux', ['--lstm-no-cudnn'], True),
        )
        for prepared, platform, args, no_cudnn in cases:
            with self.subTest(prepared=prepared, platform=platform, args=args):
                if prepared:
                    self.loader.file_data.touch()
                    self.loader.file_coords.write_text('WMO Name Lat Lon\n1 Station 52 48\n', encoding='utf-8')

                with (
                    patch.multiple(main, PROJECT_DIR=self.base_dir, RESULTS_DIR=self.base_dir,
                                   ensure_cru_csv=DEFAULT, StandardForecaster=DEFAULT,
                                   LongTermValidator=DEFAULT, StandardForecastVisualizer=DEFAULT,
                                   ValidationVisualizer=DEFAULT, MapGeography=DEFAULT) as scenario,
                    patch.object(main, 'SteppeClimateLoader', return_value=self.loader),
                    patch.object(main, 'sys', SimpleNamespace(platform=platform)),
                    patch('modules.tuning_lab.main'),
                    patch('lstm.main') as run_lstm,
                    patch('forecast_report.main'),
                    patch('analytics.main') as atlas,
                    patch('eof.main') as eof,
                    patch('cross_correlation.main') as correlations,
                    patch.multiple(self.loader, step_1_create_mask=DEFAULT, step_2_find_stations=DEFAULT,
                                   step_3_download_data=DEFAULT, step_4_save=DEFAULT, step_5_visualize=DEFAULT)
                    as steps,
                ):
                    main.main(args)

                steps['step_1_create_mask'].assert_called_once_with()
                steps['step_5_visualize'].assert_called_once_with()
                self.assertEqual(steps['step_3_download_data'].call_count, int(not prepared))
                run_lstm.assert_called_once()
                self.assertIs(run_lstm.call_args.kwargs['no_cudnn'], no_cudnn)
                scenario['MapGeography'].assert_called_once_with(self.base_dir)
                geography = scenario['MapGeography'].return_value
                for stage in (scenario['StandardForecastVisualizer'], scenario['ValidationVisualizer'],
                              atlas, eof, correlations):
                    stage.assert_called_once()
                    self.assertIs(stage.call_args.kwargs['geography'], geography)
                validation = scenario['ValidationVisualizer'].return_value.run.call_args.kwargs['validation']
                for stage in (atlas, eof, correlations):
                    self.assertIs(stage.call_args.kwargs['validation'], validation)
                if prepared:
                    self.assertEqual(self.loader.final_meta['WMO'].tolist(), [1])

    def test_station_map_command_only_uses_saved_coordinates(self):
        import main

        with (
            patch.object(main, 'PROJECT_DIR', self.base_dir),
            patch.object(main, 'SteppeClimateLoader', return_value=self.loader),
            patch.object(main, 'ensure_cru_csv') as prepare_cru,
            patch.object(self.loader, 'run') as download,
            patch.object(self.loader, 'step_1_create_mask') as mask,
            patch.object(self.loader, 'step_5_visualize') as draw,
            redirect_stdout(StringIO()) as output,
        ):
            main.main(['--station-map'])
            self.assertIn(str(self.loader.file_coords), output.getvalue())
            mask.assert_not_called()
            draw.assert_not_called()

            self.loader.file_coords.write_text('WMO Name Lat Lon\n1 Station 52 48\n', encoding='utf-8')
            main.main(['--station-map'])

        mask.assert_called_once_with()
        draw.assert_called_once_with()
        prepare_cru.assert_not_called()
        download.assert_not_called()
        self.assertEqual(self.loader.final_meta['WMO'].tolist(), [1])

    def test_loader_fails_if_no_observations_can_be_saved(self):
        with (
            patch.multiple(self.loader, step_1_create_mask=lambda: None,
                           step_2_find_stations=lambda: None, step_3_download_data=lambda: None),
            patch.object(self.loader, 'step_5_visualize') as draw,
            self.assertLogs('modules.meteo_loader', level='ERROR') as messages,
            self.assertRaisesRegex(ValueError, 'Нет данных'),
        ):
            self.loader.run()

        draw.assert_not_called()
        self.assertIn('сохранение наблюдений', messages.output[0])

    def test_optional_station_map_failure_is_logged_after_saving(self):
        with (
            patch.multiple(self.loader, step_1_create_mask=lambda: None,
                           step_2_find_stations=lambda: None, step_3_download_data=lambda: None),
            patch.object(self.loader, 'step_4_save') as save,
            patch.object(self.loader, 'step_5_visualize', side_effect=OSError('ошибка записи TIFF')),
            self.assertLogs('modules.meteo_loader', level='ERROR') as messages,
        ):
            self.loader.run()

        save.assert_called_once_with()
        self.assertIn(str(self.loader.file_map_tiff), messages.output[0])
        self.assertIn('ошибка записи TIFF', messages.output[0])

    def export_daily(self, daily):
        for flag in ('tmin_flag', 'tavg_flag', 'tmax_flag', 'prcp_flag'):
            if flag not in daily.columns:
                daily = daily.assign(**{flag: pd.NA})
        self.loader.target_stations = pd.DataFrame(
            {'name': ['Station'], 'latitude': [52.0], 'longitude': [49.0]},
            index=['27995'],
        )
        with patch('meteostat.Daily') as daily_source:
            daily_source.return_value.fetch.return_value = daily
            self.loader.step_3_download_data()
            daily_source.assert_called_once_with(
                '27995', self.loader.start, self.loader.end, model=True, flags=True
            )
        self.loader.step_4_save()

    def test_daily_source_flags_and_yearly_shares(self):
        dates = pd.date_range('2000-01-01', periods=3650, name='time')
        daily = pd.DataFrame(
            {
                'tmin': -2.0, 'tavg': 0.0, 'tmax': 2.0, 'prcp': 0.0,
                'tmin_flag': 'B', 'tavg_flag': 'E', 'tmax_flag': 'B', 'prcp_flag': 'B',
            },
            index=dates,
        )
        daily.loc['2000-01-01', ['tmin_flag', 'prcp_flag']] = ['BG', 'G']
        daily.loc['2000-01-02', ['tmin_flag', 'prcp_flag']] = None
        daily.loc['2000-01-03', ['tmin', 'prcp']] = None
        daily.loc['2000-01-03', ['tmax_flag', 'prcp_flag']] = 'G'
        self.export_daily(daily.iloc[::-1])

        flags = pd.read_csv(self.loader.out_dir / 'daily_sources.csv')
        observations = pd.read_csv(
            self.loader.file_data, sep=r'\s+', header=None, usecols=[0, 1, 2, 3],
            names=['WMO', 'Year', 'Month', 'Day'],
        )
        self.assertEqual(flags['WMO'].tolist(), observations['WMO'].tolist())
        self.assertEqual(
            flags['Date'].tolist(),
            pd.to_datetime(observations[['Year', 'Month', 'Day']]).dt.strftime('%Y-%m-%d').tolist(),
        )
        self.assertEqual(flags.loc[0, ['tmin_flag', 'tavg_flag', 'tmax_flag', 'prcp_flag']].tolist(),
                         ['BG', 'E', 'B', 'G'])
        self.assertTrue(flags.loc[1, ['tmin_flag', 'prcp_flag']].isna().all())

        summary = pd.read_csv(self.loader.out_dir / 'daily_source_summary.csv').set_index(['Year', 'Variable'])
        for variable in ('DTR', 'Precip'):
            with self.subTest(variable=variable):
                year = summary.loc[(2000, variable)]
                self.assertEqual(year[['Available', 'Observed', 'Modeled', 'Unknown']].tolist(),
                                 [365, 363, 1, 1])
                self.assertAlmostEqual(year['ModeledSharePct'], 100 / 365)

    def test_daily_export_distinguishes_zero_from_missing_precipitation(self):
        dates = pd.date_range('2000-01-01', periods=3650, name='time')
        daily = pd.DataFrame(
            {'tmin': -2.0, 'tavg': 0.0, 'tmax': 2.0, 'prcp': 0.0},
            index=dates,
        ).astype({'prcp': 'Float64'})
        daily.loc['2000-01-02', 'prcp'] = pd.NA
        self.export_daily(daily)
        lines = self.loader.file_data.read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(lines), len(daily))
        self.assertEqual(lines[0].split()[-1], '0.0')
        self.assertEqual(lines[1].split()[-1], '-999.9')

    def test_daily_export_keeps_available_indicators_without_tavg(self):
        dates = pd.date_range('2000-01-01', periods=3650, name='time')
        daily = pd.DataFrame(
            index=dates, columns=['tmin', 'tavg', 'tmax', 'prcp'], dtype='Float64'
        )
        daily.loc['2000-01-01', 'prcp'] = 0.0
        daily.loc['2000-02-01', ['tmin', 'tmax']] = [-3.0, 2.0]
        daily.loc['2000-03-01', ['tmin', 'tmax', 'prcp']] = [-4.0, 4.0, 2.5]
        daily.loc['2000-04-01', 'tmin'] = 1.0
        daily.loc['2000-05-01', 'tavg'] = 0.0

        self.export_daily(daily)

        self.assertEqual(
            self.loader.file_data.read_text(encoding='utf-8').splitlines(),
            [
                '27995 2000 1 1 0 -999.9 -999.9 -999.9 0.0',
                '27995 2000 2 1 0 -3.0 -999.9 2.0 -999.9',
                '27995 2000 3 1 0 -4.0 -999.9 4.0 2.5',
                '27995 2000 5 1 0 -999.9 0.0 -999.9 -999.9',
            ],
        )

    def test_monthly_precipitation_requires_all_calendar_days(self):
        dates = pd.date_range('2000-01-01', periods=3651, name='time')
        daily = pd.DataFrame(
            {'tmin': -2.0, 'tavg': 0.0, 'tmax': 2.0, 'prcp': 0.0},
            index=dates,
        ).drop(pd.Timestamp('2000-02-29'))
        daily.loc['2000-03-02', 'prcp'] = None
        daily.loc['2000-04-01':'2000-04-02', 'prcp'] = [1.5, 2.5]
        daily.loc['2000-05', 'prcp'] = None
        daily.loc['2004-02-29', 'prcp'] = 3.0
        self.export_daily(daily)

        with patch('eof.PROJECT_DIR', self.base_dir):
            monthly = load_meteo_ru_monthly().set_index(['Year', 'Month'])

        self.assertEqual(monthly.loc[(2000, 1), 'Precip'], 0.0)
        self.assertTrue(pd.isna(monthly.loc[(2000, 2), 'Precip']))
        self.assertEqual(monthly.loc[(2000, 2), 'DTR'], 4.0)
        self.assertTrue(pd.isna(monthly.loc[(2000, 3), 'Precip']))
        self.assertEqual(monthly.loc[(2000, 4), 'Precip'], 4.0)
        self.assertTrue(pd.isna(monthly.loc[(2000, 5), 'Precip']))
        self.assertEqual(monthly.loc[(2004, 2), 'Precip'], 3.0)

    def test_monthly_dtr_limits_total_and_consecutive_gaps(self):
        dates = pd.date_range('2000-01-01', periods=3654, name='time')
        daily = pd.DataFrame(
            {'tmin': -2.0, 'tavg': 0.0, 'tmax': 2.0, 'prcp': 0.0},
            index=dates,
        )
        daily.loc['2000-01-01':'2000-01-03', 'tmin'] = None
        daily.loc[['2000-01-15', '2000-01-31'], 'tmax'] = None
        daily.loc['2000-01-15', 'prcp'] = None
        daily.loc[[f'2000-02-{day:02}' for day in (2, 6, 10, 14, 18, 22)], 'tmin'] = None
        daily.loc['2000-03-28':'2000-03-31', 'tmin'] = None
        daily = daily.drop(pd.date_range('2000-04-10', '2000-04-13'))
        self.export_daily(daily)

        with patch('eof.PROJECT_DIR', self.base_dir):
            monthly = load_meteo_ru_monthly().set_index(['Year', 'Month']).loc[2000]

        self.assertEqual(monthly.loc[1, 'DTR'], 4.0)
        self.assertTrue(pd.isna(monthly.loc[1, 'Precip']))
        self.assertTrue(monthly.loc[[2, 3, 4], 'DTR'].isna().all())
        self.assertEqual(monthly.loc[2, 'Precip'], 0.0)
        self.assertEqual(monthly.loc[3, 'Precip'], 0.0)
