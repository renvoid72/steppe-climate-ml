"""EOF periods use raw calendar observations, independently of model validation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

import pandas as pd
import eof
from modules.project_settings import ANALYSIS_YEAR, VALIDATION_END_YEAR, VALIDATION_START_YEAR


class EOFPeriodsTest(unittest.TestCase):
    def test_spatial_and_variance_use_raw_observations_through_analysis_year(self):
        raw = pd.DataFrame({
            'Date': pd.to_datetime(['1989-12-01', '1990-01-01', '2024-12-01', '2025-01-01']),
            'WMO': [1] * 4, 'Latitude': [52.] * 4, 'Longitude': [48.] * 4,
            'DTR': [99., 1., 2., 99.], 'Precip': [999., 10., 20., 999.],
        })
        validation = Mock()
        matrices = []

        def capture(matrix, n_components=None):
            matrices.append(matrix)
            raise eof.EOFDataUnavailable('test: no fit required')

        with (
            TemporaryDirectory() as temporary,
            patch.multiple(eof, EOF_DIR=Path(temporary), HAS_VISUALIZER=False),
            patch.object(eof, 'load_meteo_ru_monthly', return_value=raw) as meteo,
            patch.object(eof, 'load_cru_ceda_monthly', return_value=raw) as cru,
            patch.object(eof, 'fit_eof', side_effect=capture),
            patch.object(eof, 'export_historical_eof_series'),
        ):
            eof.main(validation=validation)
        meteo.assert_called_once_with(inputs=None)
        cru.assert_called_once_with(inputs=None)
        self.assertEqual(validation.mock_calls, [])
        self.assertEqual(len(matrices), 36)  # Four seasons + five regional variance slices per field.
        for matrix in matrices:
            self.assertEqual(matrix.index.min().year, VALIDATION_START_YEAR)
            self.assertEqual(matrix.index.max().year, ANALYSIS_YEAR)
        winter = matrices[0]
        self.assertEqual(winter.loc['2024-12-01', 1], 2.)
        self.assertEqual(matrices[9].loc['2024-12-01', 1], 20.)
        self.assertEqual(VALIDATION_END_YEAR, 2020)

    def test_historical_exports_both_sources_through_analysis_year(self):
        with (
            TemporaryDirectory() as temporary,
            patch.object(eof, 'EOF_DIR', Path(temporary)),
            patch.object(eof, 'load_cru_ceda_monthly', return_value=pd.DataFrame()),
            patch.object(eof, 'load_meteo_ru_monthly', return_value=pd.DataFrame()),
            patch.object(eof, 'calculate_regional_pcs', return_value=None) as calculate,
        ):
            eof.export_historical_eof_series()
            self.assertEqual(sorted(path.name for path in Path(temporary).glob('*.xlsx')), [
                f'CRU_CEDA_EOF_TimeSeries_1920-{ANALYSIS_YEAR}.xlsx',
                f'Meteo_RU_EOF_TimeSeries_1960-{ANALYSIS_YEAR}.xlsx',
            ])
        self.assertEqual([(call.args[-2], call.args[-1]) for call in calculate.call_args_list],
                         [(1920, ANALYSIS_YEAR)] * 10 + [(1960, ANALYSIS_YEAR)] * 10)


if __name__ == '__main__':
    unittest.main()
