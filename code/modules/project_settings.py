"""Рабочая версия CRU и общие годы расчётов."""

CRU_VERSION = '4.10'
ANALYSIS_YEAR = 2024
VALIDATION_START_YEAR = 1990
VALIDATION_END_YEAR = 2020
DEFAULT_MLP_WORKERS = 6
MLP_WORKER_CHOICES = (1, 2, 4, 6, 8, 10, 12)
VALIDATION_PERIOD = f'{VALIDATION_START_YEAR}-{VALIDATION_END_YEAR}'
ALIGNED_FILENAME = 'cru_aligned_data.csv'


def cru_data_dir(base_dir):
    return base_dir / 'cru ceda' / CRU_VERSION


def cru_csv_path(base_dir):
    return cru_data_dir(base_dir) / ALIGNED_FILENAME


def results_dir(base_dir):
    return base_dir / 'output'


def mlp_diagnostics_dir(base_dir):
    return base_dir / 'diagnostics' / 'mlp'


def forecast_filename(dataset_name, variable, year=ANALYSIS_YEAR, *, month=None):
    period = str(year) if month is None else f'{year}-{month:02d}'
    return f'{dataset_name}_{variable}_{period}.csv'


def validation_filename(dataset_name, variable, start_year=VALIDATION_START_YEAR, end_year=VALIDATION_END_YEAR):
    return f'Validation_{dataset_name}_{variable}_{start_year}-{end_year}.csv'
