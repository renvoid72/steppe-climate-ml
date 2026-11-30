"""Выбор и чтение результатов валидации для постобработки."""

import argparse
from pathlib import Path

from .forecast_engine import read_validation_csv
from .forecast_metadata import input_file_state
from .project_settings import VALIDATION_END_YEAR, VALIDATION_START_YEAR, validation_filename


class ValidationResults:
    def __init__(self, output_dir, *, start_year=VALIDATION_START_YEAR, end_year=VALIDATION_END_YEAR,
                 end_year_by_dataset=None):
        self.csv_dir = Path(output_dir) / 'validation_results' / 'csv_data'
        self.start_year = start_year
        self.end_year = end_year
        self.end_year_by_dataset = end_year_by_dataset
        self._tables = {}

    def period(self, dataset):
        final_year = self.end_year if self.end_year_by_dataset is None else self.end_year_by_dataset.get(dataset)
        return None if final_year is None else (self.start_year, final_year)

    def path(self, dataset, target):
        period = self.period(dataset)
        if period is None:
            raise ValueError(f'{dataset}: нет результата за запрошенный период валидации.')
        return self.csv_dir / validation_filename(dataset, target, *period)

    def read(self, path, dataset):
        """Возвращает общую таблицу для чтения и проверяет, не заменился ли CSV."""
        state = input_file_state((path,))
        key = path, dataset
        if key not in self._tables:
            rows = read_validation_csv(path, dataset)
            if input_file_state((path,)) != state:
                raise ValueError(f'{path}: CSV изменился при чтении.')
            self._tables[key] = state, rows
        saved_state, rows = self._tables[key]
        if state != saved_state:
            raise ValueError(f'{path}: CSV изменился во время постобработки. Повторите запуск.')
        return rows


def standalone_validation(output_dir, description, argv=None, *, datasets=('METEO_RU', 'CRU_CEDA')):
    parser = argparse.ArgumentParser(description=description)
    flags = {'METEO_RU': '--meteo-end-year', 'CRU_CEDA': '--cru-end-year'}
    for dataset in datasets:
        parser.add_argument(flags[dataset], dest=dataset, type=int, default=VALIDATION_END_YEAR,
                            help=f'Конечный год сохранённой валидации {dataset}.')
    end_years = vars(parser.parse_args(argv))
    for dataset, year in end_years.items():
        if not VALIDATION_START_YEAR <= year <= VALIDATION_END_YEAR:
            parser.error(f'{dataset}: конечный год должен быть в диапазоне {VALIDATION_START_YEAR}–{VALIDATION_END_YEAR}.')
    return ValidationResults(output_dir, end_year_by_dataset=end_years)
