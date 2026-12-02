"""Отчёт о времени и точности из сохранённых прогнозов RF, KNN и MLP."""

from pathlib import Path

from modules.annual_forecast import print_monthly_errors
from modules.forecast_engine import StandardForecaster, LongTermValidator
from modules.forecast_metrics import paired_predictions, station_month_climatology
from modules.project_settings import (
    ANALYSIS_YEAR, VALIDATION_START_YEAR, VALIDATION_END_YEAR,
    forecast_filename, results_dir, validation_filename,
)
from modules.reporting import DualLogger, ForecastSummary, report_print
from modules.run_progress import progress_job

PROJECT_DIR = Path(__file__).resolve().parent.parent


class ForecastReporter(ForecastSummary):
    def __init__(self, base_dir, root_output_dir):
        super().__init__()
        self.standard = StandardForecaster(base_dir, root_output_dir)
        self.validator = LongTermValidator(base_dir, root_output_dir)

    def run(self, dataset, year, start_year, end_year, *, inputs=None, validation=None):
        monthly, hashes, _ = self.standard._load_data_and_hashes(dataset, inputs=inputs)
        if monthly.empty:
            if validation is not None:
                print(f'{dataset}: отсутствуют исходные данные для отчёта.')
                return
            raise ValueError(f'{dataset}: отсутствуют исходные данные для отчёта.')
        actual_period = (start_year, min(end_year, monthly['Year'].max())) if validation is None else (
            validation.period(dataset)
        )
        if actual_period is None:
            print(f'{dataset}: нет результата за запрошенный период валидации.')
        validation_years = () if actual_period is None else range(actual_period[0], actual_period[1] + 1)
        for engine, years, evaluation_period, block in (
            (self.standard, [year], (f'{year}-01', f'{year}-12'), f'Стандартный прогноз ({year})'),
            (self.validator, validation_years, (f'{start_year}-01', f'{end_year}-12'), 'Валидация'),
        ):
            if not years:
                continue
            if engine is self.validator:
                block = f'{block} ({years[0]}-{years[-1]})'
            normals = station_month_climatology(monthly, years)
            for target in ('DTR', 'Precip'):
                with progress_job(f'{dataset} · {target} · {block}'):
                    filename = (forecast_filename(dataset, target, year) if engine is self.standard
                                else validation_filename(dataset, target, years[0], years[-1]))
                    try:
                        rows, metadata = engine.read_result(filename, dataset, target, hashes, evaluation_period)
                    except (ValueError, OSError) as exc:
                        raise ValueError(f'{filename}: требуется расчёт через main.py ({exc})') from exc
                    for model, predictions in rows.groupby('Model', sort=False):
                        report_print(f'{block} | {dataset} | {target} | {model}')
                        if engine is self.validator:
                            print_monthly_errors(paired_predictions(predictions), emit=report_print)
                        timing = metadata.get('models', {}).get(model, {}).get('timing')
                        self.add_result(
                            predictions, normals, block, dataset, target, model, timing,
                            evaluation_period=evaluation_period if engine is self.validator else None,
                        )


def main(*, inputs=None, validation=None):
    output = results_dir(PROJECT_DIR)
    reporter = ForecastReporter(PROJECT_DIR, output)
    start_year, end_year = (VALIDATION_START_YEAR, VALIDATION_END_YEAR) if validation is None else (
        validation.start_year, validation.end_year,
    )
    with DualLogger(output / 'forecast_report.txt'):
        for dataset in ('METEO_RU', 'CRU_CEDA'):
            reporter.run(dataset, ANALYSIS_YEAR, start_year, end_year, inputs=inputs, validation=validation)
        reporter.print_final_summary()
    print(f'Отчёт о прогнозах · {output / "forecast_report.txt"}')


if __name__ == '__main__':
    main()
