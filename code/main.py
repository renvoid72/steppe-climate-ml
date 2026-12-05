# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import sys

current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir))

from modules import tuning_lab
from modules.meteo_loader import SteppeClimateLoader, meteo_input_files
from modules.forecast_engine import LongTermValidator, MonthlyInputs, StandardForecaster
from modules.model_parameters import MODEL_PARAMS_FILENAME
from modules.project_settings import (
    ANALYSIS_YEAR, DEFAULT_MLP_WORKERS, MLP_WORKER_CHOICES, VALIDATION_START_YEAR, VALIDATION_END_YEAR, cru_csv_path,
    results_dir,
)
from modules.visualizer import MapGeography, render_forecast_outputs
from modules.prepare_cru import ensure_cru_csv
from modules.run_progress import RunProgress, progress_job, run_step, stage_cache, stage_note
from modules.validation_results import ValidationResults

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = results_dir(PROJECT_DIR)
STAGES = (
    'Подготовка данных', 'Подбор параметров', 'Помесячный прогноз', 'Годовая валидация',
    'Карты и графики прогнозов', 'LSTM', 'Карты и графики LSTM', 'Отчёт о прогнозах', 'Карта станций',
    'Аналитика и атлас', 'EOF/PCA', 'Сезонные корреляции',
)

def main(argv=None):
    parser = argparse.ArgumentParser(description='Выполняет полный расчёт и собирает результаты курсовой.')
    parser.add_argument('--force', action='store_true', help='Пересчитать прогнозы и валидацию при наличии готовых CSV.')
    parser.add_argument('--retune', action='store_true', help='Повторить подбор параметров RF, KNN и MLP.')
    parser.add_argument('--mlp-workers', type=int, choices=MLP_WORKER_CHOICES, default=DEFAULT_MLP_WORKERS,
                        help='Число процессов для независимых выпусков MLP.')
    saved_maps = parser.add_mutually_exclusive_group()
    saved_maps.add_argument('--station-map', action='store_true', help='Пересобрать карту станций по сохранённым координатам.')
    saved_maps.add_argument('--lstm-maps', action='store_true', help='Собрать карты и графики LSTM по сохранённым CSV.')
    parser.add_argument('--meteo-end-year', type=int, default=VALIDATION_END_YEAR,
                        help='Конечный год CSV валидации METEO_RU для --lstm-maps.')
    parser.add_argument('--cru-end-year', type=int, default=VALIDATION_END_YEAR,
                        help='Конечный год CSV валидации CRU CEDA для --lstm-maps.')
    cudnn_options = parser.add_mutually_exclusive_group()
    cudnn_options.add_argument('--lstm-no-cudnn', action='store_true', help='Отключить cuDNN для LSTM на CUDA.')
    cudnn_options.add_argument('--lstm-cudnn', dest='lstm_no_cudnn', action='store_false',
                               help='Использовать штатную настройку cuDNN для LSTM на CUDA.')
    parser.set_defaults(lstm_no_cudnn=sys.platform == 'win32')
    args = parser.parse_args(argv)

    if args.station_map:
        SteppeClimateLoader(PROJECT_DIR).render_saved_station_map()
        return

    if args.lstm_maps:
        lstm_dir = RESULTS_DIR / 'lstm'
        end_years = {'METEO_RU': args.meteo_end_year, 'CRU_CEDA': args.cru_end_year}
        for dataset, year in end_years.items():
            if not VALIDATION_START_YEAR <= year <= VALIDATION_END_YEAR:
                parser.error(f'{dataset}: конечный год должен быть в диапазоне {VALIDATION_START_YEAR}–{VALIDATION_END_YEAR}.')
        validation = ValidationResults(
            lstm_dir, start_year=VALIDATION_START_YEAR, end_year=VALIDATION_END_YEAR, end_year_by_dataset=end_years,
        )
        render_forecast_outputs(PROJECT_DIR, lstm_dir, year=ANALYSIS_YEAR, validation=validation)
        return

    with RunProgress(RESULTS_DIR / 'run_log.txt', STAGES):
        print(f'Процессов MLP · {args.mlp_workers}', flush=True)
        run_pipeline(args)


def run_pipeline(args):
    with run_step('Подготовка данных'):
        meteo_file, _ = meteo_input_files(PROJECT_DIR)
        meteo_ready = meteo_file.exists()
        if meteo_ready:
            print('METEO_RU · используются сохранённые данные')
            stage_cache()
        else:
            with progress_job('Подготовка METEO_RU'):
                SteppeClimateLoader(PROJECT_DIR).run()
        if cru_csv_path(PROJECT_DIR).is_file():
            print('CRU · используются сохранённые данные')
            ensure_cru_csv(PROJECT_DIR)
        else:
            with progress_job('Подготовка CRU'):
                ensure_cru_csv(PROJECT_DIR)
    inputs = MonthlyInputs(PROJECT_DIR)
    datasets = ('METEO_RU', 'CRU_CEDA')
    with run_step('Подбор параметров'):
        if args.retune or not (RESULTS_DIR / MODEL_PARAMS_FILENAME).is_file():
            tuning_lab.main(['--mlp-workers', str(args.mlp_workers)], inputs=inputs)
        else:
            stage_cache('готовые параметры')

    with run_step('Помесячный прогноз'):
        forecaster = StandardForecaster(PROJECT_DIR, RESULTS_DIR, mlp_workers=args.mlp_workers)
        for dataset in datasets:
            forecaster.run(target_year=ANALYSIS_YEAR, dataset_name=dataset, force=args.force, inputs=inputs)
            forecaster.run(target_year=ANALYSIS_YEAR - 1, dataset_name=dataset, target_month=12,
                           force=args.force, inputs=inputs)

    with run_step('Годовая валидация'):
        validator = LongTermValidator(PROJECT_DIR, RESULTS_DIR, mlp_workers=args.mlp_workers)
        validation_end_years = {
            dataset: validator.run(VALIDATION_START_YEAR, dataset, VALIDATION_END_YEAR, force=args.force, inputs=inputs)
            for dataset in datasets
        }
    validation = ValidationResults(
        RESULTS_DIR, start_year=VALIDATION_START_YEAR, end_year=VALIDATION_END_YEAR,
        end_year_by_dataset=validation_end_years,
    )
    with run_step('Карты и графики прогнозов'):
        print('Загрузка ГИС-слоёв')
        geography = MapGeography(PROJECT_DIR)
        render_forecast_outputs(PROJECT_DIR, RESULTS_DIR, year=ANALYSIS_YEAR, geography=geography, validation=validation)

    run_additional_stages(
        force=args.force, inputs=inputs, build_station_map=meteo_ready, geography=geography, validation=validation,
        lstm_no_cudnn=args.lstm_no_cudnn,
    )

def run_additional_stages(*, force, inputs, build_station_map, geography, validation, lstm_no_cudnn):
    import analytics
    import cross_correlation
    import eof
    import forecast_report
    import lstm

    lstm.main(force=force, inputs=inputs, no_cudnn=lstm_no_cudnn, geography=geography)
    with run_step('Отчёт о прогнозах'):
        forecast_report.main(inputs=inputs, validation=validation)
    with run_step('Карта станций'):
        if build_station_map:
            with progress_job('Построение карты станций'):
                SteppeClimateLoader(PROJECT_DIR).render_saved_station_map()
        else:
            stage_note('построение входит в подготовку METEO_RU')
    with run_step('Аналитика и атлас'):
        analytics.main(inputs=inputs, geography=geography, validation=validation)
    with run_step('EOF/PCA'):
        eof.main(inputs=inputs, geography=geography, validation=validation)
    with run_step('Сезонные корреляции'):
        cross_correlation.main(inputs=inputs, geography=geography, validation=validation)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    main()
