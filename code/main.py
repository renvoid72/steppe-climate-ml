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
from modules.project_settings import ANALYSIS_YEAR, VALIDATION_START_YEAR, VALIDATION_END_YEAR, results_dir
from modules.visualizer import MapGeography, StandardForecastVisualizer, ValidationVisualizer
from modules.prepare_cru import ensure_cru_csv
from modules.validation_results import ValidationResults

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = results_dir(PROJECT_DIR)

def main(argv=None):
    parser = argparse.ArgumentParser(description='Выполняет полный расчёт и собирает результаты курсовой.')
    parser.add_argument('--force', action='store_true', help='Пересчитать прогнозы и валидацию при наличии готовых CSV.')
    parser.add_argument('--retune', action='store_true', help='Повторить подбор параметров RF, KNN и MLP.')
    parser.add_argument('--station-map', action='store_true', help='Пересобрать карту станций по сохранённым координатам.')
    cudnn_options = parser.add_mutually_exclusive_group()
    cudnn_options.add_argument('--lstm-no-cudnn', action='store_true', help='Отключить cuDNN для LSTM на CUDA.')
    cudnn_options.add_argument('--lstm-cudnn', dest='lstm_no_cudnn', action='store_false',
                               help='Использовать штатную настройку cuDNN для LSTM на CUDA.')
    parser.set_defaults(lstm_no_cudnn=sys.platform == 'win32')
    args = parser.parse_args(argv)

    if args.station_map:
        SteppeClimateLoader(PROJECT_DIR).render_saved_station_map()
        return

    print("\n>>> СТАРТ ИНФОРМАЦИОННОЙ СИСТЕМЫ <<<\n")
    
    # 1. ETL (Если нужно)
    meteo_file, _ = meteo_input_files(PROJECT_DIR)
    meteo_ready = meteo_file.exists()
    if not meteo_ready:
        SteppeClimateLoader(PROJECT_DIR).run()
    
    ensure_cru_csv(PROJECT_DIR)
    inputs = MonthlyInputs(PROJECT_DIR)
    if args.retune or not (RESULTS_DIR / MODEL_PARAMS_FILENAME).is_file():
        print('Подбор параметров RF, KNN и MLP для обоих режимов.')
        tuning_lab.main([], inputs=inputs)
    
    # 2. ПРОГНОЗЫ
    print("\n" + "="*60)
    print("БЛОК 1: РАСЧЕТ ПРОГНОЗОВ")
    print("="*60)
    
    # Standard Forecast
    datasets = ('METEO_RU', 'CRU_CEDA')
    forecaster = StandardForecaster(base_dir=PROJECT_DIR, root_output_dir=RESULTS_DIR)
    for dataset in datasets:
        forecaster.run(target_year=ANALYSIS_YEAR, dataset_name=dataset, force=args.force, inputs=inputs)
        forecaster.run(target_year=ANALYSIS_YEAR - 1, dataset_name=dataset, target_month=12,
                       force=args.force, inputs=inputs)
    
    # Validation
    validator = LongTermValidator(base_dir=PROJECT_DIR, root_output_dir=RESULTS_DIR)
    validation_end_years = {
        dataset: validator.run(VALIDATION_START_YEAR, dataset, VALIDATION_END_YEAR, force=args.force, inputs=inputs)
        for dataset in datasets
    }
    validation = ValidationResults(
        RESULTS_DIR, start_year=VALIDATION_START_YEAR, end_year=VALIDATION_END_YEAR,
        end_year_by_dataset=validation_end_years,
    )
    
    # 3. ВИЗУАЛИЗАЦИЯ
    print("\n" + "="*60)
    print("БЛОК 2: ГЕНЕРАЦИЯ ОТЧЕТОВ И КАРТ")
    print("="*60)
    
    geography = MapGeography(PROJECT_DIR)

    # Viz Standard
    viz_std = StandardForecastVisualizer(base_dir=PROJECT_DIR, results_dir=RESULTS_DIR, geography=geography)
    viz_std.run()
    
    # Viz Validation
    viz_val = ValidationVisualizer(base_dir=PROJECT_DIR, results_dir=RESULTS_DIR, geography=geography)
    viz_val.run(validation=validation)

    run_additional_stages(
        force=args.force, inputs=inputs, build_station_map=meteo_ready, geography=geography, validation=validation,
        lstm_no_cudnn=args.lstm_no_cudnn,
    )

    print(f"\n>>> ГОТОВО! Все результаты в папке: {RESULTS_DIR} <<<")

def run_additional_stages(*, force, inputs, build_station_map, geography, validation, lstm_no_cudnn):
    import analytics
    import cross_correlation
    import eof
    import forecast_report
    import lstm

    lstm.main(force=force, inputs=inputs, no_cudnn=lstm_no_cudnn)
    forecast_report.main(inputs=inputs, validation=validation)
    if build_station_map:
        SteppeClimateLoader(PROJECT_DIR).render_saved_station_map()
    analytics.main(inputs=inputs, geography=geography, validation=validation)
    eof.main(inputs=inputs, geography=geography, validation=validation)
    cross_correlation.main(inputs=inputs, geography=geography, validation=validation)


if __name__ == "__main__":
    main()
