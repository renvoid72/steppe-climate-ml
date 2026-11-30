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
from modules.visualizer import StandardForecastVisualizer, ValidationVisualizer
from modules.prepare_cru import ensure_cru_csv

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = results_dir(PROJECT_DIR)

def main(argv=None):
    parser = argparse.ArgumentParser(description='Выполняет полный расчёт и собирает результаты курсовой.')
    parser.add_argument('--force', action='store_true', help='Пересчитать прогнозы и валидацию при наличии готовых CSV.')
    parser.add_argument('--retune', action='store_true', help='Повторить подбор параметров RF, KNN и MLP.')
    args = parser.parse_args(argv)

    print("\n>>> СТАРТ ИНФОРМАЦИОННОЙ СИСТЕМЫ <<<\n")
    
    # 1. ETL (Если нужно)
    meteo_file, _ = meteo_input_files(PROJECT_DIR)
    if not meteo_file.exists():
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
    
    # 3. ВИЗУАЛИЗАЦИЯ
    print("\n" + "="*60)
    print("БЛОК 2: ГЕНЕРАЦИЯ ОТЧЕТОВ И КАРТ")
    print("="*60)
    
    # Viz Standard
    viz_std = StandardForecastVisualizer(base_dir=PROJECT_DIR, results_dir=RESULTS_DIR)
    viz_std.run()
    
    # Viz Validation
    viz_val = ValidationVisualizer(base_dir=PROJECT_DIR, results_dir=RESULTS_DIR)
    viz_val.run(end_year_by_dataset=validation_end_years)

    run_additional_stages(force=args.force, inputs=inputs)

    print(f"\n>>> ГОТОВО! Все результаты в папке: {RESULTS_DIR} <<<")

def run_additional_stages(*, force, inputs):
    import analytics
    import cross_correlation
    import eof
    import forecast_report
    import lstm
    import map_meteo

    lstm.main(force=force, inputs=inputs)
    forecast_report.main(inputs=inputs)
    map_meteo.main()
    analytics.main(inputs=inputs)
    eof.main(inputs=inputs)
    cross_correlation.main(inputs=inputs)


if __name__ == "__main__":
    main()
