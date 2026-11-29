# -*- coding: utf-8 -*-
"""
Автономный скрипт для расширенного хронометрического и аналитического отчета.
Выполняет обучение и прогнозирование с помощью моделей Random Forest, K-Neighbors и MLP,
замеряет точное время обучения, прогноза, скорость обработки данных и точность (R2, MAE, RMSE).

Метрики сохраняются в forecast_report.txt, диагностика MLP — в отдельных JSON.
"""

import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from modules.annual_forecast import annual_targets, prepare_annual_features, print_monthly_errors
from modules.forecast_engine import BaseForecaster, ForecastTimings
from modules.forecast_metrics import (
    calculate_climatology_comparison, format_forecast_metrics, paired_predictions, station_month_climatology,
)
from modules.monthly_features import prepare_forecast_period, select_model_rows
from modules.project_settings import (
    ANALYSIS_YEAR, VALIDATION_START_YEAR, VALIDATION_END_YEAR,
    forecast_filename, mlp_diagnostics_dir, results_dir, validation_filename,
)
from modules.reporting import DualLogger

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = results_dir(PROJECT_DIR)
REPORT_FILE = RESULTS_DIR / "forecast_report.txt"


class ForecastReporter(BaseForecaster):
    """Измеряет производительность общего расчёта и составляет текстовый отчёт."""

    def __init__(self, base_dir, root_output_dir):
        super().__init__(base_dir, root_output_dir, "temp_report")
        self.diagnostics_dir = mlp_diagnostics_dir(self.base_dir) / 'forecast_report'
        self.summary_table = []
        self.accuracy_table = []

    def _load_timed_data(self, dataset_name):
        start = time.perf_counter()
        data = self.load_data(dataset_name)
        elapsed = time.perf_counter() - start
        print(f"  [Время загрузки данных и базовой предобработки: {elapsed:.3f} сек]")
        if data.empty:
            print("  ОШИБКА: Данные не загружены.")
        return data

    def _report_model(
        self, predictions, climatology, timings, block, dataset_name, model_name, target_var,
        *, periods, period_unit, pair_count=None,
    ):
        predict_seconds = timings.predict_seconds
        total_time = timings.fit_seconds + predict_seconds
        speed = len(predictions) / predict_seconds if predict_seconds > 0 else 0.0
        metrics = calculate_climatology_comparison(predictions, climatology, target_var)

        print(f"    - Время обучения (Fit Time):      {timings.fit_seconds:.4f} сек")
        print(f"    - Время прогноза (Predict Time):  {predict_seconds:.4f} сек")
        print(f"    - Суммарное время (Total Time):   {total_time:.4f} сек")
        print(f"    - Скорость вычислений:            {speed:.2f} записей/сек ({predict_seconds / periods:.4f} сек/{period_unit})")
        if pair_count is not None:
            print(f"    - Месячных прогнозов: {len(predictions)}, пар с фактом: {pair_count}")
        print(format_forecast_metrics(metrics, padding='    '))

        model_info = {'Блок': block, 'Датасет': dataset_name, 'Параметр': target_var, 'Модель': model_name}
        self.summary_table.append({
            **model_info,
            'Fit Time (с)': round(timings.fit_seconds, 4),
            'Predict Time (с)': round(predict_seconds, 4),
            'Total Time (с)': round(total_time, 4),
            'Скорость (зап/с)': round(speed, 2),
        })
        self.accuracy_table.extend({**model_info, **row} for row in metrics)

    def run_standard_forecast_report(self, target_year, dataset_name):
        """Помесячная оценка с горизонтом один месяц и ежемесячным обучением."""
        self.mlp_diagnostics.fits.clear()
        print("\n" + "="*80)
        print(f" БЛОК 1: ПРОГНОЗ НА МЕСЯЦ ({dataset_name} | Период оценки: {target_year})")
        print(" Переобучение ежемесячно")
        print("="*80)

        monthly = self._load_timed_data(dataset_name)
        if monthly.empty:
            return

        forecast_dates = pd.date_range(f'{target_year}-01-01', periods=12, freq='MS')
        history, candidates = prepare_forecast_period(monthly, forecast_dates)
        forecast_rows = select_model_rows(candidates)
        climatology = station_month_climatology(monthly, [target_year])
        block = f'Стандартный прогноз ({target_year})'
        for target_var in ('DTR', 'Precip'):
            train_rows = select_model_rows(history, target_var)
            print(f"\n---> Параметр: {target_var} <---")
            for model_name in self.model_classes:
                print(f"\n  * Модель: {model_name}")
                timings = ForecastTimings()
                predictions, _ = self._monthly_model_forecast(
                    monthly, train_rows, forecast_rows, forecast_dates, model_name, target_var, dataset_name,
                    timings=timings,
                )
                self._report_model(
                    predictions, climatology, timings, block, dataset_name, model_name, target_var,
                    periods=len(forecast_dates), period_unit='месяц',
                )
            self._save_mlp_diagnostics(forecast_filename(dataset_name, target_var, target_year))

    def run_validation_report(self, split_year, dataset_name, end_year=VALIDATION_END_YEAR):
        """Прогон и измерение метрик для долгосрочной валидации."""
        self.mlp_diagnostics.fits.clear()
        print("\n" + "="*80)
        print(f" БЛОК 2: ПРЯМОЙ ПРОГНОЗ НА 12 МЕСЯЦЕВ ({dataset_name} | Период оценки: {split_year}-{end_year})")
        print(" Переобучение ежегодно")
        print("="*80)

        monthly = self._load_timed_data(dataset_name)
        if monthly.empty:
            return

        final_year = min(end_year, monthly['Year'].max())
        years = range(split_year, final_year + 1)
        if not years:
            print("  Нет годов для валидации.")
            return

        features = select_model_rows(prepare_annual_features(monthly, final_year))
        climatology = station_month_climatology(monthly, years)
        block = f'Валидация ({split_year}-{final_year})'
        for target_var in ('DTR', 'Precip'):
            targets = annual_targets(monthly, features, target_var)
            print(f"\n---> Параметр: {target_var} <---")
            for model_name in self.model_classes:
                print(f"\n  * Модель: {model_name}")
                timings = ForecastTimings()
                predictions, _ = self._annual_model_forecast(
                    features, targets, years, model_name, target_var, dataset_name, timings=timings,
                )
                pairs = paired_predictions(predictions)
                if not predictions.empty:
                    print_monthly_errors(pairs)
                self._report_model(
                    predictions, climatology, timings, block, dataset_name, model_name, target_var,
                    periods=len(years), period_unit='год', pair_count=len(pairs),
                )
            self._save_mlp_diagnostics(validation_filename(dataset_name, target_var, split_year, final_year))

    def print_summary_table(self):
        """Отрисовывает финальную сводную таблицу результатов."""
        print("\n" + "="*110)
        print("                  СВОДНАЯ СРАВНИТЕЛЬНАЯ ТАБЛИЦА ПРОИЗВОДИТЕЛЬНОСТИ И ТОЧНОСТИ МОДЕЛЕЙ")
        print("="*110)
        df_sum = pd.DataFrame(self.summary_table)
        if not df_sum.empty:
            print("ПРОИЗВОДИТЕЛЬНОСТЬ")
            print(df_sum.to_string(index=False))
            print("\nТОЧНОСТЬ ПРОГНОЗОВ")
            print(format_forecast_metrics(self.accuracy_table))
        print("="*110 + "\n")


def main():
    with DualLogger(REPORT_FILE):
        t_start_global = time.perf_counter()

        print("="*100)
        print("      ОТЧЕТ ПО ВРЕМЕНИ ОБУЧЕНИЯ, СКОРОСТИ ВЫЧИСЛЕНИЙ И ТОЧНОСТИ МОДЕЛЕЙ ПРОГНОЗИРОВАНИЯ")
        print("="*100)
        print(f"Дата и время генерации: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Проект: {PROJECT_DIR}")
        print(f"Файл выгрузки: {REPORT_FILE}")

        reporter = ForecastReporter(base_dir=PROJECT_DIR, root_output_dir=RESULTS_DIR)

        # 1. СТАНДАРТНЫЙ ПРОГНОЗ
        reporter.run_standard_forecast_report(target_year=ANALYSIS_YEAR, dataset_name='METEO_RU')
        reporter.run_standard_forecast_report(target_year=ANALYSIS_YEAR, dataset_name='CRU_CEDA')

        # 2. ДОЛГОСРОЧНАЯ ВАЛИДАЦИЯ
        reporter.run_validation_report(split_year=VALIDATION_START_YEAR, dataset_name='METEO_RU', end_year=VALIDATION_END_YEAR)
        reporter.run_validation_report(split_year=VALIDATION_START_YEAR, dataset_name='CRU_CEDA', end_year=VALIDATION_END_YEAR)

        # 3. ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА
        reporter.print_summary_table()

        t_end_global = time.perf_counter()
        total_glob_time = t_end_global - t_start_global
        print(f">>> ВСЕ РАСЧЕТЫ ЗАВЕРШЕНЫ УСПЕШНО ЗА {total_glob_time:.2f} сек ({total_glob_time/60:.2f} мин) <<<")
        print(f">>> Итоговый текстовый отчет сохранен в: {REPORT_FILE} <<<")


if __name__ == "__main__":
    main()
