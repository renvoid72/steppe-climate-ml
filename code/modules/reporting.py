"""Запись консольного отчёта в файл."""

import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from .forecast_metrics import calculate_climatology_comparison, format_forecast_metrics, paired_predictions
from .run_progress import full_run_active
from .validation_results import format_validation_coverage


class DualLogger:
    """На время отчёта дублирует stdout в консоль и в текстовый файл."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent, delete=False)
        self.terminal = sys.stdout
        sys.stdout = self
        return self

    def write(self, message):
        self.terminal.write(message)
        self.file.write(message)

    def flush(self):
        self.terminal.flush()
        self.file.flush()

    def __exit__(self, exc_type, exc_value, traceback):
        sys.stdout = self.terminal
        self.file.close()
        temporary = Path(self.file.name)
        try:
            if exc_type is None:
                temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)


def report_print(*values, **kwargs):
    """Пишет подробности в отчёт, оставляя общий лог компактным."""
    if full_run_active() and isinstance(sys.stdout, DualLogger):
        print(*values, file=sys.stdout.file, **kwargs)
    else:
        print(*values, **kwargs)


class ForecastSummary:
    def __init__(self):
        self.summary_table = []
        self.accuracy_table = []

    def add_result(self, rows, climatology, block, dataset, target, model, timing, *, evaluation_period=None):
        info = {'Блок': block, 'Датасет': dataset, 'Параметр': target, 'Модель': model}
        metrics = calculate_climatology_comparison(rows, climatology, target)
        values = {}
        if timing is None:
            report_print('Время не записано.')
        else:
            fit, predict = timing['fit_seconds'], timing['predict_seconds']
            values = {'Fit Time (с)': fit, 'Predict Time (с)': predict, 'Total Time (с)': fit + predict,
                      'Скорость (зап/с)': timing['predictions'] / predict if predict else 0}
            if 'device' in timing:
                values['Устройство'] = timing['device']
        pairs = paired_predictions(rows)
        report_print(f'Месячных прогнозов: {len(rows)}, пар с фактом: {len(pairs)}')
        if evaluation_period is not None:
            report_print(format_validation_coverage(pairs['Date'], evaluation_period, include_missing=True))
        report_print(format_forecast_metrics(metrics))
        self.summary_table.append({**info, **values})
        self.accuracy_table.extend({**info, **row} for row in metrics)
        return metrics

    def print_final_summary(self):
        if self.summary_table:
            report_print('ПРОИЗВОДИТЕЛЬНОСТЬ')
            report_print(pd.DataFrame(self.summary_table).to_string(index=False, na_rep='—', float_format='{:.4f}'.format))
            report_print('ТОЧНОСТЬ ПРОГНОЗОВ')
            report_print(format_forecast_metrics(self.accuracy_table))
