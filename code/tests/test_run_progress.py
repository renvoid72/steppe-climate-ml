import warnings
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from modules.reporting import DualLogger, report_print
from modules.run_progress import (
    RunProgress, progress_job, progress_update, report_tuning_time, run_step, stage_cache,
)


class RunProgressTest(TestCase):
    def test_log_matches_console_and_keeps_detail_in_the_report(self):
        output = StringIO()
        with TemporaryDirectory() as folder, redirect_stdout(output):
            root = Path(folder)
            log = root / 'run_log.txt'
            report = root / 'report.txt'
            with RunProgress(log, ('Подбор', 'Отчёт'), interval=100) as run:
                with run_step('Подбор', 2):
                    with progress_job('CRU · DTR · MLP', 4, 'обучений'):
                        progress_update(2, '2023-02')
                        run.status(run.last_status + 1, force=True)
                        report_tuning_time('CRU · DTR · MLP', 1.25)
                    warnings.warn('тестовое предупреждение', UserWarning)
                with run_step('Отчёт'):
                    stage_cache()
                    with DualLogger(report):
                        report_print('подробная таблица')
                        print('отчёт записан')
            self.assertEqual(log.read_text(encoding='utf-8'), output.getvalue())
            self.assertIn('подробная таблица', report.read_text(encoding='utf-8'))
            self.assertNotIn('подробная таблица', output.getvalue())
            self.assertIn('[█▎░░░┃░░░░░]', output.getvalue())
            self.assertIn('2/4 обучений · 2023-02', output.getvalue())
            self.assertIn('из кэша 1', output.getvalue())
            self.assertIn('предупреждений 1', output.getvalue())
            self.assertIn('(1.2 с)', output.getvalue())

    def test_interrupted_stage_leaves_a_log_and_restores_stdout(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()) as output:
            log = Path(folder) / 'run_log.txt'
            with self.assertRaisesRegex(RuntimeError, 'проверка'):
                with RunProgress(log, ('Подбор',)):
                    with run_step('Подбор'):
                        raise RuntimeError('проверка')
            print('после запуска')
            text = log.read_text(encoding='utf-8')
            self.assertIn('Запуск прерван · RuntimeError · проверка', text)
            self.assertRegex(text, r'Подбор · \d\d:\d\d:\d\d · прерван')
            self.assertNotIn('после запуска', text)
            self.assertTrue(output.getvalue().endswith('после запуска\n'))
