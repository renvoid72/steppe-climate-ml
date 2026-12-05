import warnings
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from modules.reporting import DualLogger, report_print
from modules.run_progress import (
    RunProgress, progress_job, progress_update, report_tuning_time, run_step, stage_cache,
)


class TerminalOutput(StringIO):
    def isatty(self):
        return True


class RunProgressTest(TestCase):
    def test_log_matches_console_and_keeps_detail_in_the_report(self):
        output = StringIO()
        with TemporaryDirectory() as folder, redirect_stdout(output):
            root = Path(folder)
            log = root / 'run_log.txt'
            report = root / 'report.txt'
            with RunProgress(log, ('Подбор', 'Отчёт'), interval=100):
                with run_step('Подбор'):
                    with progress_job('CRU · DTR · MLP', 4, 'обучений'):
                        progress_update(2, '2023-02')
                        progress_update(4, '2023-03')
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
            self.assertIn('Готово · CRU · DTR · MLP · 4/4 обучений', output.getvalue())
            self.assertNotIn('2/4', output.getvalue())
            self.assertNotRegex(output.getvalue(), r'[\r\x1b]')
            self.assertIn('из кэша 1', output.getvalue())
            self.assertIn('предупреждений 1', output.getvalue())
            self.assertIn('(1.2 с)', output.getvalue())

    def test_terminal_redraws_one_group_at_a_time_and_keeps_warning_lines(self):
        with TemporaryDirectory() as folder, redirect_stdout(TerminalOutput()) as output, patch.dict('os.environ', TERM='xterm'):
            log = Path(folder) / 'run_log.txt'
            with RunProgress(log, ('Подбор',), interval=100) as run:
                with run_step('Подбор'):
                    with progress_job('RF', 3, 'обучений'):
                        progress_update(1, skipped=1)
                        run.draw_bar(run.group.started + 75)
                        warnings.warn('проверка вывода', UserWarning)
                        progress_update(2)
                    with progress_job('KNN', 1, 'обучений'):
                        progress_update(skipped=1)

            terminal = output.getvalue()
            self.assertRegex(terminal, r'Расчёт · RF\n\r[^\n]*  0% · 0/3 обучений')
            self.assertIn('50% · 1/2 обучений · 00:01:15', terminal)
            self.assertIn('Предупреждение · UserWarning · проверка вывода\n', terminal)
            self.assertRegex(terminal, r'100% · 2/2 обучений · \d\d:\d\d:\d\d\nРасчёт · KNN\n\r[^\n]*  0%')
            self.assertEqual(terminal.count('100%'), 1)
            plain = log.read_text(encoding='utf-8')
            self.assertIn('Готово · RF · 2/2 обучений', plain)
            self.assertRegex(plain, r'KNN · 0/0 обучений · \d\d:\d\d:\d\d · пропущено')
            self.assertNotRegex(plain, r'[\r\x1b]|50%')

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
