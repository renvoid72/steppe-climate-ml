"""Запись консольного отчёта в файл."""

import sys


class DualLogger:
    """На время отчёта дублирует stdout в консоль и в текстовый файл."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open('w', encoding='utf-8')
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
