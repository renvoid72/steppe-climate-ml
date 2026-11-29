"""Делает скрипты проекта доступными для тестов."""

from pathlib import Path
import sys


CODE_DIR = Path(__file__).resolve().parents[1] / 'code'
sys.path.insert(0, str(CODE_DIR))
