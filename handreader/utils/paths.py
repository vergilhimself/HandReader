"""Утилиты для получения путей к данным."""

import sys
from pathlib import Path


def get_project_root() -> Path:
    """Определяет корень проекта для exe и для Python."""
    if getattr(sys, 'frozen', False):
        # Запуск из скомпилированного exe
        return Path(sys._MEIPASS)
    else:
        # Запуск из Python — ищем корень проекта вверх по дереву
        current = Path(__file__).resolve().parent
        while current.parent != current:
            if (current / "models").exists() and (current / "handreader").exists():
                return current
            current = current.parent
        # Фоллбэк на корень проекта
        return Path(__file__).resolve().parents[1]


def get_data_path(relative_path: str) -> str:
    """
    Возвращает правильный путь к файлу/папке как для exe, так и для Python.
    
    При запуске из exe данные лежат в sys._MEIPASS.
    При запуске из Python — в корневой папке проекта.
    """
    base_path = get_project_root()
    return str(base_path / relative_path)
