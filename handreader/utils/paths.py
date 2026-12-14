"""Утилиты для получения путей к данным."""

import os
import shutil
import sys
from pathlib import Path


def _get_persistent_data_dir() -> Path:
    """
    Возвращает постоянную директорию для данных приложения.
    
    В EXE — папка data/ рядом с exe (portable-режим).
    В Python — корень проекта.
    """
    if getattr(sys, 'frozen', False):
        # Запуск из скомпилированного exe — данные рядом с exe
        exe_dir = Path(sys.executable).parent
        data_dir = exe_dir / 'data'
        data_dir.mkdir(parents=True, exist_ok=True)
        
        # Копируем начальные файлы из _MEIPASS (только для --onefile режима)
        # В portable-режиме (--onedir) sys._MEIPASS не существует
        meipass = getattr(sys, '_MEIPASS', None)
        if meipass and Path(meipass).exists():
            meipass = Path(meipass)
            if (meipass / 'models').exists():
                models_src = meipass / 'models'
                models_dst = data_dir / 'models'
                models_dst.mkdir(parents=True, exist_ok=True)
                
                for src_file in models_src.iterdir():
                    dst_file = models_dst / src_file.name
                    if not dst_file.exists():
                        shutil.copy2(str(src_file), str(dst_file))
        
        return data_dir
    else:
        # Запуск из Python — ищем корень проекта
        current = Path(__file__).resolve().parent
        while current.parent != current:
            if (current / 'models').exists() and (current / 'handreader').exists():
                return current
            current = current.parent
        return Path(__file__).resolve().parents[1]


def get_data_path(relative_path: str) -> str:
    """
    Возвращает правильный путь к файлу/папке как для exe, так и для Python.
    
    В EXE данные хранятся в data/ рядом с exe (portable-режим).
    В Python — в корневой папке проекта.
    """
    base_path = _get_persistent_data_dir()
    return str(base_path / relative_path)
