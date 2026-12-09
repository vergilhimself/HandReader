"""Типы действий, конфигурации и константы."""

from enum import Enum
from dataclasses import dataclass
from typing import Dict


class ActionType(Enum):
    """Типы действий, которые можно привязать к жесту."""
    LEFT_CLICK = "left_click"
    RIGHT_CLICK = "right_click"
    DOUBLE_CLICK = "double_click"
    DRAG = "drag"
    SCROLL_UP = "scroll_up"
    SCROLL_DOWN = "scroll_down"
    KEY_UP = "key_up"
    KEY_DOWN = "key_down"
    KEY_LEFT = "key_left"
    KEY_RIGHT = "key_right"
    MOUSE_MOVE = "mouse_move"
    HOME = "home"
    END = "end"
    CTRL_Z = "ctrl_z"
    CTRL_C = "ctrl_c"
    CTRL_V = "ctrl_v"
    ALT_TAB = "alt_tab"
    WIN_D = "win_d"
    PRINT_SCREEN = "print_screen"


# Список всех действий для отображения в UI
ACTION_LIST = [a.value for a in ActionType]

ACTION_DESCRIPTIONS: Dict[str, str] = {
    "left_click": "Левый клик мыши",
    "right_click": "Правый клик мыши",
    "double_click": "Двойной клик",
    "drag": "Перетаскивание (удерживать жест)",
    "scroll_up": "Прокрутка вверх",
    "scroll_down": "Прокрутка вниз",
    "key_up": "Стрелка вверх (↑)",
    "key_down": "Стрелка вниз (↓)",
    "key_left": "Стрелка влево (←)",
    "key_right": "Стрелка вправо (→)",
    "mouse_move": "Движение мыши жестом",
    "home": "Home (в начало строки/документа)",
    "end": "End (в конец строки/документа)",
    "ctrl_z": "Ctrl+Z (Отменить)",
    "ctrl_c": "Ctrl+C (Копировать)",
    "ctrl_v": "Ctrl+V (Вставить)",
    "alt_tab": "Alt+Tab (Переключение окон)",
    "win_d": "Win+D (Показать рабочий стол)",
    "print_screen": "Print Screen (Скриншот)",
}


@dataclass
class ActionConfig:
    """Конфигурация действия для жеста."""
    action_type: ActionType
    scroll_amount: int = 3  # Для скролла
    is_active: bool = False  # Активно ли действие сейчас
