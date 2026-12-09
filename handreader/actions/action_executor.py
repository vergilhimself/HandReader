"""Исполнитель действий, привязанных к жестам."""

import time
from typing import Optional

from handreader.actions.action_types import ActionType


class ActionExecutor:
    """Исполняет действия, привязанные к жестам."""

    def __init__(self):
        self._pyautogui: Optional[object] = None
        self._keyboard: Optional[object] = None
        self._mouse: Optional[object] = None
        self._drag_active = False
        self._mouse_move_active = False

        self._load_imports()

    def _load_imports(self):
        """Загружает ссылки на библиотеки управления вводом."""
        try:
            import pyautogui
            self._pyautogui = pyautogui
        except ImportError:
            pass

        try:
            import keyboard
            self._keyboard = keyboard
        except ImportError:
            pass

    def _ensure_imports(self) -> bool:
        """Убеждается, что необходимые библиотеки импортированы."""
        if self._pyautogui is None:
            try:
                import pyautogui
                self._pyautogui = pyautogui
            except ImportError:
                return False

        if self._keyboard is None:
            try:
                import keyboard
                self._keyboard = keyboard
            except ImportError:
                return False

        return True

    # ================= КЛИКИ =================

    def left_click(self):
        """Левый клик мыши."""
        if self._pyautogui:
            self._pyautogui.click()

    def right_click(self):
        """Правый клик мыши."""
        if self._pyautogui:
            self._pyautogui.rightClick()

    def double_click(self):
        """Двойной клик."""
        if self._pyautogui:
            self._pyautogui.doubleClick()

    # ================= DRAG =================

    def start_drag(self):
        """Начало перетаскивания."""
        if self._pyautogui:
            self._pyautogui.mouseDown()
            self._drag_active = True

    def stop_drag(self):
        """Конец перетаскивания."""
        if self._pyautogui and self._drag_active:
            self._pyautogui.mouseUp()
            self._drag_active = False

    # ================= СКРОЛЛ =================

    def scroll_up(self, amount: int = 3):
        """Прокрутка вверх."""
        if self._pyautogui:
            self._pyautogui.scroll(amount)

    def scroll_down(self, amount: int = 3):
        """Прокрутка вниз."""
        if self._pyautogui:
            self._pyautogui.scroll(-amount)

    # ================= КЛАВИШИ =================

    def press_key(self, key: str):
        """Нажатие клавиши."""
        if self._keyboard:
            self._keyboard.press(key)
            time.sleep(0.1)
            self._keyboard.release(key)
        elif self._pyautogui:
            self._pyautogui.press(key)

    def key_up(self):
        """Стрелка вверх."""
        self._press_key("up")

    def key_down(self):
        """Стрелка вниз."""
        self._press_key("down")

    def key_left(self):
        """Стрелка влево."""
        self._press_key("left")

    def key_right(self):
        """Стрелка вправо."""
        self._press_key("right")

    def _press_key(self, key: str):
        """Нажимает одну клавишу."""
        if self._keyboard:
            self._keyboard.press(key)
            time.sleep(0.1)
            self._keyboard.release(key)
        elif self._pyautogui:
            self._pyautogui.press(key)

    def _press_combo(self, keys: list):
        """Нажимает комбинацию клавиш."""
        if self._keyboard:
            self._keyboard.press(keys[0])
            for key in keys[1:]:
                self._keyboard.press(key)
            for key in reversed(keys):
                self._keyboard.release(key)
        elif self._pyautogui:
            self._pyautogui.hotkey(*keys)

    # ================= КОМБО =================

    def home(self):
        """Home — в начало строки/документа."""
        self._press_combo(["home"])

    def end(self):
        """End — в конец строки/документа."""
        self._press_combo(["end"])

    def ctrl_z(self):
        """Ctrl+Z — Отменить."""
        self._press_combo(["ctrl", "z"])

    def ctrl_c(self):
        """Ctrl+C — Копировать."""
        self._press_combo(["ctrl", "c"])

    def ctrl_v(self):
        """Ctrl+V — Вставить."""
        self._press_combo(["ctrl", "v"])

    def alt_tab(self):
        """Alt+Tab — Переключение окон."""
        self._press_combo(["alt", "tab"])

    def win_d(self):
        """Win+D — Показать рабочий стол."""
        self._press_combo(["win", "d"])

    def print_screen(self):
        """Print Screen — Скриншот."""
        if self._pyautogui:
            self._pyautogui.press("printscreen")

    # ================= ФЛАГИ =================

    def enable_mouse_move(self):
        """Включает управление мышью через жест."""
        self._mouse_move_active = True

    def disable_mouse_move(self):
        """Выключает управление мышью через жест."""
        self._mouse_move_active = False

    def is_mouse_move_active(self) -> bool:
        """Проверяет, активно ли управление мышью."""
        return self._mouse_move_active

    def is_drag_active(self) -> bool:
        """Проверяет, активно ли перетаскивание."""
        return self._drag_active
