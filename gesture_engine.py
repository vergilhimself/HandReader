import csv
import copy
import time
import itertools
import shutil
import threading
import json
from collections import deque, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from enum import Enum

import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    try:
        from tensorflow import lite as tflite
    except ImportError:
        tflite = None


# ================= ИСПОЛНИТЕЛЬ ДЕЙСТВИЙ =================
class ActionExecutor:
    """Исполняет действия, привязанные к жестам."""
    
    def __init__(self):
        self._pyautogui = None
        self._keyboard = None
        self._mouse = None
        self._drag_active = False
        self._mouse_move_active = False
        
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
    
    def _ensure_imports(self):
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
    
    def scroll_up(self, amount=3):
        """Прокрутка вверх."""
        if self._pyautogui:
            self._pyautogui.scroll(amount)
    
    def scroll_down(self, amount=3):
        """Прокрутка вниз."""
        if self._pyautogui:
            self._pyautogui.scroll(-amount)
    
    def press_key(self, key: str):
        """Нажатие клавиши."""
        if self._keyboard:
            self._keyboard.press(key)
            import time
            time.sleep(0.1)
            self._keyboard.release(key)
        elif self._pyautogui:
            self._pyautogui.press(key)
    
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
    
    def home(self):
        """Home — в начало строки/документа."""
        self._press_combo(['home'])
    
    def end(self):
        """End — в конец строки/документа."""
        self._press_combo(['end'])
    
    def ctrl_z(self):
        """Ctrl+Z — Отменить."""
        self._press_combo(['ctrl', 'z'])
    
    def ctrl_c(self):
        """Ctrl+C — Копировать."""
        self._press_combo(['ctrl', 'c'])
    
    def ctrl_v(self):
        """Ctrl+V — Вставить."""
        self._press_combo(['ctrl', 'v'])
    
    def alt_tab(self):
        """Alt+Tab — Переключение окон."""
        self._press_combo(['alt', 'tab'])
    
    def win_d(self):
        """Win+D — Показать рабочий стол."""
        self._press_combo(['win', 'd'])
    
    def print_screen(self):
        """Print Screen — Скриншот."""
        if self._pyautogui:
            self._pyautogui.press('printscreen')
    
    def key_up(self):
        """Стрелка вверх."""
        self._press_key('up')
    
    def key_down(self):
        """Стрелка вниз."""
        self._press_key('down')
    
    def key_left(self):
        """Стрелка влево."""
        self._press_key('left')
    
    def key_right(self):
        """Стрелка вправо."""
        self._press_key('right')
    
    def _press_key(self, key: str):
        """Нажимает одну клавишу."""
        if self._keyboard:
            self._keyboard.press(key)
            import time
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


# ================= ТИПЫ ДЕЙСТВИЙ =================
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
ACTION_DESCRIPTIONS = {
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


@dataclass
class HandDetectionResult:
    handedness: str
    keypoint_label: str
    keypoint_id: int
    confidence: float  # Уверенность топового жеста (0.0 - 1.0)
    probabilities: List[float]  # Вероятности всех классов
    point_history_label: str
    landmarks: List[Tuple[int, int]]
    bounding_box: Tuple[int, int, int, int]


@dataclass
class FrameResult:
    annotated_image: np.ndarray
    hands: List[HandDetectionResult] = field(default_factory=list)


class GestureEngine:
    def __init__(
            self,
            landmarker_model_path: str = "models/hand_landmarker.task",
            keypoint_model_path: str = "models/keypoint_classifier.tflite",
            keypoint_labels_path: str = "models/keypoint_classifier_label.csv",
            history_model_path: Optional[str] = "models/point_history_classifier.tflite",
            history_labels_path: Optional[str] = "models/point_history_classifier_label.csv",
            max_num_hands: int = 1,
            min_detection_confidence: float = 0.4,
            min_tracking_confidence: float = 0.4,
            enable_clahe: bool = True
    ):
        if not Path(landmarker_model_path).exists():
            raise FileNotFoundError(f"Файл {landmarker_model_path} не найден!")

        base_options = python.BaseOptions(model_asset_path=landmarker_model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = 0

        self.enable_clahe = enable_clahe
        self.clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self.history_length = 16
        self.point_history = deque([(0, 0)] * self.history_length, maxlen=self.history_length)

        self.keypoint_interpreter = self._load_tflite_model(keypoint_model_path)
        self.keypoint_labels = self._load_labels(keypoint_labels_path)

        self.history_interpreter = self._load_tflite_model(history_model_path) if history_model_path else None
        self.history_labels = self._load_labels(history_labels_path) if history_labels_path else []

        # Датасет для записи новых жестов
        self.dataset_path = "models/keypoint_dataset.csv"
        self.sample_buffer: List[Tuple[int, List[float]]] = []  # (class_id, landmarks)
        self.dataset_samples: Dict[str, int] = defaultdict(int)  # имя_жеста -> количество
        self._load_dataset_stats()
        
        # Привязка жестов к действиям
        self.action_config_path = "models/gesture_actions.json"
        self.gesture_actions: Dict[str, ActionConfig] = {}  # жест -> действие
        self._load_actions()
        self._last_action_time: Dict[str, float] = {}  # debounce
        
        # Левая рука — для записи сэмплов жестов
        self._landmarks_lock = threading.Lock()
        self.last_left_hand_landmarks: Optional[List[Tuple[int, int]]] = None
        self._is_left_hand_visible = False
        self._current_gesture_id = -1
        self._current_gesture_confidence = 0.0
        
        # Правая рука — для управления мышью
        self.last_right_hand_landmarks: Optional[List[Tuple[int, int]]] = None
        self._is_right_hand_visible = False

    def _load_tflite_model(self, model_path: str):
        if not tflite or not Path(model_path).exists():
            return None
        interpreter = tflite.Interpreter(model_path=model_path, num_threads=2)
        interpreter.allocate_tensors()
        return interpreter

    def _load_labels(self, labels_path: str) -> List[str]:
        if not Path(labels_path).exists():
            return []
        with open(labels_path, encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            return [row[0] for row in reader if row]

    def _load_dataset_stats(self):
        """Загружает статистику по сэмплам из CSV файла."""
        if not Path(self.dataset_path).exists():
            return
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if row and row[0].isdigit():
                    # Просто считаем общее количество
                    self.dataset_samples["total"] += 1

    def save_gesture_sample(self, gesture_name: str, min_confidence: float = 0.0) -> Tuple[bool, str]:
        """
        Сохраняет один сэмпл жеста по имени.
        Использует ЛЕВУЮ руку для записи.
        Возвращает (успех, сообщение).
        """
        with self._landmarks_lock:
            landmarks = self.last_left_hand_landmarks
            is_visible = self._is_left_hand_visible
            current_confidence = self._current_gesture_confidence
        
        if not is_visible or landmarks is None:
            return False, "Левая рука не обнаружена!"
        
        if min_confidence > 0 and current_confidence < min_confidence:
            return False, f"Уверенность слишком низкая: {current_confidence:.2f}"
        
        labels = self.keypoint_labels if self.keypoint_labels else []
        gesture_idx = -1
        for idx, label in enumerate(labels):
            if label == gesture_name:
                gesture_idx = idx
                break
        
        if gesture_idx < 0:
            return False, f"Жест '{gesture_name}' не найден!"
        
        pre_processed = self._pre_process_landmarks(landmarks)
        
        with open(self.dataset_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([gesture_idx, *pre_processed])
        
        return True, f"Сохранено: {gesture_name}"

    def get_dataset_stats(self) -> Dict[str, int]:
        """Возвращает статистику по сэмплам для каждого жеста."""
        stats = defaultdict(int)
        if not Path(self.dataset_path).exists():
            return dict(stats)
        
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if row and row[0].isdigit():
                    idx = int(row[0])
                    if self.keypoint_labels and 0 <= idx < len(self.keypoint_labels):
                        stats[self.keypoint_labels[idx]] += 1
                    else:
                        stats[f"Class_{idx}"] += 1
        return dict(stats)

    def add_gesture_label(self, gesture_name: str) -> Tuple[bool, str]:
        """
        Добавляет новый жест в список меток.
        Возвращает (успех, сообщение).
        """
        if not self.keypoint_labels:
            return False, "Список жестов пуст!"
        
        if gesture_name in self.keypoint_labels:
            return False, f"Жест '{gesture_name}' уже существует!"
        
        # Добавляем метку
        self.keypoint_labels.append(gesture_name)
        
        # Сохраняем в CSV файл
        with open("models/keypoint_classifier_label.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for label in self.keypoint_labels:
                writer.writerow([label])
        
        return True, f"Жест '{gesture_name}' добавлен!"

    def reset_model(self) -> Tuple[bool, str]:
        """
        Сбрасывает модель: удаляет датасет, обученную модель и дефолтные метки.
        Возвращает (успех, сообщение).
        """
        # Удаляем файл датасета
        if Path(self.dataset_path).exists():
            Path(self.dataset_path).unlink()
        
        # Удаляем обученную модель
        model_path = "models/keypoint_classifier.tflite"
        if Path(model_path).exists():
            Path(model_path).unlink()
        
        # Восстанавливаем дефолтные метки
        default_labels = ["Open Palm", "Fist", "Peace", "Thumbs Up", "Pointing"]
        self.keypoint_labels = default_labels.copy()
        
        with open("models/keypoint_classifier_label.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for label in default_labels:
                writer.writerow([label])
        
        # Перезагружаем статистику
        self.dataset_samples.clear()
        self._load_dataset_stats()
        
        # Перезагружаем модель в память (будет None, так как файла нет)
        self.keypoint_interpreter = self._load_tflite_model(model_path)
        
        return True, "Модель и датасет сброшены! Нужно обучить новую модель"

    def delete_sample(self, gesture_name: str) -> Tuple[bool, str]:
        """
        Удаляет один случайный сэмпл жеста.
        Возвращает (успех, сообщение).
        """
        if not Path(self.dataset_path).exists():
            return False, "Датасет пуст!"
        
        # Ищем индекс жеста по имени
        labels = self.keypoint_labels if self.keypoint_labels else []
        gesture_idx = -1
        for idx, label in enumerate(labels):
            if label == gesture_name:
                gesture_idx = idx
                break
        
        if gesture_idx < 0:
            return False, f"Жест '{gesture_name}' не найден!"
        
        # Загружаем датасет
        raw_data = np.loadtxt(self.dataset_path, delimiter=",", dtype=np.float32)
        if raw_data.ndim == 1:
            raw_data = np.expand_dims(raw_data, axis=0)
        
        # Фильтруем сэмплы этого жеста
        mask = raw_data[:, 0] != gesture_idx
        if not np.any(mask):
            return False, f"Нет сэмплов для удаления: {gesture_name}"
        
        # Удаляем один случайный сэмпл
        kept_indices = np.where(mask)[0]
        to_remove = np.random.choice(kept_indices)
        mask[to_remove] = True  # Помечаем на удаление
        
        # Сохраняем обратно
        new_data = raw_data[mask]
        with open(self.dataset_path, "w", newline="", encoding="utf-8") as f:
            for row in new_data:
                writer = csv.writer(f)
                writer.writerow(row)
        
        return True, f"Удалён 1 сэмпл: {gesture_name}"

    def delete_all_samples(self, gesture_name: str) -> Tuple[bool, str]:
        """
        Удаляет все сэмплы жеста.
        Возвращает (успех, сообщение).
        """
        if not Path(self.dataset_path).exists():
            return False, "Датасет пуст!"
        
        # Ищем индекс жеста по имени
        labels = self.keypoint_labels if self.keypoint_labels else []
        gesture_idx = -1
        for idx, label in enumerate(labels):
            if label == gesture_name:
                gesture_idx = idx
                break
        
        if gesture_idx < 0:
            return False, f"Жест '{gesture_name}' не найден!"
        
        # Загружаем датасет
        raw_data = np.loadtxt(self.dataset_path, delimiter=",", dtype=np.float32)
        if raw_data.ndim == 1:
            raw_data = np.expand_dims(raw_data, axis=0)
        
        # Фильтруем: оставляем только сэмплы других жестов
        mask = raw_data[:, 0] != gesture_idx
        if not np.any(mask):
            # Удаляем файл полностью
            Path(self.dataset_path).unlink()
            return True, f"Удалены все сэмплы: {gesture_name}"
        
        # Сохраняем обратно
        new_data = raw_data[mask]
        with open(self.dataset_path, "w", newline="", encoding="utf-8") as f:
            for row in new_data:
                writer = csv.writer(f)
                writer.writerow(row)
        
        return True, f"Удалены все сэмплы: {gesture_name}"

    def delete_gesture(self, gesture_name: str) -> Tuple[bool, str]:
        """
        Удаляет жест из списка и все его сэмплы.
        Возвращает (успех, сообщение).
        """
        if not self.keypoint_labels:
            return False, "Список жестов пуст!"
        
        if gesture_name not in self.keypoint_labels:
            return False, f"Жест '{gesture_name}' не найден!"
        
        if len(self.keypoint_labels) <= 1:
            return False, "Нельзя удалить последний жест!"
        
        # Удаляем сэмплы
        self.delete_all_samples(gesture_name)
        
        # Удаляем из списка меток
        idx = self.keypoint_labels.index(gesture_name)
        self.keypoint_labels.remove(gesture_name)
        
        # Перенумеровываем метки (сдвигаем индексы)
        if Path(self.dataset_path).exists():
            raw_data = np.loadtxt(self.dataset_path, delimiter=",", dtype=np.float32)
            if raw_data.ndim == 1:
                raw_data = np.expand_dims(raw_data, axis=0)
            # Уменьшаем индексы всех классов > удалённого
            mask = raw_data[:, 0] > idx
            raw_data[mask, 0] -= 1
            with open(self.dataset_path, "w", newline="", encoding="utf-8") as f:
                for row in raw_data:
                    writer = csv.writer(f)
                    writer.writerow(row)
        
        # Сохраняем обновлённый список меток
        with open("models/keypoint_classifier_label.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for label in self.keypoint_labels:
                writer.writerow([label])
        
        return True, f"Жест '{gesture_name}' удалён!"

    # ================= ПРИВЯЗКА ЖЕСТОВ К ДЕЙСТВИЯМ =================
    def _load_actions(self):
        """Загружает привязки жестов к действиям из JSON файла."""
        if not Path(self.action_config_path).exists():
            return
        
        try:
            with open(self.action_config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            for gesture_name, action_data in data.items():
                action_type = ActionType(action_data.get("action_type", "left_click"))
                scroll_amount = action_data.get("scroll_amount", 3)
                
                self.gesture_actions[gesture_name] = ActionConfig(
                    action_type=action_type,
                    scroll_amount=scroll_amount
                )
        except (json.JSONDecodeError, KeyError):
            pass

    def _save_actions(self):
        """Сохраняет привязки жестов к действиям в JSON файл."""
        data = {}
        for gesture_name, config in self.gesture_actions.items():
            data[gesture_name] = {
                "action_type": config.action_type.value,
                "scroll_amount": config.scroll_amount
            }
        
        with open(self.action_config_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def set_gesture_action(
        self,
        gesture_name: str,
        action_type: ActionType,
        scroll_amount: int = 3
    ) -> Tuple[bool, str]:
        """
        Устанавливает действие для жеста.
        Возвращает (успех, сообщение).
        """
        if gesture_name not in self.keypoint_labels:
            return False, f"Жест '{gesture_name}' не найден!"
        
        self.gesture_actions[gesture_name] = ActionConfig(
            action_type=action_type,
            scroll_amount=scroll_amount
        )
        
        self._save_actions()
        return True, f"Действие '{action_type.value}' назначено на '{gesture_name}'"

    def get_gesture_action(self, gesture_name: str) -> Optional[ActionConfig]:
        """Возвращает конфигурацию действия для жеста."""
        return self.gesture_actions.get(gesture_name)

    def clear_gesture_action(self, gesture_name: str) -> Tuple[bool, str]:
        """Убирает действие с жеста."""
        if gesture_name not in self.gesture_actions:
            return False, f"У жеста '{gesture_name}' нет действия"
        
        del self.gesture_actions[gesture_name]
        self._save_actions()
        return True, f"Действие убрано с жеста '{gesture_name}'"

    def get_active_actions(self) -> Dict[str, ActionConfig]:
        """Возвращает словарь активных привязок."""
        return self.gesture_actions.copy()

    def load_dataset(self) -> Optional[np.ndarray]:
        """Загружает весь датасет из CSV."""
        if not Path(self.dataset_path).exists():
            return None
        
        raw_data = np.loadtxt(self.dataset_path, delimiter=",", dtype=np.float32)
        if raw_data.ndim == 1:
            raw_data = np.expand_dims(raw_data, axis=0)
        return raw_data

    def train_model(self, labels: List[str], epochs: int = 40, verbose: bool = True) -> Dict:
        """
        Обучает классификатор жестов на основе текущего датасета.
        Возвращает словарь с метриками обучения.
        """
        try:
            import tensorflow as tf
        except ImportError:
            return {"error": "TensorFlow не установлен"}
        
        # Загружаем датасет
        raw_data = self.load_dataset()
        if raw_data is None or len(raw_data) == 0:
            return {"error": "Датасет пуст. Сначала соберите примеры жестов."}
        
        y = raw_data[:, 0].astype(int)
        X = raw_data[:, 1:]
        
        num_classes = len(labels)
        
        if len(np.unique(y)) != num_classes:
            return {"error": f"В датасете найдено {len(np.unique(y))} классов, ожидалось {num_classes}. Проверьте имена жестов."}
        
        # Разделение выборки
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=True
        )
        
        # Архитектура нейросети
        model = tf.keras.models.Sequential([
            tf.keras.layers.Input(shape=(42,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax")
        ])
        
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        # Обучение
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=32,
            validation_data=(X_test, y_test),
            verbose=1 if verbose else 0
        )
        
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        
        # Сохранение модели
        model_save_path = "models/keypoint_classifier.tflite"
        labels_save_path = "models/keypoint_classifier_label.csv"
        
        # Сохранение меток
        with open(labels_save_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for label in labels:
                writer.writerow([label])
        
        # Экспорт в TFLite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        
        with open(model_save_path, "wb") as f:
            f.write(tflite_model)
        
        # Перезагрузка модели
        self.keypoint_interpreter = self._load_tflite_model(model_save_path)
        self.keypoint_labels = self._load_labels(labels_save_path)
        
        return {
            "accuracy": float(test_acc),
            "loss": float(test_loss),
            "samples": len(X),
            "model_path": model_save_path
        }

    def _predict_tflite(self, interpreter, input_vector: list) -> Tuple[int, float, List[float]]:
        """Возвращает: ID лучшего класса, максимальную вероятность и список вероятностей всех классов"""
        if interpreter is None:
            return -1, 0.0, []
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        input_data = np.array([input_vector], dtype=np.float32)
        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])

        # Получаем массив вероятностей (после Softmax)
        probabilities = np.squeeze(output).tolist()
        if isinstance(probabilities, float):
            probabilities = [probabilities]

        class_id = int(np.argmax(probabilities))
        confidence = float(probabilities[class_id])
        return class_id, confidence, probabilities

    @staticmethod
    def _calc_landmarks(w: int, h: int, landmarks_list) -> List[Tuple[int, int]]:
        return [
            (min(int(landmark.x * w), w - 1), min(int(landmark.y * h), h - 1))
            for landmark in landmarks_list
        ]

    @staticmethod
    def _calc_bounding_box(landmarks: List[Tuple[int, int]]) -> Tuple[int, int, int, int]:
        xs = [pt[0] for pt in landmarks]
        ys = [pt[1] for pt in landmarks]
        return min(xs), min(ys), max(xs), max(ys)

    @staticmethod
    def _pre_process_landmarks(landmarks: List[Tuple[int, int]]) -> List[float]:
        temp = copy.deepcopy(landmarks)
        base_x, base_y = temp[0]

        for i in range(len(temp)):
            temp[i] = (temp[i][0] - base_x, temp[i][1] - base_y)

        flat = list(itertools.chain.from_iterable(temp))
        max_val = max(map(abs, flat)) or 1.0
        return [v / max_val for v in flat]

    def process(self, frame: np.ndarray, draw_overlay: bool = True) -> FrameResult:
        debug_image = copy.deepcopy(frame)
        h, w = frame.shape[:2]

        # Сбрасываем флаги видимости для каждого кадра
        with self._landmarks_lock:
            self._is_left_hand_visible = False
            self._is_right_hand_visible = False

        if self.enable_clahe:
            lab = cv.cvtColor(frame, cv.COLOR_BGR2LAB)
            l, a, b = cv.split(lab)
            l_enhanced = self.clahe.apply(l)
            enhanced_lab = cv.merge((l_enhanced, a, b))
            rgb_frame = cv.cvtColor(enhanced_lab, cv.COLOR_LAB2RGB)
        else:
            rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        current_timestamp_ms = int(time.time() * 1000)
        if current_timestamp_ms <= self._last_timestamp_ms:
            current_timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = current_timestamp_ms

        detection_result = self.detector.detect_for_video(mp_image, current_timestamp_ms)
        detected_hands: List[HandDetectionResult] = []

        if detection_result.hand_landmarks:
            for hand_landmarks, handedness_info in zip(
                    detection_result.hand_landmarks, detection_result.handedness
            ):
                landmarks = self._calc_landmarks(w, h, hand_landmarks)
                bbox = self._calc_bounding_box(landmarks)

                raw_handedness = handedness_info[0].category_name
                handedness = "Right" if raw_handedness == "Left" else "Left"

                pre_processed_landmarks = self._pre_process_landmarks(landmarks)
                keypoint_id, confidence, probabilities = self._predict_tflite(
                    self.keypoint_interpreter, pre_processed_landmarks
                )

                keypoint_label = (
                    self.keypoint_labels[keypoint_id]
                    if 0 <= keypoint_id < len(self.keypoint_labels)
                    else "Unknown"
                )

                hand_result = HandDetectionResult(
                    handedness=handedness,
                    keypoint_label=keypoint_label,
                    keypoint_id=keypoint_id,
                    confidence=confidence,
                    probabilities=probabilities,
                    point_history_label="",
                    landmarks=landmarks,
                    bounding_box=bbox,
                )
                detected_hands.append(hand_result)
                
                # Левая рука — для записи сэмплов жестов
                if handedness == "Left":
                    with self._landmarks_lock:
                        self.last_left_hand_landmarks = landmarks
                        self._is_left_hand_visible = True
                        self._current_gesture_id = keypoint_id
                        self._current_gesture_confidence = confidence
                
                # Правая рука — для управления мышью
                if handedness == "Right":
                    with self._landmarks_lock:
                        self.last_right_hand_landmarks = landmarks
                        self._is_right_hand_visible = True

                if draw_overlay:
                    self._draw_overlay(debug_image, hand_result)
                    # Отрисовка панели вероятностей как в Teachable Machine
                    self._draw_probability_bars(debug_image, hand_result)
        return FrameResult(annotated_image=debug_image, hands=detected_hands)

    def execute_gesture_actions(
        self,
        left_hand_label: str,
        left_hand_confidence: float,
        right_hand_label: str,
        right_hand_confidence: float,
        action_executor: 'ActionExecutor'
    ) -> Dict[str, bool]:
        """
        Выполняет действия для распознанных жестов.
        Возвращает словарь {жест: выполнено_ли_действие}.
        """
        results = {}
        min_confidence = 0.5
        
        # Проверяем левую руку (для жестов с действиями)
        if left_hand_label in self.gesture_actions and left_hand_confidence >= min_confidence:
            gesture = left_hand_label
            config = self.gesture_actions[gesture]
            
            now = time.time()
            # Debounce: не чаще 1 раза в 0.5 секунды для одиночных действий
            if config.action_type not in (ActionType.DRAG, ActionType.MOUSE_MOVE):
                last_time = self._last_action_time.get(gesture, 0)
                if now - last_time < 0.5:
                    results[gesture] = False
                    return results
                self._last_action_time[gesture] = now
            
            executed = self._execute_action(config, gesture, action_executor)
            results[gesture] = executed
        else:
            # Сбрасываем debounce когда жест не распознан
            if left_hand_label in self._last_action_time:
                del self._last_action_time[left_hand_label]
            results[left_hand_label] = False
        
        return results

    def _execute_action(
        self,
        config: ActionConfig,
        gesture_name: str,
        executor: 'ActionExecutor'
    ) -> bool:
        """Выполняет одно действие."""
        try:
            if config.action_type == ActionType.LEFT_CLICK:
                executor.left_click()
                return True
            
            elif config.action_type == ActionType.RIGHT_CLICK:
                executor.right_click()
                return True
            
            elif config.action_type == ActionType.DOUBLE_CLICK:
                executor.double_click()
                return True
            
            elif config.action_type == ActionType.DRAG:
                executor.start_drag()
                return True
            
            elif config.action_type == ActionType.SCROLL_UP:
                executor.scroll_up(config.scroll_amount)
                return True
            
            elif config.action_type == ActionType.SCROLL_DOWN:
                executor.scroll_down(config.scroll_amount)
                return True
            
            elif config.action_type == ActionType.KEY_UP:
                executor.key_up()
                return True
            
            elif config.action_type == ActionType.KEY_DOWN:
                executor.key_down()
                return True
            
            elif config.action_type == ActionType.KEY_LEFT:
                executor.key_left()
                return True
            
            elif config.action_type == ActionType.KEY_RIGHT:
                executor.key_right()
                return True
            
            elif config.action_type == ActionType.MOUSE_MOVE:
                executor.enable_mouse_move()
                return True
            
            elif config.action_type == ActionType.HOME:
                executor.home()
                return True
            
            elif config.action_type == ActionType.END:
                executor.end()
                return True
            
            elif config.action_type == ActionType.CTRL_Z:
                executor.ctrl_z()
                return True
            
            elif config.action_type == ActionType.CTRL_C:
                executor.ctrl_c()
                return True
            
            elif config.action_type == ActionType.CTRL_V:
                executor.ctrl_v()
                return True
            
            elif config.action_type == ActionType.ALT_TAB:
                executor.alt_tab()
                return True
            
            elif config.action_type == ActionType.WIN_D:
                executor.win_d()
                return True
            
            elif config.action_type == ActionType.PRINT_SCREEN:
                executor.print_screen()
                return True
            
            return False
        except Exception:
            return False

    def _draw_probability_bars(self, image: np.ndarray, hand: HandDetectionResult):
        """Отрисовка блока с полосами вероятностей для каждого класса"""
        if not self.keypoint_labels or not hand.probabilities:
            return

        h, w = image.shape[:2]
        panel_w = 260
        bar_h = 16
        spacing = 38
        panel_h = len(self.keypoint_labels) * spacing + 40
        start_x = w - panel_w - 20
        start_y = 20

        # Полупрозрачная темная подложка (HUD)
        overlay = image.copy()
        cv.rectangle(overlay, (start_x - 10, start_y - 10), (w - 10, start_y + panel_h), (25, 25, 25), -1)
        cv.addWeighted(overlay, 0.7, image, 0.3, 0, image)

        # Заголовок панели
        cv.putText(image, "Gesture Probabilities:", (start_x, start_y + 15),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        # Рисуем полосу для каждого класса
        for idx, (label, prob) in enumerate(zip(self.keypoint_labels, hand.probabilities)):
            y = start_y + 35 + idx * spacing
            percent = int(prob * 100)

            # Название жеста и процент
            cv.putText(image, f"{label}: {percent}%", (start_x, y),
                       cv.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)

            # Фон полосы (серый)
            bar_y = y + 5
            bar_max_w = panel_w - 20
            cv.rectangle(image, (start_x, bar_y), (start_x + bar_max_w, bar_y + bar_h), (60, 60, 60), -1)

            # Заполненная часть полосы
            fill_w = int(bar_max_w * prob)
            # Если это лидер классификации — подсвечиваем сочным зеленым, остальные — серым/синим
            is_top = (idx == hand.keypoint_id and prob > 0.4)
            bar_color = (0, 255, 128) if is_top else (180, 130, 70)

            if fill_w > 0:
                cv.rectangle(image, (start_x, bar_y), (start_x + fill_w, bar_y + bar_h), bar_color, -1)

    def _draw_overlay(self, image: np.ndarray, hand: HandDetectionResult):
        x1, y1, x2, y2 = hand.bounding_box
        cv.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]
        for p1, p2 in connections:
            cv.line(image, hand.landmarks[p1], hand.landmarks[p2], (255, 255, 255), 2)

        for pt in hand.landmarks:
            cv.circle(image, pt, 4, (0, 128, 255), -1)

        # Текст над рукой с уверенностью в %
        percent = int(hand.confidence * 100)
        text = f"{hand.handedness}: {hand.keypoint_label} ({percent}%)"
        cv.putText(image, text, (x1, max(y1 - 10, 20)), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)