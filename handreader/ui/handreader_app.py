import math
import re
import sys
import threading
import time
from typing import Optional, Dict
import cv2 as cv
import numpy as np
from PIL import Image
import customtkinter as ctk

# Add project root to sys.path for direct script execution
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))

from handreader.core.gesture_engine import GestureEngine
from handreader.actions.action_types import ACTION_LIST, ActionType
from handreader.actions.action_executor import ActionExecutor
from handreader.core.action_controller import ActionController

# Настройки оформления CustomTkinter
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class HandReaderApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("HandReader Studio — Touchless PC Control")
        self.geometry("1280x820")
        self.minsize(1100, 720)

        # 1. Инициализация ядерных модулей
        self.engine = GestureEngine(
            keypoint_model_path="models/keypoint_classifier.tflite",
            keypoint_labels_path="models/keypoint_classifier_label.csv",
        )
        self.action_ctrl = ActionController(
            box_margin_x=0.18,
            box_margin_y=0.18,
            click_press_ratio=0.32,
            click_release_ratio=0.42,
            beta=0.65,
            deadzone=0.0022
        )
        self.action_executor = ActionExecutor()

        # 2. Флаги и переменные состояния
        self.is_running = True
        self.camera_paused = False
        self.mouse_enabled = False
        self.commands_enabled = False
        self.show_screen_box = True
        self.show_skeleton = True
        self.show_probabilities = True

        # Телеметрия
        self.fps = 0
        self.detected_gesture = "None"
        self.confidence = 0.0
        self.is_lmb = False
        self.is_rmb = False
        self.active_actions = {}  # {жест: выполнено_ли_действие}

        # Состояние записи
        self.last_save_time = 0  # Для ограничения частоты сохранения
        
        # Кэш статистики для оптимизации
        self._stats_cache = {}
        self._stats_cache_time = 0
        self._stats_cache_duration = 0.5  # Обновлять статистику не чаще 2 раз/сек

        # Привязка клавиш
        self.bind('<space>', self._on_space_press)

        # Буфер для передачи кадров между потоками
        self.latest_frame: Optional[np.ndarray] = None
        self.frame_lock = threading.Lock()

        # 3. Построение графического интерфейса
        self._build_ui()
        
        # Инициализация списка жестов и dropdown
        self._refresh_gestures_list()
        self._update_gesture_dropdown()
        self._update_action_gesture_dropdown()

        # 4. Запуск камеры в отдельном рабочем потоке
        self.cap = cv.VideoCapture(0)
        self.cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

        self.worker_thread = threading.Thread(target=self._video_loop, daemon=True)
        self.worker_thread.start()

        # 5. Цикл обновления UI (таймер Tkinter ~45 FPS)
        self.focus_set()  # Фокус на окне для захвата клавиш
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._update_gui()

    def _build_ui(self):
        # Главная сетка: 2 колонки (слева видео, справа панель)
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ================= ЛЕВАЯ ПАНЕЛЬ (ВИДЕО) =================
        self.left_frame = ctk.CTkFrame(self, corner_radius=15)
        self.left_frame.grid(row=0, column=0, padx=(15, 10), pady=15, sticky="nsew")
        self.left_frame.grid_rowconfigure(1, weight=1)
        self.left_frame.grid_columnconfigure(0, weight=1)

        # Верхняя панель видео
        self.video_header = ctk.CTkFrame(self.left_frame, fg_color="transparent")
        self.video_header.grid(row=0, column=0, padx=15, pady=(10, 5), sticky="ew")

        self.lbl_stream_title = ctk.CTkLabel(
            self.video_header,
            text="🎥 Видеопоток в реальном времени (1280x720)",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        self.lbl_stream_title.pack(side="left")

        # Контейнер для вывода изображения
        self.video_label = ctk.CTkLabel(self.left_frame, text="Запуск камеры...", corner_radius=12)
        self.video_label.grid(row=1, column=0, padx=15, pady=10, sticky="nsew")

        # Нижняя панель управления видео
        self.video_footer = ctk.CTkFrame(self.left_frame, fg_color="transparent")
        self.video_footer.grid(row=2, column=0, padx=15, pady=(5, 12), sticky="ew")

        self.btn_pause = ctk.CTkButton(
            self.video_footer,
            text="⏸ Пауза камеры",
            width=140,
            command=self._toggle_camera_pause
        )
        self.btn_pause.pack(side="left", padx=(0, 15))

        self.chk_box = ctk.CTkCheckBox(
            self.video_footer,
            text="Рамка экрана",
            command=self._toggle_screen_box
        )
        self.chk_box.select()
        self.chk_box.pack(side="left", padx=10)

        self.chk_skeleton = ctk.CTkCheckBox(
            self.video_footer,
            text="Скелет руки",
            command=self._toggle_skeleton
        )
        self.chk_skeleton.select()
        self.chk_skeleton.pack(side="left", padx=10)

        # ================= ПРАВАЯ ПАНЕЛЬ (НАСТРОЙКИ) =================
        self.right_frame = ctk.CTkScrollableFrame(self, corner_radius=15, width=340)
        self.right_frame.grid(row=0, column=1, padx=(10, 15), pady=15, sticky="nsew")

        # 1. Заголовок и главный переключатель
        lbl_app = ctk.CTkLabel(
            self.right_frame,
            text="🖐️ HandReader Studio",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        lbl_app.pack(anchor="w", pady=(5, 12))

        self.switch_mouse = ctk.CTkSwitch(
            self.right_frame,
            text="Управление мышью (ПК)",
            font=ctk.CTkFont(size=15, weight="bold"),
            progress_color="#10b981",
            command=self._toggle_mouse_control
        )
        self.switch_mouse.pack(fill="x", pady=(0, 15))

        self.switch_left_mouse = ctk.CTkSwitch(
            self.right_frame,
            text="Команды (ЛК)",
            font=ctk.CTkFont(size=15, weight="bold"),
            progress_color="#8b5cf6",
            command=self._toggle_left_mouse_control
        )
        self.switch_left_mouse.pack(fill="x", pady=(0, 15))

        # 2. Карточка статуса и индикаторов
        lbl_sec_status = ctk.CTkLabel(
            self.right_frame,
            text="СТАТУС И ТЕЛЕМЕТРИЯ",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="gray"
        )
        lbl_sec_status.pack(anchor="w", pady=(5, 4))

        self.status_card = ctk.CTkFrame(self.right_frame, corner_radius=10, fg_color="#2b2d30")
        self.status_card.pack(fill="x", pady=(0, 15), padx=2)

        self.lbl_fps = ctk.CTkLabel(self.status_card, text="FPS: --", font=ctk.CTkFont(size=13))
        self.lbl_fps.pack(anchor="w", padx=12, pady=(8, 2))

        self.lbl_gesture = ctk.CTkLabel(
            self.status_card,
            text="Жест: Ожидание руки...",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#60a5fa"
        )
        self.lbl_gesture.pack(anchor="w", padx=12, pady=2)

        # Индикаторы кликов
        self.btn_status_box = ctk.CTkFrame(self.status_card, fg_color="transparent")
        self.btn_status_box.pack(fill="x", padx=12, pady=(6, 10))

        self.badge_lmb = ctk.CTkLabel(
            self.btn_status_box,
            text="ЛКМ: ВЫКЛ",
            width=100,
            corner_radius=6,
            fg_color="#374151",
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.badge_lmb.pack(side="left", padx=(0, 8))

        self.badge_rmb = ctk.CTkLabel(
            self.btn_status_box,
            text="ПКМ: ВЫКЛ",
            width=100,
            corner_radius=6,
            fg_color="#374151",
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.badge_rmb.pack(side="left")

        # 3. СПИСОК ЖЕСТОВ
        lbl_sec_gestures = ctk.CTkLabel(
            self.right_frame,
            text="СПИСОК ЖЕСТОВ",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="gray"
        )
        lbl_sec_gestures.pack(anchor="w", pady=(5, 4))

        self.gestures_card = ctk.CTkFrame(self.right_frame, corner_radius=10, fg_color="#2b2d30")
        self.gestures_card.pack(fill="x", pady=(0, 15), padx=2)

        # Выбор жеста для записи
        self.lbl_select_gesture = ctk.CTkLabel(
            self.gestures_card,
            text="Выберите жест для записи:",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.lbl_select_gesture.pack(pady=(10, 3), padx=10, anchor="w")

        self.gesture_var = ctk.StringVar(value="")
        self.gesture_dropdown = ctk.CTkComboBox(
            self.gestures_card,
            width=280,
            command=self._on_gesture_select,
            state="readonly"
        )
        self.gesture_dropdown.pack(pady=(0, 5), padx=10)

        # Поле ввода для нового жеста
        self.lbl_new_gesture = ctk.CTkLabel(
            self.gestures_card,
            text="Добавить новый жест:",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.lbl_new_gesture.pack(pady=(5, 2), padx=10, anchor="w")

        self.new_gesture_entry = ctk.CTkEntry(
            self.gestures_card,
            width=280,
            height=32,
            placeholder_text="Например: OK sign"
        )
        self.new_gesture_entry.pack(pady=(0, 5), padx=10)

        self.btn_add_gesture = ctk.CTkButton(
            self.gestures_card,
            text="➕ Добавить жест",
            width=280,
            height=32,
            fg_color="#8b5cf6",
            hover_color="#7c3aed",
            command=self._add_gesture
        )
        self.btn_add_gesture.pack(pady=(0, 5), padx=10)

        self.lbl_gesture_status = ctk.CTkLabel(
            self.gestures_card,
            text="",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.lbl_gesture_status.pack(pady=(0, 5))

        # Инструкция по записи
        self.lbl_record_status = ctk.CTkLabel(
            self.gestures_card,
            text="Покажите левую руку и нажмите ПРОБЕЛ",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#9ca3af"
        )
        self.lbl_record_status.pack(pady=(0, 8))

        # Список жестов (скроллируемый)
        self.gestures_list_frame = ctk.CTkScrollableFrame(
            self.gestures_card,
            width=280,
            height=250,
            corner_radius=8
        )
        self.gestures_list_frame.pack(padx=10, pady=(0, 10), fill="x")

        self.gesture_items = {}  # имя_жеста -> виджет
        self._refresh_gestures_list()

        # ================= ПРИВЯЗКА ЖЕСТОВ К ДЕЙСТВИЯМ =================
        lbl_sec_actions = ctk.CTkLabel(
            self.gestures_card,
            text="ПРИВЯЗКА К ДЕЙСТВИЯМ",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="gray"
        )
        lbl_sec_actions.pack(pady=(15, 4), padx=2)

        self.actions_card = ctk.CTkFrame(self.gestures_card, corner_radius=10, fg_color="#2b2d30")
        self.actions_card.pack(fill="x", pady=(0, 15), padx=2)

        self.lbl_action_gesture = ctk.CTkLabel(
            self.actions_card,
            text="Выберите жест:",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.lbl_action_gesture.pack(pady=(10, 3), padx=10, anchor="w")

        self.action_gesture_var = ctk.StringVar(value="")
        self.action_gesture_dropdown = ctk.CTkComboBox(
            self.actions_card,
            width=260,
            command=self._on_action_gesture_select,
            state="readonly"
        )
        self.action_gesture_dropdown.pack(pady=(0, 5), padx=10)

        self.lbl_action_type = ctk.CTkLabel(
            self.actions_card,
            text="Действие:",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.lbl_action_type.pack(pady=(5, 3), padx=10, anchor="w")

        self.action_type_var = ctk.StringVar(value="")
        self.action_type_dropdown = ctk.CTkComboBox(
            self.actions_card,
            width=260,
            values=ACTION_LIST,
            state="readonly",
            command=self._on_action_type_change
        )
        self.action_type_dropdown.pack(pady=(0, 5), padx=10)

        # Кнопки управления действиями
        self.btn_apply_action = ctk.CTkButton(
            self.actions_card,
            text="✅ Назначить действие",
            width=260,
            height=32,
            fg_color="#10b981",
            hover_color="#059669",
            command=self._apply_action
        )
        self.btn_apply_action.pack(pady=(5, 3), padx=10)

        self.btn_clear_action = ctk.CTkButton(
            self.actions_card,
            text="❌ Убрать действие",
            width=260,
            height=32,
            fg_color="#ef4444",
            hover_color="#dc2626",
            command=self._clear_action
        )
        self.btn_clear_action.pack(pady=(0, 5), padx=10)

        self.lbl_action_status = ctk.CTkLabel(
            self.actions_card,
            text="",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.lbl_action_status.pack(pady=(0, 8))

        # Кнопка обучения
        self.btn_train = ctk.CTkButton(
            self.gestures_card,
            text="🧠 Обучить модель",
            width=280,
            height=36,
            fg_color="#3b82f6",
            hover_color="#2563eb",
            command=self._train_model
        )
        self.btn_train.pack(pady=(0, 10), padx=10)

        self.lbl_train_status = ctk.CTkLabel(
            self.gestures_card,
            text="",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.lbl_train_status.pack(pady=(0, 5))

        # Кнопка сброса
        self.btn_reset = ctk.CTkButton(
            self.gestures_card,
            text="🗑 Сбросить модель",
            width=280,
            height=36,
            fg_color="#ef4444",
            hover_color="#dc2626",
            command=self._reset_model
        )
        self.btn_reset.pack(pady=(5, 10), padx=10)

        # 4. ТОНКАЯ НАСТРОЙКА МЫШИ
        lbl_sec_tune = ctk.CTkLabel(
            self.right_frame,
            text="ТОНКАЯ НАСТРОЙКА МЫШИ",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="gray"
        )
        lbl_sec_tune.pack(anchor="w", pady=(5, 4))

        self.tune_card = ctk.CTkFrame(self.right_frame, corner_radius=10, fg_color="#2b2d30")
        self.tune_card.pack(fill="x", pady=(0, 15), padx=2)

        # Слайдер: Размер рабочей зоны (Margin)
        self.lbl_margin_title = ctk.CTkLabel(
            self.tune_card,
            text="Размер рабочей зоны экрана:",
            font=ctk.CTkFont(size=13)
        )
        self.lbl_margin_title.pack(anchor="w", padx=12, pady=(10, 0))

        self.slider_margin = ctk.CTkSlider(
            self.tune_card,
            from_=0.10,
            to=0.35,
            number_of_steps=25,
            command=self._on_margin_change
        )
        self.slider_margin.set(self.action_ctrl.margin_x)
        self.slider_margin.pack(fill="x", padx=12, pady=(2, 8))

        # Слайдер: Порог смыкания для клика
        self.lbl_click_title = ctk.CTkLabel(
            self.tune_card,
            text="Чувствительность клика (смыкание):",
            font=ctk.CTkFont(size=13)
        )
        self.lbl_click_title.pack(anchor="w", padx=12, pady=(4, 0))

        self.slider_click = ctk.CTkSlider(
            self.tune_card,
            from_=0.20,
            to=0.45,
            number_of_steps=25,
            command=self._on_click_ratio_change
        )
        self.slider_click.set(self.action_ctrl.click_press_ratio)
        self.slider_click.pack(fill="x", padx=12, pady=(2, 8))

        # Слайдер: Мертвая зона (Deadzone)
        self.lbl_deadzone_title = ctk.CTkLabel(
            self.tune_card,
            text="Мертвая зона покоя (гашение тремора):",
            font=ctk.CTkFont(size=13)
        )
        self.lbl_deadzone_title.pack(anchor="w", padx=12, pady=(4, 0))

        self.slider_deadzone = ctk.CTkSlider(
            self.tune_card,
            from_=0.0010,
            to=0.0060,
            number_of_steps=25,
            command=self._on_deadzone_change
        )
        self.slider_deadzone.set(self.action_ctrl.deadzone)
        self.slider_deadzone.pack(fill="x", padx=12, pady=(2, 8))

        # Слайдер: Отзывчивость/Скорость разгона (Beta)
        self.lbl_beta_title = ctk.CTkLabel(
            self.tune_card,
            text="Отзывчивость / Разгон (Beta):",
            font=ctk.CTkFont(size=13)
        )
        self.lbl_beta_title.pack(anchor="w", padx=12, pady=(4, 0))

        self.slider_beta = ctk.CTkSlider(
            self.tune_card,
            from_=0.2,
            to=1.2,
            number_of_steps=20,
            command=self._on_beta_change
        )
        self.slider_beta.set(self.action_ctrl.filter_x.beta)
        self.slider_beta.pack(fill="x", padx=12, pady=(2, 12))

        # Подсказка
        lbl_hint = ctk.CTkLabel(
            self.right_frame,
            text="💡 Правая рука — управление мышью (ПРОБЕЛ для записи)\n• Левая рука — команды через жесты\n• Указательный — прицел\n• Средний + Большой — ЛКМ\n• Безымянный + Большой — ПКМ",
            font=ctk.CTkFont(size=12),
            text_color="gray",
            justify="left"
        )
        lbl_hint.pack(anchor="w", padx=4, pady=10)

    # ================= УПРАВЛЕНИЕ ЖЕСТАМИ =================
    def _on_space_press(self, event):
        """Обработчик нажатия пробела для записи сэмпла."""
        if not self.engine.keypoint_labels:
            self.lbl_record_status.configure(text="Нет жестов!", text_color="#ef4444")
            return
        
        gesture_name = self.gesture_var.get()
        if not gesture_name:
            gesture_name = self.engine.keypoint_labels[0]
            self.gesture_var.set(gesture_name)
        
        # Ограничение частоты 3.3 FPS
        now = time.time()
        if now - self.last_save_time < 0.3:
            return
        self.last_save_time = now
        
        # Сохраняем сэмпл (только если рука обнаружена на кадре)
        success, msg = self.engine.save_gesture_sample(gesture_name)
        if success:
            # Обновляем только счётчик без пересоздания виджетов
            self._update_gesture_count(gesture_name)
            self.lbl_record_status.configure(
                text=f"✅ {msg}",
                text_color="#10b981"
            )
            # Через 2 секунды возвращаем нейтральный текст
            self.after(2000, lambda: self.lbl_record_status.configure(
                text="Покажите левую руку и нажмите ПРОБЕЛ",
                text_color="#9ca3af"
            ))
        else:
            self.lbl_record_status.configure(text=f"❌ {msg}", text_color="#ef4444")

    def _update_gesture_dropdown(self):
        """Обновляет выпадающий список жестов."""
        if self.engine.keypoint_labels:
            self.gesture_dropdown.configure(values=self.engine.keypoint_labels)
            if not self.gesture_var.get() and self.engine.keypoint_labels:
                self.gesture_var.set(self.engine.keypoint_labels[0])

    def _update_action_gesture_dropdown(self):
        """Обновляет выпадающий список жестов для привязки действий."""
        if self.engine.keypoint_labels:
            self.action_gesture_dropdown.configure(values=self.engine.keypoint_labels)
            if not self.action_gesture_var.get() and self.engine.keypoint_labels:
                self.action_gesture_var.set(self.engine.keypoint_labels[0])

    def _on_gesture_select(self, value):
        """Обработчик выбора жеста из списка."""
        self.gesture_var.set(value)

    def _get_cached_stats(self) -> Dict[str, int]:
        """Возвращает кэшированную статистику с обновлением."""
        now = time.time()
        if now - self._stats_cache_time > self._stats_cache_duration:
            self._stats_cache = self.engine.get_dataset_stats()
            self._stats_cache_time = now
        return self._stats_cache

    def _update_gesture_count(self, gesture_name: str):
        """Обновляет только счётчик жеста без пересоздания виджетов."""
        if gesture_name not in self.gesture_items:
            return
        
        stats = self._get_cached_stats()
        count = stats.get(gesture_name, 0)
        
        # Обновляем только текст
        item = self.gesture_items[gesture_name]
        current_text = item["label"].cget("text")
        # Заменяем только число, сохраняя название жеста
        new_text = re.sub(r'\d+ сэмп\.', f'{count} сэмп.', current_text)
        item["label"].configure(text=new_text)

    def _refresh_gestures_list(self):
        """Обновляет список жестов с отображением количества сэмплов."""
        self._full_refresh_gestures_list()

    def _full_refresh_gestures_list(self):
        """Полностью пересоздаёт список жестов (вызывается редко)."""
        # Очищаем старые элементы
        for widget in self.gestures_list_frame.winfo_children():
            widget.destroy()
        self.gesture_items.clear()

        if not self.engine.keypoint_labels:
            lbl = ctk.CTkLabel(
                self.gestures_list_frame,
                text="Модель не загружена",
                font=ctk.CTkFont(size=12),
                text_color="gray"
            )
            lbl.pack(pady=20)
            return

        # Обновляем dropdown
        self._update_gesture_dropdown()
        
        stats = self._get_cached_stats()
        
        for gesture_name in self.engine.keypoint_labels:
            count = stats.get(gesture_name, 0)
            
            # Карточка жеста
            gesture_frame = ctk.CTkFrame(
                self.gestures_list_frame,
                corner_radius=6,
                fg_color="#374151"
            )
            gesture_frame.pack(fill="x", pady=2, padx=4)

            # Название жеста и количество сэмплов
            lbl_info = ctk.CTkLabel(
                gesture_frame,
                text=f"{gesture_name} — {count} сэмп.",
                font=ctk.CTkFont(size=11),
                anchor="w"
            )
            lbl_info.pack(side="left", padx=5, pady=4)

            # Кнопки управления
            btn_frame = ctk.CTkFrame(gesture_frame, fg_color="transparent")
            btn_frame.pack(side="right", padx=5)

            # Удалить 1 сэмпл
            ctk.CTkButton(
                btn_frame,
                text="−1",
                width=32,
                height=24,
                font=ctk.CTkFont(size=10, weight="bold"),
                fg_color="#7c3aed",
                hover_color="#6d28d9",
                command=lambda g=gesture_name: self._delete_sample(g)
            ).pack(side="left", padx=1)

            # Удалить все сэмплы
            ctk.CTkButton(
                btn_frame,
                text="🗑",
                width=32,
                height=24,
                font=ctk.CTkFont(size=10, weight="bold"),
                fg_color="#ef4444",
                hover_color="#dc2626",
                command=lambda g=gesture_name: self._delete_all_samples(g)
            ).pack(side="left", padx=1)

            # Удалить жест
            ctk.CTkButton(
                btn_frame,
                text="✕",
                width=32,
                height=24,
                font=ctk.CTkFont(size=10, weight="bold"),
                fg_color="#dc2626",
                hover_color="#b91c1c",
                command=lambda g=gesture_name: self._delete_gesture(g)
            ).pack(side="left", padx=1)

            self.gesture_items[gesture_name] = {
                "frame": gesture_frame,
                "label": lbl_info
            }

    def _train_model(self):
        """Запускает обучение модели."""
        if not self.engine.keypoint_labels:
            self.lbl_train_status.configure(text="Нет жестов для обучения!", text_color="#ef4444")
            return
        
        stats = self.engine.get_dataset_stats()
        total_samples = sum(stats.values())
        
        if total_samples < 50:
            self.lbl_train_status.configure(
                text=f"Слишком мало данных ({total_samples}). Нужно минимум 50.",
                text_color="#ef4444"
            )
            return
        
        # Блокируем кнопку на время обучения
        self.btn_train.configure(state="disabled", text="⏳ Обучение...")
        self.lbl_train_status.configure(text="Обучение нейросети...", text_color="#3b82f6")
        
        # Запускаем обучение в отдельном потоке
        def train_thread():
            try:
                result = self.engine.train_model(
                    labels=self.engine.keypoint_labels,
                    epochs=40,
                    verbose=True
                )
                
                # Возвращаемся в главный поток
                self.after(0, lambda: self._on_train_complete(result))
            except Exception as e:
                self.after(0, lambda: self._on_train_complete({"error": str(e)}))
        
        threading.Thread(target=train_thread, daemon=True).start()

    def _on_train_complete(self, result):
        """Обработка завершения обучения."""
        self.btn_train.configure(state="normal", text="🧠 Обучить модель")
        
        if "error" in result:
            error_msg = result["error"]
            # Показываем полную ошибку для отладки
            self.lbl_train_status.configure(
                text=f"Ошибка: {error_msg}", 
                text_color="#ef4444"
            )
        else:
            acc = result.get("accuracy", 0) * 100
            self.lbl_train_status.configure(
                text=f"Готово! Точность: {acc:.1f}% | Сэмплов: {result.get('samples', 0)}",
                text_color="#10b981"
            )
            self._full_refresh_gestures_list()
            self._update_gesture_dropdown()
            self._update_action_gesture_dropdown()

    def _add_gesture(self):
        """Добавляет новый жест в список."""
        gesture_name = self.new_gesture_entry.get().strip()
        if not gesture_name:
            self.lbl_gesture_status.configure(text="Введите имя жеста!", text_color="#ef4444")
            return
        
        success, msg = self.engine.add_gesture_label(gesture_name)
        if success:
            self.new_gesture_entry.delete(0, "end")
            self._full_refresh_gestures_list()
            self._update_gesture_dropdown()
            self._update_action_gesture_dropdown()
            self.lbl_gesture_status.configure(text=msg, text_color="#10b981")
            self.after(2000, lambda: self.lbl_gesture_status.configure(text="", text_color="gray"))
        else:
            self.lbl_gesture_status.configure(text=msg, text_color="#ef4444")

    def _delete_sample(self, gesture_name: str):
        """Удаляет один случайный сэмпл жеста."""
        success, msg = self.engine.delete_sample(gesture_name)
        if success:
            self._update_gesture_count(gesture_name)
            self._show_temp_status(msg, "#10b981")
        else:
            self._show_temp_status(msg, "#ef4444")

    def _delete_all_samples(self, gesture_name: str):
        """Удаляет все сэмплы жеста."""
        success, msg = self.engine.delete_all_samples(gesture_name)
        if success:
            self._update_gesture_count(gesture_name)
            self._show_temp_status(msg, "#10b981")
        else:
            self._show_temp_status(msg, "#ef4444")

    def _delete_gesture(self, gesture_name: str):
        """Удаляет жест из списка и все его сэмплы."""
        # Диалог подтверждения
        confirm = ctk.CTkToplevel(self)
        confirm.title("Подтверждение")
        confirm.geometry("400x200")
        confirm.resizable(False, False)
        
        lbl = ctk.CTkLabel(
            confirm,
            text=f"Удалить жест '{gesture_name}'?\nВсе его сэмплы будут потеряны!",
            font=ctk.CTkFont(size=14, weight="bold"),
            justify="center"
        )
        lbl.pack(pady=(20, 10))
        
        def confirm_delete():
            success, msg = self.engine.delete_gesture(gesture_name)
            if success:
                self._full_refresh_gestures_list()
                self._show_temp_status(msg, "#10b981")
            else:
                self._show_temp_status(msg, "#ef4444")
            confirm.destroy()
        
        btn_frame = ctk.CTkFrame(confirm, fg_color="transparent")
        btn_frame.pack(pady=(0, 20))
        
        ctk.CTkButton(
            btn_frame,
            text="Да, удалить",
            width=140,
            height=36,
            fg_color="#ef4444",
            hover_color="#dc2626",
            command=confirm_delete
        ).pack(side="left", padx=10)
        
        ctk.CTkButton(
            btn_frame,
            text="Отмена",
            width=140,
            height=36,
            fg_color="#374151",
            hover_color="#4b5563",
            command=confirm_delete
        ).pack(side="left", padx=10)

    def _show_temp_status(self, msg: str, color: str):
        """Показывает временное сообщение."""
        self.lbl_gesture_status.configure(text=msg, text_color=color)
        self.after(2000, lambda: self.lbl_gesture_status.configure(text="", text_color="gray"))

    # ================= ПРИВЯЗКА ЖЕСТОВ К ДЕЙСТВИЯМ =================
    def _on_action_gesture_select(self, value):
        """Обработчик выбора жеста для привязки действия."""
        self.action_gesture_var.set(value)
        # Загружаем текущее действие жеста
        config = self.engine.get_gesture_action(value)
        if config:
            self.action_type_var.set(config.action_type.value)
            # Обновляем dropdown
            self.action_type_dropdown.set(config.action_type.value)
        else:
            # Если действия нет, устанавливаем первое действие в списке
            if ACTION_LIST:
                self.action_type_var.set(ACTION_LIST[0])
                self.action_type_dropdown.set(ACTION_LIST[0])

    def _on_action_type_change(self, value):
        """Обработчик выбора типа действия."""
        self.action_type_var.set(value)

    def _apply_action(self):
        """Применяет действие к жесту."""
        gesture_name = self.action_gesture_var.get()
        action_type_str = self.action_type_var.get()
        
        if not gesture_name:
            self.lbl_action_status.configure(text="Выберите жест!", text_color="#ef4444")
            return
        
        if not action_type_str:
            self.lbl_action_status.configure(text="Выберите действие!", text_color="#ef4444")
            return
        
        try:
            action_type = ActionType(action_type_str)
        except ValueError:
            self.lbl_action_status.configure(text="Неизвестное действие!", text_color="#ef4444")
            return
        
        success, msg = self.engine.set_gesture_action(gesture_name, action_type)
        
        if success:
            self.lbl_action_status.configure(text=msg, text_color="#10b981")
            self.after(2000, lambda: self.lbl_action_status.configure(text="", text_color="gray"))
        else:
            self.lbl_action_status.configure(text=msg, text_color="#ef4444")

    def _clear_action(self):
        """Убирает действие с жеста."""
        gesture_name = self.action_gesture_var.get()
        
        if not gesture_name:
            self.lbl_action_status.configure(text="Выберите жест!", text_color="#ef4444")
            return
        
        success, msg = self.engine.clear_gesture_action(gesture_name)
        if success:
            self.action_type_var.set("")
            self.lbl_action_status.configure(text=msg, text_color="#10b981")
            self.after(2000, lambda: self.lbl_action_status.configure(text="", text_color="gray"))
        else:
            self.lbl_action_status.configure(text=msg, text_color="#ef4444")

    def _reset_model(self):
        """Сбрасывает модель и очищает датасет."""
        # Показываем диалог подтверждения
        confirm = ctk.CTkToplevel(self)
        confirm.title("Подтверждение")
        confirm.geometry("400x200")
        confirm.resizable(False, False)
        
        lbl = ctk.CTkLabel(
            confirm,
            text="Вы уверены?\nВсе сэмплы будут удалены!",
            font=ctk.CTkFont(size=14, weight="bold"),
            justify="center"
        )
        lbl.pack(pady=(20, 10))
        
        def confirm_reset():
            success, msg = self.engine.reset_model()
            if success:
                self._full_refresh_gestures_list()
                self._update_gesture_dropdown()
                self.lbl_train_status.configure(text=msg, text_color="#10b981")
                self.after(3000, lambda: self.lbl_train_status.configure(text="", text_color="gray"))
            else:
                self.lbl_train_status.configure(text=msg, text_color="#ef4444")
            confirm.destroy()
        
        btn_frame = ctk.CTkFrame(confirm, fg_color="transparent")
        btn_frame.pack(pady=(0, 20))
        
        ctk.CTkButton(
            btn_frame,
            text="Да, сбросить",
            width=140,
            height=36,
            fg_color="#ef4444",
            hover_color="#dc2626",
            command=confirm_reset
        ).pack(side="left", padx=10)
        
        ctk.CTkButton(
            btn_frame,
            text="Отмена",
            width=140,
            height=36,
            fg_color="#374151",
            hover_color="#4b5563",
            command=confirm_reset
        ).pack(side="left", padx=10)

    # ================= СЛОТЫ / ОБРАБОТЧИКИ СОБЫТИЙ =================
    def _toggle_mouse_control(self):
        self.mouse_enabled = self.switch_mouse.get() == 1
        if not self.mouse_enabled:
            # Сброс зажатых кнопок мыши при выключении
            if self.action_ctrl.is_left_pressed:
                self.action_ctrl.mouse.release(self.action_ctrl.mouse.Button.left)
                self.action_ctrl.is_left_pressed = False
            if self.action_ctrl.is_right_pressed:
                self.action_ctrl.mouse.release(self.action_ctrl.mouse.Button.right)
                self.action_ctrl.is_right_pressed = False

    def _toggle_left_mouse_control(self):
        self.commands_enabled = self.switch_left_mouse.get() == 1

    def _toggle_camera_pause(self):
        self.camera_paused = not self.camera_paused
        self.btn_pause.configure(text="▶ Возобновить" if self.camera_paused else "⏸ Пауза камеры")

    def _toggle_screen_box(self):
        self.show_screen_box = self.chk_box.get() == 1

    def _toggle_skeleton(self):
        self.show_skeleton = self.chk_skeleton.get() == 1

    def _on_margin_change(self, val):
        self.action_ctrl.margin_x = float(val)
        self.action_ctrl.margin_y = float(val)

    def _on_click_ratio_change(self, val):
        self.action_ctrl.click_press_ratio = float(val)
        self.action_ctrl.click_release_ratio = float(val) + 0.10

    def _on_deadzone_change(self, val):
        self.action_ctrl.deadzone = float(val)

    def _on_beta_change(self, val):
        self.action_ctrl.filter_x.beta = float(val)
        self.action_ctrl.filter_y.beta = float(val)

    # ================= ФОНОВЫЙ ПОТОК КАМЕРЫ =================
    def _video_loop(self):
        prev_time = time.time()

        while self.is_running:
            if self.camera_paused:
                time.sleep(0.04)
                continue

            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.02)
                continue

            frame = cv.flip(frame, 1)

            # Приведение к эталонному разрешению 1280x720
            if frame.shape[1] != 1280 or frame.shape[0] != 720:
                frame = cv.resize(frame, (1280, 720), interpolation=cv.INTER_LINEAR)

            h, w = frame.shape[:2]

            # 1. Прогон через GestureEngine
            result = self.engine.process(frame, draw_overlay=self.show_skeleton)
            annotated = result.annotated_image

            # 2. Отрисовка рабочей рамки
            if self.show_screen_box:
                bx1, by1, bx2, by2 = self.action_ctrl.get_interaction_box(w, h)
                box_color = (16, 185, 129) if self.mouse_enabled else (80, 80, 80)
                cv.rectangle(annotated, (bx1, by1), (bx2, by2), box_color, 2)

            # 3. Обновление контроллера мыши (правая рука)
            right_hand = None
            for hand in result.hands:
                if hand.handedness == "Right":
                    right_hand = hand
                    break

            if right_hand:
                if self.mouse_enabled:
                    self.action_ctrl.update(right_hand, w, h)

                # Телеметрия для UI
                self.detected_gesture = right_hand.keypoint_label
                self.confidence = right_hand.confidence
                self.is_lmb = self.action_ctrl.is_left_pressed
                self.is_rmb = self.action_ctrl.is_right_pressed

                # Отрисовка прицела указательного пальца
                idx_pt = right_hand.landmarks[8]
                cv.circle(annotated, idx_pt, 7, (255, 0, 255), -1)
                cv.circle(annotated, idx_pt, 12, (255, 255, 255), 2)
            else:
                self.detected_gesture = "Рука не найдена"
                self.confidence = 0.0
                self.is_lmb = False
                self.is_rmb = False

            # 4. Обновление контроллера мыши (левая рука)
            left_hand = None
            for hand in result.hands:
                if hand.handedness == "Left":
                    left_hand = hand
                    break

            if left_hand:
                # Отрисовка прицела указательного пальца левой руки
                idx_pt_left = left_hand.landmarks[8]
                cv.circle(annotated, idx_pt_left, 7, (139, 92, 246), -1)
                cv.circle(annotated, idx_pt_left, 12, (192, 132, 252), 2)

            # 5. Выполнение команд для левой руки
            if left_hand is None:
                if self.action_executor.is_drag_active():
                    self.action_executor.stop_drag()
                if self.action_executor.is_mouse_move_active():
                    self.action_executor.disable_mouse_move()
            
            if self.commands_enabled and left_hand and left_hand.keypoint_label in self.engine.get_active_actions():
                self.active_actions = self.engine.execute_gesture_actions(
                    left_hand.keypoint_label,
                    left_hand.confidence,
                    right_hand.keypoint_label if right_hand else "None",
                    right_hand.confidence if right_hand else 0.0,
                    self.action_executor
                )
            else:
                self.active_actions.clear()

            # Отрисовка активных действий на видео
            if self.active_actions:
                for gesture_name, executed in self.active_actions.items():
                    if executed:
                        cv.putText(
                            annotated,
                            f"⚡ {gesture_name}",
                            (20, 80),
                            cv.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2
                        )

            # Расчет FPS
            curr_time = time.time()
            self.fps = int(1 / (curr_time - prev_time)) if curr_time != prev_time else 0
            prev_time = curr_time

            # Потокобезопасное сохранение кадра для UI
            with self.frame_lock:
                self.latest_frame = annotated

            time.sleep(0.001)

    # ================= ОБНОВЛЕНИЕ UI =================
    def _update_gui(self):
        if not self.is_running:
            return

        # 1. Обновление видео-картинки
        frame_to_display = None
        with self.frame_lock:
            if self.latest_frame is not None:
                frame_to_display = self.latest_frame.copy()

        if frame_to_display is not None:
            # Получаем текущие размеры контейнера для адаптивного ресайза
            lbl_w = max(self.video_label.winfo_width(), 640)
            lbl_h = max(self.video_label.winfo_height(), 360)

            # Конвертируем BGR -> RGB
            rgb_img = cv.cvtColor(frame_to_display, cv.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_img)

            # Отрисовываем через CTkImage
            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(lbl_w, lbl_h))
            self.video_label.configure(image=ctk_img, text="")
            self.video_label.image = ctk_img

        # 2. Обновление текста телеметрии (только при изменении)
        new_fps_text = f"FPS: {self.fps}"
        if self.lbl_fps.cget("text") != new_fps_text:
            self.lbl_fps.configure(text=new_fps_text)

        if self.confidence > 0:
            pct = int(self.confidence * 100)
            new_gesture_text = f"Жест: {self.detected_gesture} ({pct}%)"
        else:
            new_gesture_text = f"Жест: {self.detected_gesture}"
        
        if self.lbl_gesture.cget("text") != new_gesture_text:
            self.lbl_gesture.configure(text=new_gesture_text)

        # 3. Индикаторы ЛКМ и ПКМ (только при изменении)
        if self.is_lmb:
            current_lmb = self.badge_lmb.cget("text")
            if current_lmb != "ЛКМ: АКТИВЕН":
                self.badge_lmb.configure(fg_color="#ef4444", text="ЛКМ: АКТИВЕН")
        else:
            current_lmb = self.badge_lmb.cget("text")
            if current_lmb != "ЛКМ: ВЫКЛ":
                self.badge_lmb.configure(fg_color="#374151", text="ЛКМ: ВЫКЛ")

        if self.is_rmb:
            current_rmb = self.badge_rmb.cget("text")
            if current_rmb != "ПКМ: АКТИВЕН":
                self.badge_rmb.configure(fg_color="#8b5cf6", text="ПКМ: АКТИВЕН")
        else:
            current_rmb = self.badge_rmb.cget("text")
            if current_rmb != "ПКМ: ВЫКЛ":
                self.badge_rmb.configure(fg_color="#374151", text="ПКМ: ВЫКЛ")

        # 4. Индикатор активных действий
        if self.active_actions:
            active_list = [f"⚡{g}" for g, executed in self.active_actions.items() if executed]
            if active_list:
                self.lbl_gesture.configure(text=f"🎯 {', '.join(active_list)}", text_color="#10b981")

        # Перезапуск таймера (~20 FPS для UI)
        self.after(50, self._update_gui)

    def _on_close(self):
        self.is_running = False
        if self.cap.isOpened():
            self.cap.release()
        self.destroy()


if __name__ == "__main__":
    app = HandReaderApp()
    app.mainloop()