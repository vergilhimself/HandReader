# HandReader — Управление компьютером жестами рук

Распознавание жестов в реальном времени с использованием компьютерного зрения и нейросетей. Управление курсором мыши и клавиатурой через жесты обеих рук.

## Возможности

- **Правая рука** — распознавание жестов (5+ классов)
- **Левая рука** — управление мышью (наведение, ЛКМ, ПКМ)
- **Двойное управление** — обе руки одновременно
- **GUI интерфейс** на CustomTkinter
- **Обучение собственных жестов** — собирай датасет прямо в приложении

---

## 🖥 Требования к окружению

| Компонент | Минимальная версия | Примечание |
|-----------|-------------------|------------|
| Python | 3.10+ | 3.12 рекомендуется |
| ОС | Windows 10/11 | Linux/macOS — для разработки |
| Webcam | 1280×720@30fps | Любая USB-веб-камера |
| CPU | Intel i5 / AMD Ryzen 5 | TensorFlow работает на CPU |
| RAM | 4 ГБ+ | 8 ГБ рекомендуется |
| GPU | Не требуется | Опционально: CUDA для ускорения |

### Совместимость

- ✅ Windows 10/11 (полная поддержка)
- ⚠️ Linux — работает, но сборка EXE не поддерживается
- ❌ macOS — не тестировалось

---

## 📦 Установка и настройка

### Шаг 1: Клонирование

```bash
git clone <repository-url>
cd HandReader
```

### Шаг 2: Виртуальное окружение (рекомендуется)

```bash
# Создание окружения
python -m venv venv

# Активация (Windows)
venv\Scripts\activate

# Активация (Linux/macOS)
source venv/bin/activate
```

### Шаг 3: Установка зависимостей

```bash
pip install -r requirements.txt
```

### Шаг 4: Проверка установки

```bash
# Проверка OpenCV
python -c "import cv2; print(cv2.__version__)"

# Проверка Mediapipe
python -c "import mediapipe; print(mediapipe.__version__)"

# Проверка CustomTkinter
python -c "import customtkinter; print('OK')"
```

### Шаг 5: Проверка камеры

При первом запуске убедись, что камера доступна и не заблокирована другим приложением.

---

## 🚀 Запуск

### GUI приложение

```bash
python handreader/ui/handreader_app.py
```

### CLI демо-режим (без интерфейса)

```bash
python main_demo.py
```

### Сбор датасета

```bash
python collect_data.py
```

### Обучение модели

```bash
python train_model.py
```

### Сборка EXE

```bash
pip install pyinstaller
pyinstaller --clean --noconfirm HandReader.spec
```

Готовый файл: `dist/HandReader.exe`

---

## 📖 Использование

### Интерфейс приложения

Приложение разделено на две панели:

**Левая панель — видеопоток**
- Отображение камеры в реальном времени
- Скелет рук (landmarks)
- Прицел указательного пальца (розовый — правая, фиолетовый — левая)
- FPS и статус распознавания

**Правая панель — управление**
- Переключатель «Управление мышью (ПК)» — правая рука управляет курсором
- Переключатель «Команды (ЛК)» — левая рука выполняет жесты-команды
- Список жестов с кнопками управления сэмплами
- Настройка привязки жестов к действиям
- Кнопка обучения модели

### Управление мышью (правая рука)

| Комбинация пальцев | Действие |
|-------------------|----------|
| Указательный палец | Наведение курсора |
| Большой + Средний | Левый клик (ЛКМ) |
| Большой + Безымянный | Правый клик (ПКМ) |

### Жесты-команды (левая рука)

Каждому жесту можно привязать действие:

| Действие | Описание |
|----------|----------|
| Left Click | Левый клик мыши |
| Right Click | Правый клик мыши |
| Double Click | Двойной клик |
| Drag | Перетаскивание (удерживать жест) |
| Scroll Up/Down | Прокрутка вверх/вниз |
| Key Up/Down/Left/Right | Стрелки |
| Home/End | В начало/конец строки |
| Ctrl+Z/C/V | Отменить/Копировать/Вставить |
| Alt+Tab | Переключение окон |
| Win+D | Показать рабочий стол |
| Print Screen | Скриншот |

### Сбор собственных жестов

1. Открой приложение
2. В разделе «Жесты» добавь новый жест кнопкой `+`
3. Включи режим записи (ПРОБЕЛ в GUI или `collect_data.py`)
4. Покажи жест камере, удерживая цифру клавиатуры (0-9)
5. Собери минимум 50 сэмплов на каждый жест
6. Нажми «🧠 Обучить модель»

---

## 🏗 Архитектура проекта

```
HandReader/
├── main_demo.py                    # CLI демо-режим
├── collect_data.py                 # Сбор датасета
├── train_model.py                  # Обучение модели (CLI)
├── HandReader.spec                 # Конфиг PyInstaller
├── requirements.txt                # Зависимости
├── README.md                       # Документация
│
├── handreader/                     # Основной пакет
│   ├── __init__.py
│   │
│   ├── core/                       # Ядро системы
│   │   ├── __init__.py
│   │   ├── gesture_engine.py       # GestureEngine — распознавание жестов
│   │   └── action_controller.py    # ActionController + OneEuroFilter — мышь
│   │
│   ├── actions/                    # Действия и жесты
│   │   ├── __init__.py
│   │   ├── action_types.py         # ActionType, ActionConfig, константы
│   │   ├── data_models.py          # HandDetectionResult, FrameResult
│   │   └── action_executor.py      # ActionExecutor — выполнение команд
│   │
│   ├── ui/                         # Графический интерфейс
│   │   ├── __init__.py
│   │   └── handreader_app.py       # HandReaderApp — CustomTkinter GUI
│   │
│   └── utils/                      # Утилиты
│       ├── __init__.py
│       ├── paths.py                # Определение путей (exe vs Python)
│       ├── model_utils.py          # Загрузка tflite, CSV, лейблов
│       └── landmark_utils.py       # Преобразование landmark-координат
│
└── models/                         # Модели и данные
    ├── hand_landmarker.task        # Mediapipe детектор рук
    ├── keypoint_classifier.tflite  # Классификатор жестов
    ├── keypoint_classifier_label.csv
    ├── keypoint_dataset.csv        # Датасет сэмплов
    ├── gesture_actions.json        # Привязки жестов к действиям
    └── point_history_classifier.*  # (опционально) история позиций
```

### Потоки обработки

```
Камера → Mediapipe HandLandmarker → landmarks
                                      ├── GestureEngine → распознавание жестов (правая рука)
                                      └── ActionController → управление мышью (левая рука)
                                               ├── OneEuroFilter (сглаживание)
                                               └── ActionExecutor (клики, клавиши)
```

### Ключевые компоненты

**GestureEngine** — главный модуль распознавания:
- Mediapipe HandLandmarker для детекции 21 точки руки
- TFLite классификатор для определения жеста
- CLAHE для улучшения контраста кадра
- Buffer для сбора сэмплов обучения

**ActionController** — контроллер мыши:
- OneEuroFilter для фильтрации координат (мгновенная реакция без инерции)
- Mapping координат кадра → экран
- Детекция кликов по смыканию пальцев
- Deadzone для предотвращения дрожания

**ActionExecutor** — исполнитель команд:
- pyautogui для кликов и скролла
- keyboard для нажатий клавиш и комбо
- Поддержка drag, scroll, hotkeys

---

## 🛠 Разработка

### Добавление нового жеста

1. Собери сэмплы в `models/keypoint_dataset.csv`
2. Добавь лейбл в `models/keypoint_classifier_label.csv`
3. Переобучи модель: `python train_model.py`

### Добавление нового действия

1. Добавь `ActionType` в `handreader/actions/action_types.py`
2. Реализуй метод в `handreader/actions/action_executor.py`
3. Добавь описание в `ACTION_DESCRIPTIONS`

### Тестирование

```bash
# Проверка импортов
python -c "from handreader.core.gesture_engine import GestureEngine; print('OK')"

# Проверка GUI
python handreader/ui/handreader_app.py

# Проверка сбора данных
python collect_data.py
```

---

## 📄 Лицензия

MIT
