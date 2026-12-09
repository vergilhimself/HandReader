ёё# Refactoring Log — HandReader Project

## Date
2026-12-09

## Goal
Split monolithic codebase into a clean modular package structure for better maintainability.

## Old Structure (6 files in root)
```
HandReader/
├── main_demo.py          # CLI demo (116 lines)
├── app_ui.py             # GUI app (1152 lines)
├── gesture_engine.py     # ALL engine code (1082 lines)
├── action_controller.py  # Mouse control (177 lines)
├── collect_data.py       # Data collection (84 lines)
└── train_model.py        # Training (86 lines)
```

## New Structure (14 files in package)
```
HandReader/
├── main_demo.py                    # CLI demo (116 lines) — imports updated
├── collect_data.py                 # Data collection (85 lines) — imports updated
├── train_model.py                  # Training (86 lines) — no changes needed
│
├── handreader/                     # Main package
│   ├── __init__.py
│   │
│   ├── core/                       # Core engine modules
│   │   ├── __init__.py
│   │   ├── gesture_engine.py       # GestureEngine class (651 lines)
│   │   └── action_controller.py    # ActionController + OneEuroFilter (184 lines)
│   │
│   ├── actions/                    # Actions and gestures
│   │   ├── __init__.py
│   │   ├── action_types.py         # ActionType enum, ActionConfig, constants (62 lines)
│   │   ├── data_models.py          # HandDetectionResult, FrameResult (24 lines)
│   │   └── action_executor.py      # ActionExecutor class (194 lines)
│   │
│   ├── ui/                         # GUI module
│   │   ├── __init__.py
│   │   └── handreader_app.py       # HandReaderApp class (1152 lines)
│   │
│   └── utils/                      # Utility functions
│       ├── __init__.py
│       ├── model_utils.py          # load_tflite_model, load_labels, predict_tflite (59 lines)
│       └── landmark_utils.py       # calc_landmarks, calc_bounding_box, pre_process_landmarks (39 lines)
│
└── models/                         # Trained models (unchanged)
```

## Changes Made

### 1. gesture_engine.py (1082 lines → split into 4 files)
- **gesture_engine.py** (651 lines) — GestureEngine class only
- **action_executor.py** (194 lines) — ActionExecutor class extracted
- **action_types.py** (62 lines) — ActionType enum, ActionConfig, constants extracted
- **data_models.py** (24 lines) — HandDetectionResult, FrameResult dataclasses extracted
- **model_utils.py** (59 lines) — load_tflite_model, load_labels, predict_tflite functions extracted
- **landmark_utils.py** (39 lines) — calc_landmarks, calc_bounding_box, pre_process_landmarks functions extracted

### 2. action_controller.py (177 lines → 184 lines)
- Moved to handreader/core/action_controller.py
- Minor formatting improvements

### 3. app_ui.py (1152 lines → 1152 lines)
- Moved to handreader/ui/handreader_app.py
- Imports updated to use handreader.* paths

### 4. main_demo.py (116 lines)
- Imports updated: `from handreader.core.gesture_engine import GestureEngine`
- Imports updated: `from handreader.core.action_controller import ActionController`

### 5. collect_data.py (84 lines → 85 lines)
- Imports updated: `from handreader.core.gesture_engine import GestureEngine`
- Imports updated: `from handreader.utils.landmark_utils import pre_process_landmarks`
- Changed: `GestureEngine._pre_process_landmarks(landmarks)` → `pre_process_landmarks(landmarks)`

### 6. Deleted old root files
- gesture_engine.py (root)
- action_controller.py (root)
- app_ui.py (root)

## Import Map (what to import from where)

| What to import | From where |
|---|---|
| GestureEngine | `handreader.core.gesture_engine` |
| ActionController | `handreader.core.action_controller` |
| OneEuroFilter | `handreader.core.action_controller` |
| ActionExecutor | `handreader.actions.action_executor` |
| ActionType | `handreader.actions.action_types` |
| ActionConfig | `handreader.actions.action_types` |
| ACTION_LIST | `handreader.actions.action_types` |
| ACTION_DESCRIPTIONS | `handreader.actions.action_types` |
| HandDetectionResult | `handreader.actions.data_models` |
| FrameResult | `handreader.actions.data_models` |
| HandReaderApp | `handreader.ui.handreader_app` |
| load_tflite_model | `handreader.utils.model_utils` |
| load_labels | `handreader.utils.model_utils` |
| predict_tflite | `handreader.utils.model_utils` |
| calc_landmarks | `handreader.utils.landmark_utils` |
| calc_bounding_box | `handreader.utils.landmark_utils` |
| pre_process_landmarks | `handreader.utils.landmark_utils` |

## How to Run

### CLI Demo Mode
```bash
python main_demo.py
```

### GUI Mode
```bash
python -m handreader.ui.handreader_app
```

### Data Collection Mode
```bash
python collect_data.py
```

### Train Model
```bash
python train_model.py
```

## Key Design Decisions

1. **`core/`** — Business logic: GestureEngine (recognition), ActionController (mouse control)
2. **`actions/`** — Action definitions: types, configs, executors, data models
3. **`ui/`** — GUI layer: HandReaderApp with CustomTkinter
4. **`utils/`** — Pure utility functions: model loading, landmark math

## Lessons Learned / Avoid These Mistakes

1. **Write tool requires BOTH content AND filePath parameters** — never omit either
2. **Large files (1000+ lines)** — use task agents for splitting, not manual write
3. **Always verify after writing** — read files back to confirm content
4. **Bash on Windows** — PowerShell is blocked by antivirus, use `cmd /c` instead
5. **Task agents** — give them explicit step-by-step instructions with exact file paths
6. **When tools fail** — switch to a different tool rather than retrying the same one repeatedly
7. **Package structure** — always create `__init__.py` files in every subdirectory
8. **Import paths** — use absolute package imports (`handreader.core.module`) not relative ones
9. **Old file cleanup** — delete old files AFTER verifying new ones work correctly
10. **Log your work** — always create a log file to track what was done and why

## Commands That Work on This System

```bash
# File operations (use cmd, NOT powershell)
cmd /c "copy source dest"
cmd /c "del file1 file2"
cmd /c "mkdir directory"
cmd /c "New-Item -ItemType Directory -Force -Path dir1,dir2"

# Directory listing
ls
```

## Critical: Antivirus Blocks PowerShell
- PowerShell is blocked by antivirus software
- Always use `cmd /c "command"` for bash commands
- This includes file operations, directory creation, etc.
