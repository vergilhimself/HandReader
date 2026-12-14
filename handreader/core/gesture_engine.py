import csv
import copy
import time
import itertools
import threading
import json
from collections import deque, defaultdict
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

from handreader.actions.data_models import HandDetectionResult, FrameResult
from handreader.actions.action_executor import ActionExecutor
from handreader.actions.action_types import ActionType, ACTION_LIST, ACTION_DESCRIPTIONS, ActionConfig
from handreader.utils.model_utils import load_tflite_model, load_labels, predict_tflite
from handreader.utils.landmark_utils import calc_landmarks, calc_bounding_box, pre_process_landmarks
from handreader.utils.paths import get_data_path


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
        # Resolve paths for both frozen exe and regular Python
        landmarker_model_path = get_data_path(landmarker_model_path)
        keypoint_model_path = get_data_path(keypoint_model_path)
        keypoint_labels_path = get_data_path(keypoint_labels_path)
        history_model_path = get_data_path(history_model_path) if history_model_path else None
        history_labels_path = get_data_path(history_labels_path) if history_labels_path else None

        if not Path(landmarker_model_path).exists():
            raise FileNotFoundError(f"File {landmarker_model_path} not found!")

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

        self.keypoint_interpreter = load_tflite_model(keypoint_model_path)
        self.keypoint_labels = load_labels(keypoint_labels_path)

        self.history_interpreter = load_tflite_model(history_model_path) if history_model_path else None
        self.history_labels = load_labels(history_labels_path) if history_labels_path else []

        self.dataset_path = get_data_path("models/keypoint_dataset.csv")
        self.sample_buffer: List[Tuple[int, List[float]]] = []
        self.dataset_samples: Dict[str, int] = defaultdict(int)
        self._load_dataset_stats()

        self.action_config_path = get_data_path("models/gesture_actions.json")
        self.gesture_actions: Dict[str, ActionConfig] = {}
        self._load_actions()
        self._last_action_time: Dict[str, float] = {}

        self._landmarks_lock = threading.Lock()
        self.last_left_hand_landmarks: Optional[List[Tuple[int, int]]] = None
        self._is_left_hand_visible = False
        self._current_gesture_id = -1
        self._current_gesture_confidence = 0.0

        self.last_right_hand_landmarks: Optional[List[Tuple[int, int]]] = None
        self._is_right_hand_visible = False

    def _load_dataset_stats(self):
        if not Path(self.dataset_path).exists():
            return
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if row and row[0].isdigit():
                    self.dataset_samples["total"] += 1

    def save_gesture_sample(self, gesture_name: str, min_confidence: float = 0.0) -> Tuple[bool, str]:
        with self._landmarks_lock:
            landmarks = self.last_left_hand_landmarks
            is_visible = self._is_left_hand_visible
            current_confidence = self._current_gesture_confidence

        if not is_visible or landmarks is None:
            return False, "Left hand not detected!"

        if min_confidence > 0 and current_confidence < min_confidence:
            return False, f"Confidence too low: {current_confidence:.2f}"

        labels = self.keypoint_labels if self.keypoint_labels else []
        gesture_idx = -1
        for idx, label in enumerate(labels):
            if label == gesture_name:
                gesture_idx = idx
                break

        if gesture_idx < 0:
            return False, f"Gesture '{gesture_name}' not found!"

        pre_processed = pre_process_landmarks(landmarks)

        with open(self.dataset_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([gesture_idx, *pre_processed])

        return True, f"Saved: {gesture_name}"

    def get_dataset_stats(self) -> Dict[str, int]:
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
        if not self.keypoint_labels:
            return False, "Gesture list is empty!"

        if gesture_name in self.keypoint_labels:
            return False, f"Gesture '{gesture_name}' already exists!"

        self.keypoint_labels.append(gesture_name)

        with open(get_data_path("models/keypoint_classifier_label.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for label in self.keypoint_labels:
                writer.writerow([label])

        return True, f"Gesture '{gesture_name}' added!"

    def reset_model(self) -> Tuple[bool, str]:
        if Path(self.dataset_path).exists():
            Path(self.dataset_path).unlink()

        model_path = get_data_path("models/keypoint_classifier.tflite")
        if Path(model_path).exists():
            Path(model_path).unlink()

        default_labels = ["Open Palm", "Fist", "Peace", "Thumbs Up", "Pointing"]
        self.keypoint_labels = default_labels.copy()

        with open(get_data_path("models/keypoint_classifier_label.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for label in default_labels:
                writer.writerow([label])

        self.dataset_samples.clear()
        self._load_dataset_stats()

        self.keypoint_interpreter = load_tflite_model(model_path)

        return True, "Model and dataset reset! Need to train new model"

    def delete_sample(self, gesture_name: str) -> Tuple[bool, str]:
        if not Path(self.dataset_path).exists():
            return False, "Dataset is empty!"

        labels = self.keypoint_labels if self.keypoint_labels else []
        gesture_idx = -1
        for idx, label in enumerate(labels):
            if label == gesture_name:
                gesture_idx = idx
                break

        if gesture_idx < 0:
            return False, f"Gesture '{gesture_name}' not found!"

        raw_data = np.loadtxt(self.dataset_path, delimiter=",", dtype=np.float32)
        if raw_data.ndim == 1:
            raw_data = np.expand_dims(raw_data, axis=0)

        mask = raw_data[:, 0] != gesture_idx
        if not np.any(mask):
            return False, f"No samples to delete: {gesture_name}"

        kept_indices = np.where(mask)[0]
        to_remove = np.random.choice(kept_indices)
        mask[to_remove] = True

        new_data = raw_data[mask]
        with open(self.dataset_path, "w", newline="", encoding="utf-8") as f:
            for row in new_data:
                writer = csv.writer(f)
                writer.writerow(row)

        return True, f"Deleted 1 sample: {gesture_name}"

    def delete_all_samples(self, gesture_name: str) -> Tuple[bool, str]:
        if not Path(self.dataset_path).exists():
            return False, "Dataset is empty!"

        labels = self.keypoint_labels if self.keypoint_labels else []
        gesture_idx = -1
        for idx, label in enumerate(labels):
            if label == gesture_name:
                gesture_idx = idx
                break

        if gesture_idx < 0:
            return False, f"Gesture '{gesture_name}' not found!"

        raw_data = np.loadtxt(self.dataset_path, delimiter=",", dtype=np.float32)
        if raw_data.ndim == 1:
            raw_data = np.expand_dims(raw_data, axis=0)

        mask = raw_data[:, 0] != gesture_idx
        if not np.any(mask):
            Path(self.dataset_path).unlink()
            return True, f"All samples deleted: {gesture_name}"

        new_data = raw_data[mask]
        with open(self.dataset_path, "w", newline="", encoding="utf-8") as f:
            for row in new_data:
                writer = csv.writer(f)
                writer.writerow(row)

        return True, f"All samples deleted: {gesture_name}"

    def delete_gesture(self, gesture_name: str) -> Tuple[bool, str]:
        if not self.keypoint_labels:
            return False, "Gesture list is empty!"

        if gesture_name not in self.keypoint_labels:
            return False, f"Gesture '{gesture_name}' not found!"

        if len(self.keypoint_labels) <= 1:
            return False, "Cannot delete the last gesture!"

        self.delete_all_samples(gesture_name)

        idx = self.keypoint_labels.index(gesture_name)
        self.keypoint_labels.remove(gesture_name)

        if Path(self.dataset_path).exists():
            raw_data = np.loadtxt(self.dataset_path, delimiter=",", dtype=np.float32)
            if raw_data.ndim == 1:
                raw_data = np.expand_dims(raw_data, axis=0)
            mask = raw_data[:, 0] > idx
            raw_data[mask, 0] -= 1
            with open(self.dataset_path, "w", newline="", encoding="utf-8") as f:
                for row in raw_data:
                    writer = csv.writer(f)
                    writer.writerow(row)

        with open(get_data_path("models/keypoint_classifier_label.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for label in self.keypoint_labels:
                writer.writerow([label])

        return True, f"Gesture '{gesture_name}' deleted!"

    def _load_actions(self):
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
        if gesture_name not in self.keypoint_labels:
            return False, f"Gesture '{gesture_name}' not found!"

        self.gesture_actions[gesture_name] = ActionConfig(
            action_type=action_type,
            scroll_amount=scroll_amount
        )

        self._save_actions()
        return True, f"Action '{action_type.value}' assigned to '{gesture_name}'"

    def get_gesture_action(self, gesture_name: str) -> Optional[ActionConfig]:
        return self.gesture_actions.get(gesture_name)

    def clear_gesture_action(self, gesture_name: str) -> Tuple[bool, str]:
        if gesture_name not in self.gesture_actions:
            return False, f"Gesture '{gesture_name}' has no action"

        del self.gesture_actions[gesture_name]
        self._save_actions()
        return True, f"Action removed from '{gesture_name}'"

    def get_active_actions(self) -> Dict[str, ActionConfig]:
        return self.gesture_actions.copy()

    def load_dataset(self) -> Optional[np.ndarray]:
        if not Path(self.dataset_path).exists():
            return None

        raw_data = np.loadtxt(self.dataset_path, delimiter=",", dtype=np.float32)
        if raw_data.ndim == 1:
            raw_data = np.expand_dims(raw_data, axis=0)
        return raw_data

    def train_model(self, labels: List[str], epochs: int = 40, verbose: bool = True) -> Dict:
        try:
            import tensorflow as tf
        except ImportError:
            return {"error": "TensorFlow не установлен. Установите: pip install tensorflow"}

        # В EXE без консоли stdout=None, но TensorFlow пытается писать в него
        import sys
        if getattr(sys, 'frozen', False) and sys.stdout is None:
            import io
            sys.stdout = io.StringIO()

        try:
            raw_data = self.load_dataset()
        except Exception as e:
            return {"error": f"Ошибка загрузки датасета: {str(e)}"}

        if raw_data is None or len(raw_data) == 0:
            return {"error": "Датасет пуст. Собери примеры жестов (минимум 50)."}

        try:
            y = raw_data[:, 0].astype(int)
            X = raw_data[:, 1:]

            num_classes = len(labels)

            if len(np.unique(y)) != num_classes:
                return {"error": f"В датасете {len(np.unique(y))} классов, а в списке жестов {num_classes}. Совпади списки!"}

            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, shuffle=True
            )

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

            # В EXE без консоли verbose=0, иначе TensorFlow падает
            actual_verbose = 0 if getattr(sys, 'frozen', False) else (1 if verbose else 0)

            history = model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=32,
                validation_data=(X_test, y_test),
                verbose=actual_verbose
            )

            test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

            model_save_path = get_data_path("models/keypoint_classifier.tflite")
            labels_save_path = get_data_path("models/keypoint_classifier_label.csv")

            with open(labels_save_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                for label in labels:
                    writer.writerow([label])

            try:
                converter = tf.lite.TFLiteConverter.from_keras_model(model)
                tflite_model = converter.convert()

                with open(model_save_path, "wb") as f:
                    f.write(tflite_model)

                self.keypoint_interpreter = load_tflite_model(model_save_path)
                self.keypoint_labels = load_labels(labels_save_path)
            except Exception as conv_error:
                return {"error": f"Ошибка конвертации модели: {str(conv_error)}"}

            return {
                "accuracy": float(test_acc),
                "loss": float(test_loss),
                "samples": len(X),
                "model_path": model_save_path
            }
        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            return {"error": f"Ошибка обучения: {str(e)}\n{error_details}"}

    def execute_gesture_actions(
        self,
        left_hand_label: str,
        left_hand_confidence: float,
        right_hand_label: str,
        right_hand_confidence: float,
        action_executor: ActionExecutor
    ) -> Dict[str, bool]:
        results = {}
        min_confidence = 0.5

        if left_hand_label in self.gesture_actions and left_hand_confidence >= min_confidence:
            gesture = left_hand_label
            config = self.gesture_actions[gesture]

            now = time.time()
            if config.action_type not in (ActionType.DRAG, ActionType.MOUSE_MOVE):
                last_time = self._last_action_time.get(gesture, 0)
                if now - last_time < 0.5:
                    results[gesture] = False
                    return results
                self._last_action_time[gesture] = now

            executed = self._execute_action(config, gesture, action_executor)
            results[gesture] = executed
        else:
            if left_hand_label in self._last_action_time:
                del self._last_action_time[left_hand_label]
            results[left_hand_label] = False

        return results

    def _execute_action(
        self,
        config: ActionConfig,
        gesture_name: str,
        executor: ActionExecutor
    ) -> bool:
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
        if not self.keypoint_labels or not hand.probabilities:
            return

        h, w = image.shape[:2]
        panel_w = 260
        bar_h = 16
        spacing = 38
        panel_h = len(self.keypoint_labels) * spacing + 40
        start_x = w - panel_w - 20
        start_y = 20

        overlay = image.copy()
        cv.rectangle(overlay, (start_x - 10, start_y - 10), (w - 10, start_y + panel_h), (25, 25, 25), -1)
        cv.addWeighted(overlay, 0.7, image, 0.3, 0, image)

        cv.putText(image, "Gesture Probabilities:", (start_x, start_y + 15),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        for idx, (label, prob) in enumerate(zip(self.keypoint_labels, hand.probabilities)):
            y = start_y + 35 + idx * spacing
            percent = int(prob * 100)

            cv.putText(image, f"{label}: {percent}%", (start_x, y),
                       cv.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)

            bar_y = y + 5
            bar_max_w = panel_w - 20
            cv.rectangle(image, (start_x, bar_y), (start_x + bar_max_w, bar_y + bar_h), (60, 60, 60), -1)

            fill_w = int(bar_max_w * prob)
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

        percent = int(hand.confidence * 100)
        text = f"{hand.handedness}: {hand.keypoint_label} ({percent}%)"
        cv.putText(image, text, (x1, max(y1 - 10, 20)), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    def process(self, frame: np.ndarray, draw_overlay: bool = True) -> FrameResult:
        debug_image = copy.deepcopy(frame)
        h, w = frame.shape[:2]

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
                landmarks = calc_landmarks(w, h, hand_landmarks)
                bbox = calc_bounding_box(landmarks)

                raw_handedness = handedness_info[0].category_name
                handedness = "Right" if raw_handedness == "Left" else "Left"

                pre_processed_landmarks = pre_process_landmarks(landmarks)
                keypoint_id, confidence, probabilities = predict_tflite(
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

                if handedness == "Left":
                    with self._landmarks_lock:
                        self.last_left_hand_landmarks = landmarks
                        self._is_left_hand_visible = True
                        self._current_gesture_id = keypoint_id
                        self._current_gesture_confidence = confidence

                if handedness == "Right":
                    with self._landmarks_lock:
                        self.last_right_hand_landmarks = landmarks
                        self._is_right_hand_visible = True

                if draw_overlay:
                    self._draw_overlay(debug_image, hand_result)
                    self._draw_probability_bars(debug_image, hand_result)

        return FrameResult(annotated_image=debug_image, hands=detected_hands)