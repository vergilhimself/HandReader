"""Утилиты для загрузки моделей и работы с лейблами."""

import csv
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    try:
        from tensorflow import lite as tflite
    except ImportError:
        tflite = None


def load_tflite_model(model_path: str):
    """Загружает TFLite модель по пути. Возвращает Interpreter или None."""
    if not tflite or not Path(model_path).exists():
        return None
    interpreter = tflite.Interpreter(model_path=model_path, num_threads=2)
    interpreter.allocate_tensors()
    return interpreter


def load_labels(labels_path: str) -> List[str]:
    """Загружает список меток из CSV файла."""
    if not Path(labels_path).exists():
        return []
    with open(labels_path, encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        return [row[0] for row in reader if row]


def predict_tflite(interpreter, input_vector: list) -> Tuple[int, float, List[float]]:
    """
    Выполняет инференс TFLite модели.
    Возвращает: (ID лучшего класса, максимальная вероятность, список вероятностей всех классов).
    """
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
