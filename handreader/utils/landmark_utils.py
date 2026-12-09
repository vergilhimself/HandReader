"""Утилиты для работы с landmark-координатами рук."""

import copy
import itertools
from typing import List, Tuple

import numpy as np


def calc_landmarks(w: int, h: int, landmarks_list) -> List[Tuple[int, int]]:
    """Нормализует landmark-координаты в пиксельные координаты кадра."""
    return [
        (min(int(landmark.x * w), w - 1), min(int(landmark.y * h), h - 1))
        for landmark in landmarks_list
    ]


def calc_bounding_box(landmarks: List[Tuple[int, int]]) -> Tuple[int, int, int, int]:
    """Вычисляет bounding box по набору landmark-точек."""
    xs = [pt[0] for pt in landmarks]
    ys = [pt[1] for pt in landmarks]
    return min(xs), min(ys), max(xs), max(ys)


def pre_process_landmarks(landmarks: List[Tuple[int, int]]) -> List[float]:
    """
    Нормализует landmark-координаты:
    1. Сдвигает начало координат к запястью (landmark 0).
    2. Нормализует по максимальной абсолютной координате.
    """
    temp = copy.deepcopy(landmarks)
    base_x, base_y = temp[0]

    for i in range(len(temp)):
        temp[i] = (temp[i][0] - base_x, temp[i][1] - base_y)

    flat = list(itertools.chain.from_iterable(temp))
    max_val = max(map(abs, flat)) or 1.0
    return [v / max_val for v in flat]
