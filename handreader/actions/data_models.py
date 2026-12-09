"""Data models для результатов детекции рук."""

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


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
