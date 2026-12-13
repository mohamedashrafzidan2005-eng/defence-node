"""Shared feature definitions and preprocessing logic for Python and ESP32 C++."""

from __future__ import annotations

import math
from typing import Dict

INVALID_DISTANCE_CM: float = -1.0
MIN_VALID_DISTANCE_CM: float = 2.0
MAX_VALID_DISTANCE_CM: float = 400.0
PROXIMITY_ENTER_CM: float = 20.0
PROXIMITY_EXIT_CM: float = 22.0
MOTION_DELTA_THRESHOLD_CM: float = 4.0
MOTION_MAX_RANGE_CM: float = 80.0

CLASS_NAMES: tuple[str, ...] = (
    "NORMAL",
    "MOTION_EVENT",
    "OBJECT_NEARBY",
    "MULTI_SENSOR_EVENT",
)

CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

FEATURE_NAMES: tuple[str, ...] = (
    "pir",
    "ir",
    "pir_ready",
    "distance_cm",
    "prev_distance_cm",
    "distance_change_cm",
    "ultrasonic_valid",
    "distance_detected",
    "motion_indicator",
)


def is_valid_distance(distance_cm: float) -> bool:
    """Return True if an ultrasonic measurement is within valid sensor bounds."""
    if distance_cm is None or math.isnan(distance_cm) or math.isinf(distance_cm):
        return False
    return MIN_VALID_DISTANCE_CM <= distance_cm <= MAX_VALID_DISTANCE_CM


def compute_features(
    pir: int,
    ir: int,
    pir_ready: int,
    distance_cm: float,
    prev_distance_cm: float,
    distance_detected: int,
) -> Dict[str, float]:
    """Compute the exact model feature dictionary matching ESP32 C++ preprocessing.

    Invalid ultrasonic measurements are normalized to -1.0 cm and ultrasonic_valid=0
    so they are never confused with 0.0 cm.
    """
    pir_ready_val = 1 if int(pir_ready) else 0
    pir_val = 1 if (pir_ready_val and int(pir)) else 0
    ir_val = 1 if int(ir) else 0

    cur_valid = is_valid_distance(distance_cm)
    prev_valid = is_valid_distance(prev_distance_cm)

    norm_dist = round(float(distance_cm), 3) if cur_valid else INVALID_DISTANCE_CM
    norm_prev = round(float(prev_distance_cm), 3) if prev_valid else INVALID_DISTANCE_CM
    dist_change = round(norm_dist - norm_prev, 3) if (cur_valid and prev_valid) else 0.0

    prox_val = 1 if (cur_valid and int(distance_detected)) else 0

    rapid_approach = (
        cur_valid
        and prev_valid
        and (abs(dist_change) >= MOTION_DELTA_THRESHOLD_CM)
        and (norm_dist <= MOTION_MAX_RANGE_CM)
    )
    motion_val = 1 if (pir_val == 1 or rapid_approach) else 0

    return {
        "pir": float(pir_val),
        "ir": float(ir_val),
        "pir_ready": float(pir_ready_val),
        "distance_cm": norm_dist,
        "prev_distance_cm": norm_prev,
        "distance_change_cm": dist_change,
        "ultrasonic_valid": 1.0 if cur_valid else 0.0,
        "distance_detected": float(prox_val),
        "motion_indicator": float(motion_val),
    }


def feature_dict_to_vector(features: Dict[str, float]) -> list[float]:
    """Order a feature dictionary into the model input vector."""
    return [float(features[name]) for name in FEATURE_NAMES]
