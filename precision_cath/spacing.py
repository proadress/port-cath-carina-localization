"""Validation for physical pixel spacing used in clinical-distance metrics."""
import math
from typing import Any


def require_pixel_spacing(value: Any, image_id: Any) -> dict:
    """Require positive finite row and column spacing, in millimeters per pixel."""
    if not isinstance(value, dict):
        raise ValueError(f"Image {image_id} has missing pixel spacing")
    try:
        row, col = float(value["row"]), float(value["col"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Image {image_id} has invalid pixel spacing") from exc
    if not all(math.isfinite(v) and v > 0 for v in (row, col)):
        raise ValueError(f"Image {image_id} has invalid pixel spacing")
    return {**value, "row": row, "col": col}
