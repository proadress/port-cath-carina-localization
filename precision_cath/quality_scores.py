from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

PATCH_SIZE = 160
BLACK_THRESHOLD = 5
WHITE_THRESHOLD = 250
BORDER_WIDTH = 32


@dataclass(frozen=True)
class ScoreSet:
    entropy: float
    edge_strength: float
    sharpness: float
    near_black_ratio: float
    near_white_ratio: float
    contrast_std: float | None = None


def _entropy(image: np.ndarray) -> float:
    hist, _ = np.histogram(image.ravel(), bins=256, range=(0, 256), density=True)
    hist = hist[hist > 0]
    return float(-(hist * np.log2(hist)).sum())


def _edge_strength(image: np.ndarray) -> float:
    sobel_x = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobel_x, sobel_y)
    return float(magnitude.mean())


def _sharpness(image: np.ndarray) -> float:
    return float(cv2.Laplacian(image, cv2.CV_32F).var())


def _near_black_ratio(image: np.ndarray) -> float:
    return float((image <= BLACK_THRESHOLD).mean())


def _near_white_ratio(image: np.ndarray) -> float:
    return float((image >= WHITE_THRESHOLD).mean())


def _contrast_std(image: np.ndarray) -> float:
    return float(image.astype(np.float32).std())


def _extract_patch(image: np.ndarray, x: float, y: float, size: int) -> np.ndarray:
    half = size // 2
    x = int(round(x))
    y = int(round(y))
    x0 = max(0, x - half)
    y0 = max(0, y - half)
    x1 = min(image.shape[1], x + half)
    y1 = min(image.shape[0], y + half)
    return image[y0:y1, x0:x1]


def _background_noise(image: np.ndarray, border_width: int = BORDER_WIDTH) -> float:
    bw = min(border_width, image.shape[0] // 4, image.shape[1] // 4)
    if bw <= 0:
        return 0.0

    top = image[:bw, :]
    bottom = image[-bw:, :]
    left = image[bw:-bw, :bw]
    right = image[bw:-bw, -bw:]
    border_pixels = np.concatenate(
        [top.ravel(), bottom.ravel(), left.ravel(), right.ravel()]
    ).astype(np.float32)
    return float(border_pixels.std())


def _score_global(image: np.ndarray) -> dict[str, float]:
    return {
        "entropy": _entropy(image),
        "edge_strength": _edge_strength(image),
        "sharpness": _sharpness(image),
        "near_black_ratio": _near_black_ratio(image),
        "near_white_ratio": _near_white_ratio(image),
        "background_noise_std": _background_noise(image),
    }


def _score_patch(image: np.ndarray) -> ScoreSet:
    return ScoreSet(
        entropy=_entropy(image),
        edge_strength=_edge_strength(image),
        sharpness=_sharpness(image),
        near_black_ratio=_near_black_ratio(image),
        near_white_ratio=_near_white_ratio(image),
        contrast_std=_contrast_std(image),
    )


def _mean_patch_scores(porta: ScoreSet, carina: ScoreSet) -> dict[str, float]:
    return {
        "entropy": float((porta.entropy + carina.entropy) / 2),
        "edge_strength": float((porta.edge_strength + carina.edge_strength) / 2),
        "sharpness": float((porta.sharpness + carina.sharpness) / 2),
        "near_black_ratio": float((porta.near_black_ratio + carina.near_black_ratio) / 2),
        "near_white_ratio": float((porta.near_white_ratio + carina.near_white_ratio) / 2),
        "contrast_std": float(((porta.contrast_std or 0) + (carina.contrast_std or 0)) / 2),
    }


def score_rendered_dicom(
    image: np.ndarray,
    porta_x: float,
    porta_y: float,
    carina_x: float,
    carina_y: float,
    patch_size: int = PATCH_SIZE,
) -> dict[str, Any]:
    porta_patch = _extract_patch(image, porta_x, porta_y, patch_size)
    carina_patch = _extract_patch(image, carina_x, carina_y, patch_size)
    porta_scores = _score_patch(porta_patch)
    carina_scores = _score_patch(carina_patch)

    return {
        "patch_size": patch_size,
        "global": _score_global(image),
        "porta_patch": asdict(porta_scores),
        "carina_patch": asdict(carina_scores),
        "roi_mean": _mean_patch_scores(porta_scores, carina_scores),
    }


def composite_quality_score(scores: dict[str, Any]) -> float:
    porta = scores["porta_patch"]
    carina = scores["carina_patch"]
    global_scores = scores["global"]

    # Compress large sharpness magnitudes so one term does not dominate the total.
    porta_sharp = np.log1p(float(porta["sharpness"]))
    carina_sharp = np.log1p(float(carina["sharpness"]))
    porta_edge = np.log1p(float(porta["edge_strength"]))
    carina_edge = np.log1p(float(carina["edge_strength"]))

    near_white_penalty = 5.0 * float(global_scores["near_white_ratio"])
    noise_penalty = 0.01 * float(global_scores["background_noise_std"])

    return float(
        0.30 * porta_edge
        + 0.30 * porta_sharp
        + 0.20 * carina_edge
        + 0.20 * carina_sharp
        - near_white_penalty
        - noise_penalty
    )
