from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pydicom
from pydicom.multival import MultiValue

PORTA_FALLBACK = (255, 80, 80)
CARINA_FALLBACK = (255, 215, 0)


@dataclass(frozen=True)
class ViewerRecord:
    image_id: int
    file_name: str
    png_path: Path | None
    dicom_path: Path | None
    png_width: int
    png_height: int
    original_width: int
    original_height: int
    png_porta_x: float
    png_porta_y: float
    png_carina_x: float
    png_carina_y: float
    dicom_porta_x: float
    dicom_porta_y: float
    dicom_carina_x: float
    dicom_carina_y: float
    pixel_spacing: dict[str, Any] | None
    crop: dict[str, Any] | None


@dataclass(frozen=True)
class DicomRenderConfig:
    normalize_mode: str = "window"
    window_center: float | None = None
    window_width: float | None = None
    invert: bool = False
    clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: int = 8


@dataclass(frozen=True)
class DicomDefaults:
    window_center: float | None
    window_width: float | None
    photometric_interpretation: str


@dataclass(frozen=True)
class DicomSource:
    pixels: np.ndarray
    defaults: DicomDefaults


def _get_crop_offsets(crop: dict[str, Any] | None) -> tuple[float, float]:
    if not crop:
        return 0.0, 0.0

    if "left" in crop or "top" in crop:
        return float(crop.get("left", 0)), float(crop.get("top", 0))

    return float(crop.get("x_offset", 0)), float(crop.get("y_offset", 0))


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def load_viewer_records(
    annotation_path: Path, png_dir: Path, dicom_dir: Path
) -> list[ViewerRecord]:
    data = json.loads(annotation_path.read_text())
    annotations_by_image = {ann["image_id"]: ann for ann in data.get("annotations", [])}

    records: list[ViewerRecord] = []
    for image_entry in sorted(data.get("images", []), key=lambda item: int(item["id"])):
        annotation = annotations_by_image.get(image_entry["id"])
        if annotation is None:
            continue

        image_id = int(image_entry["id"])
        file_name = image_entry["file_name"]
        png_path = png_dir / file_name
        dicom_path = dicom_dir / f"{image_id}.dcm"
        png_exists = png_path.exists()
        dicom_exists = dicom_path.exists()
        if not png_exists and not dicom_exists:
            continue

        crop = image_entry.get("crop") or image_entry.get("crop_info")
        left_offset, top_offset = _get_crop_offsets(crop)
        png_porta_x, png_porta_y, _, png_carina_x, png_carina_y, _ = annotation["keypoints"]

        original_width = int(image_entry.get("original_width", image_entry["width"]))
        original_height = int(image_entry.get("original_height", image_entry["height"]))

        dicom_porta_x = _clamp(float(png_porta_x) + left_offset, 0, original_width - 1)
        dicom_porta_y = _clamp(float(png_porta_y) + top_offset, 0, original_height - 1)
        dicom_carina_x = _clamp(float(png_carina_x) + left_offset, 0, original_width - 1)
        dicom_carina_y = _clamp(float(png_carina_y) + top_offset, 0, original_height - 1)

        records.append(
            ViewerRecord(
                image_id=image_id,
                file_name=file_name,
                png_path=png_path if png_exists else None,
                dicom_path=dicom_path if dicom_exists else None,
                png_width=int(image_entry["width"]),
                png_height=int(image_entry["height"]),
                original_width=original_width,
                original_height=original_height,
                png_porta_x=float(png_porta_x),
                png_porta_y=float(png_porta_y),
                png_carina_x=float(png_carina_x),
                png_carina_y=float(png_carina_y),
                dicom_porta_x=dicom_porta_x,
                dicom_porta_y=dicom_porta_y,
                dicom_carina_x=dicom_carina_x,
                dicom_carina_y=dicom_carina_y,
                pixel_spacing=image_entry.get("pixel_spacing"),
                crop=crop,
            )
        )

    return records


def get_keypoint_colors(
    annotation_path: Path,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    data = json.loads(annotation_path.read_text())
    categories = data.get("categories", [])
    if not categories:
        return PORTA_FALLBACK, CARINA_FALLBACK

    colors = categories[0].get("keypoint_colors", [])
    porta_color = tuple(colors[0]) if len(colors) > 0 else PORTA_FALLBACK
    carina_color = tuple(colors[1]) if len(colors) > 1 else CARINA_FALLBACK
    return porta_color, carina_color


def _draw_markers(
    image: Image.Image,
    porta_x: float,
    porta_y: float,
    carina_x: float,
    carina_y: float,
    porta_color: tuple[int, int, int],
    carina_color: tuple[int, int, int],
) -> Image.Image:
    draw = ImageDraw.Draw(image)
    draw.ellipse(
        (
            porta_x - 6,
            porta_y - 6,
            porta_x + 6,
            porta_y + 6,
        ),
        fill=porta_color,
        outline=(255, 255, 255),
    )
    draw.ellipse(
        (
            carina_x - 6,
            carina_y - 6,
            carina_x + 6,
            carina_y + 6,
        ),
        fill=carina_color,
        outline=(255, 255, 255),
    )
    return image


@lru_cache(maxsize=512)
def _load_rgb_image_cached(path_str: str, mtime_ns: int) -> np.ndarray:
    del mtime_ns
    return np.array(Image.open(path_str).convert("RGB"))


def render_png_record(
    record: ViewerRecord,
    porta_color: tuple[int, int, int],
    carina_color: tuple[int, int, int],
    show_keypoints: bool = True,
) -> Image.Image:
    if record.png_path is None:
        raise FileNotFoundError(f"Missing PNG for image_id={record.image_id}")
    image = Image.fromarray(
        _load_rgb_image_cached(str(record.png_path), record.png_path.stat().st_mtime_ns).copy()
    )
    if not show_keypoints:
        return image

    return _draw_markers(
        image,
        record.png_porta_x,
        record.png_porta_y,
        record.png_carina_x,
        record.png_carina_y,
        porta_color,
        carina_color,
    )


def render_png_path(
    png_path: Path,
    porta_x: float,
    porta_y: float,
    carina_x: float,
    carina_y: float,
    porta_color: tuple[int, int, int],
    carina_color: tuple[int, int, int],
    show_keypoints: bool = True,
) -> Image.Image:
    image = Image.fromarray(
        _load_rgb_image_cached(str(png_path), png_path.stat().st_mtime_ns).copy()
    )
    if not show_keypoints:
        return image

    return _draw_markers(
        image,
        porta_x,
        porta_y,
        carina_x,
        carina_y,
        porta_color,
        carina_color,
    )


def _read_dicom_pixels(ds: pydicom.Dataset) -> np.ndarray:
    pixel_array = ds.pixel_array
    if pixel_array.ndim > 2:
        pixel_array = pixel_array[0]

    pixels = pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return pixels * slope + intercept


def _to_scalar(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, MultiValue):
        return float(value[0])
    return float(value)


def load_dicom_defaults(dicom_path: Path) -> DicomDefaults:
    ds = pydicom.dcmread(dicom_path, stop_before_pixels=True)
    return DicomDefaults(
        window_center=_to_scalar(getattr(ds, "WindowCenter", None)),
        window_width=_to_scalar(getattr(ds, "WindowWidth", None)),
        photometric_interpretation=getattr(ds, "PhotometricInterpretation", "MONOCHROME2"),
    )


def load_dicom_source(dicom_path: Path) -> DicomSource:
    ds = pydicom.dcmread(dicom_path)
    return DicomSource(
        pixels=_read_dicom_pixels(ds),
        defaults=DicomDefaults(
            window_center=_to_scalar(getattr(ds, "WindowCenter", None)),
            window_width=_to_scalar(getattr(ds, "WindowWidth", None)),
            photometric_interpretation=getattr(ds, "PhotometricInterpretation", "MONOCHROME2"),
        ),
    )


def _apply_normalize_mode(
    pixels: np.ndarray,
    normalize_mode: str,
    window_center: float | None,
    window_width: float | None,
) -> np.ndarray:
    if normalize_mode == "window" and window_center is not None and window_width is not None:
        width = max(float(window_width), 1.0)
        lower = float(window_center) - width / 2
        upper = float(window_center) + width / 2
        pixels = np.clip(pixels, lower, upper)
        return (pixels - lower) / (upper - lower)

    if normalize_mode == "percentile":
        lower = float(np.percentile(pixels, 1))
        upper = float(np.percentile(pixels, 99))
        if upper > lower:
            pixels = np.clip(pixels, lower, upper)
            return (pixels - lower) / (upper - lower)
        return np.zeros_like(pixels)

    pixel_min = float(pixels.min())
    pixel_max = float(pixels.max())
    if pixel_max > pixel_min:
        return (pixels - pixel_min) / (pixel_max - pixel_min)
    return np.zeros_like(pixels)


def _apply_clahe(pixels_uint8: np.ndarray, clip_limit: float, tile_grid_size: int) -> np.ndarray:
    clahe = cv2.createCLAHE(
        clipLimit=max(clip_limit, 0.1),
        tileGridSize=(max(tile_grid_size, 1), max(tile_grid_size, 1)),
    )
    return clahe.apply(pixels_uint8)


def render_dicom_record(
    record: ViewerRecord,
    porta_color: tuple[int, int, int],
    carina_color: tuple[int, int, int],
    show_keypoints: bool = True,
    config: DicomRenderConfig | None = None,
    source: DicomSource | None = None,
) -> Image.Image:
    if record.dicom_path is None:
        raise FileNotFoundError(f"Missing DICOM for image_id={record.image_id}")

    pixels_uint8 = render_dicom_pixels(record, config=config, source=source)

    image = Image.fromarray(pixels_uint8, mode="L").convert("RGB")
    if not show_keypoints:
        return image

    return _draw_markers(
        image,
        record.dicom_porta_x,
        record.dicom_porta_y,
        record.dicom_carina_x,
        record.dicom_carina_y,
        porta_color,
        carina_color,
    )


def render_dicom_pixels(
    record: ViewerRecord,
    config: DicomRenderConfig | None = None,
    source: DicomSource | None = None,
) -> np.ndarray:
    if record.dicom_path is None:
        raise FileNotFoundError(f"Missing DICOM for image_id={record.image_id}")

    config = config or DicomRenderConfig()
    source = source or load_dicom_source(record.dicom_path)
    pixels = source.pixels
    defaults = source.defaults
    window_center = (
        config.window_center if config.window_center is not None else defaults.window_center
    )
    window_width = (
        config.window_width if config.window_width is not None else defaults.window_width
    )

    normalized = _apply_normalize_mode(pixels, config.normalize_mode, window_center, window_width)
    pixels_uint8 = (normalized * 255).astype(np.uint8)

    if defaults.photometric_interpretation == "MONOCHROME1":
        pixels_uint8 = 255 - pixels_uint8
    if config.invert:
        pixels_uint8 = 255 - pixels_uint8
    if config.clahe:
        pixels_uint8 = _apply_clahe(
            pixels_uint8, config.clahe_clip_limit, config.clahe_tile_grid_size
        )

    return pixels_uint8
