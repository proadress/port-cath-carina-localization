from __future__ import annotations

import base64
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import ImageDraw
import streamlit as st
import streamlit.components.v1 as components
from streamlit_image_coordinates import streamlit_image_coordinates

from precision_cath.annotation_tool import COCOManager
from precision_cath.coco_viewer import (
    DicomRenderConfig,
    ViewerRecord,
    get_keypoint_colors,
    load_dicom_defaults,
    load_viewer_records,
    render_dicom_pixels,
    render_dicom_record,
    render_png_path,
)
from precision_cath.config import INTERIM_DATA_DIR, PROJ_ROOT
from precision_cath.quality_scores import (
    PATCH_SIZE,
    composite_quality_score,
    score_rendered_dicom,
)

ANNOTATION_PATH = INTERIM_DATA_DIR / "annotations_coco.json"
PNG_DIR = INTERIM_DATA_DIR / "png_crop"
DICOM_DIR = INTERIM_DATA_DIR / "dcm"
PORTA_COLOR = (255, 80, 80)
CARINA_COLOR = (0, 200, 255)
IMAGE_TYPES = ("PNG Compare", "PNG Crop", "Preset PNG", "DICOM")
PRESET_PATH = PROJ_ROOT / "runs" / "dicom_search" / "best_presets.json"
PRESET_PNG_DIR = PROJ_ROOT / "runs" / "dicom_search" / "rendered_png"
ANNOTATION_MAX_WIDTH = 1100
ANNOTATION_MAX_HEIGHT = 700


@st.cache_data(show_spinner=False)
def load_records():
    return load_viewer_records(ANNOTATION_PATH, PNG_DIR, DICOM_DIR)


@st.cache_data(show_spinner=False)
def load_annotation_summary():
    data = json.loads(ANNOTATION_PATH.read_text())
    return {
        "images": len(data.get("images", [])),
        "annotations": len(data.get("annotations", [])),
        "categories": data.get("categories", []),
    }


@st.cache_data(show_spinner=False)
def get_dicom_defaults(dicom_path: str):
    return load_dicom_defaults(Path(dicom_path))


@st.cache_data(show_spinner=False)
def load_dicom_presets(path: str):
    preset_path = Path(path)
    if not preset_path.exists():
        return {}
    return json.loads(preset_path.read_text())


def clear_annotation_caches() -> None:
    load_records.clear()
    load_annotation_summary.clear()


def annotation_state_key(image_id: int) -> str:
    return f"annotation_points_{image_id}"


def get_annotation_points(image_id: int) -> list[tuple[float, float]]:
    return st.session_state.setdefault(annotation_state_key(image_id), [])


def set_annotation_points(image_id: int, points: list[tuple[float, float]]) -> None:
    st.session_state[annotation_state_key(image_id)] = points


def clear_annotation_points(image_id: int) -> None:
    st.session_state.pop(annotation_state_key(image_id), None)


def load_existing_annotation_points(
    record: ViewerRecord, image_type: str
) -> list[tuple[float, float]]:
    if image_type == "PNG Crop":
        return [
            (record.png_porta_x, record.png_porta_y),
            (record.png_carina_x, record.png_carina_y),
        ]
    return [
        (record.dicom_porta_x, record.dicom_porta_y),
        (record.dicom_carina_x, record.dicom_carina_y),
    ]


def map_display_points_to_coco(
    record: ViewerRecord, image_type: str, points: list[tuple[float, float]]
) -> list[float]:
    if len(points) != 2:
        raise ValueError("Need exactly 2 points")

    if image_type == "PNG Crop":
        porta_x, porta_y = points[0]
        carina_x, carina_y = points[1]
    else:
        left = float((record.crop or {}).get("left", (record.crop or {}).get("x_offset", 0)))
        top = float((record.crop or {}).get("top", (record.crop or {}).get("y_offset", 0)))
        porta_x, porta_y = points[0][0] - left, points[0][1] - top
        carina_x, carina_y = points[1][0] - left, points[1][1] - top

    porta_x = min(max(porta_x, 0.0), float(record.png_width - 1))
    porta_y = min(max(porta_y, 0.0), float(record.png_height - 1))
    carina_x = min(max(carina_x, 0.0), float(record.png_width - 1))
    carina_y = min(max(carina_y, 0.0), float(record.png_height - 1))
    return [porta_x, porta_y, 2.0, carina_x, carina_y, 2.0]


def save_annotation(
    record: ViewerRecord, image_type: str, points: list[tuple[float, float]]
) -> None:
    keypoints = map_display_points_to_coco(record, image_type, points)
    manager = COCOManager(ANNOTATION_PATH)
    success = manager.save_annotation(
        record.image_id, keypoints, (record.png_width, record.png_height)
    )
    if not success:
        raise RuntimeError(f"Failed to save annotation for image_id={record.image_id}")
    clear_annotation_caches()


def draw_annotation_preview(image, points: list[tuple[float, float]]) -> None:
    if not points:
        return

    draw = ImageDraw.Draw(image)
    if len(points) >= 1:
        x, y = points[0]
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=PORTA_COLOR, outline=(255, 255, 255))
    if len(points) >= 2:
        x, y = points[1]
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=CARINA_COLOR, outline=(255, 255, 255))


def get_annotation_display_size(width: int, height: int) -> tuple[int, int]:
    scale = min(
        ANNOTATION_MAX_WIDTH / max(width, 1),
        ANNOTATION_MAX_HEIGHT / max(height, 1),
        1.0,
    )
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def scale_click_to_image(
    clicked: dict[str, int | float],
    displayed_size: tuple[int, int],
    original_size: tuple[int, int],
) -> tuple[float, float]:
    display_width, display_height = displayed_size
    original_width, original_height = original_size
    x = float(clicked["x"]) * original_width / max(display_width, 1)
    y = float(clicked["y"]) * original_height / max(display_height, 1)
    return (
        min(max(x, 0.0), float(original_width - 1)),
        min(max(y, 0.0), float(original_height - 1)),
    )


def set_record(index: int) -> None:
    st.session_state["record_index"] = max(0, min(index, len(load_records()) - 1))


def reset_dicom_controls() -> None:
    st.session_state["dicom_normalize_mode"] = "window"
    st.session_state["dicom_invert"] = False
    st.session_state["dicom_clahe"] = False
    st.session_state["dicom_clahe_clip_limit"] = 2.0
    st.session_state["dicom_clahe_tile_grid_size"] = 8
    st.session_state.pop("dicom_window_center", None)
    st.session_state.pop("dicom_window_width", None)


def apply_dicom_preset(config_dict: dict[str, object]) -> None:
    st.session_state["dicom_normalize_mode"] = str(config_dict["normalize_mode"])
    st.session_state["dicom_invert"] = False
    st.session_state["dicom_clahe"] = bool(config_dict["clahe"])
    st.session_state["dicom_clahe_clip_limit"] = _to_float(config_dict["clahe_clip_limit"])
    st.session_state["dicom_clahe_tile_grid_size"] = _to_int(config_dict["clahe_tile_grid_size"])
    if config_dict["window_center"] is None:
        st.session_state.pop("dicom_window_center", None)
    else:
        st.session_state["dicom_window_center"] = _to_int(config_dict["window_center"])
    if config_dict["window_width"] is None:
        st.session_state.pop("dicom_window_width", None)
    else:
        st.session_state["dicom_window_width"] = max(_to_int(config_dict["window_width"]), 1)


def _to_float(value: object | None) -> float:
    if value is None:
        raise ValueError("Expected numeric value, got None")
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        return float(value)
    raise TypeError(f"Expected numeric value, got {type(value).__name__}")


def _to_int(value: object | None) -> int:
    return int(_to_float(value))


def image_to_data_url(image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_panel(title: str, image, score: float | None = None) -> None:
    score_badge = (
        f"""
        <div style="
          position:absolute;
          left:0.75rem;
          bottom:0.75rem;
          padding:0.25rem 0.5rem;
          border-radius:0.4rem;
          background:rgba(0,0,0,0.72);
          color:white;
          font-size:0.85rem;
          line-height:1.1;
          font-weight:600;
        ">Score {score:.3f}</div>
        """
        if score is not None
        else ""
    )
    st.markdown(
        f"""
        <div style="font-size:0.9rem;font-weight:600;margin:0 0 0.35rem 0;">{title}</div>
        <div class="viewer-frame" style="height:42vh;position:relative;">
          <img src="{image_to_data_url(image)}" alt="{title}" style="max-height:42vh;" />
          {score_badge}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_panel(title: str, note: str = "Reserved") -> None:
    st.markdown(
        f"""
        <div style="font-size:0.9rem;font-weight:600;margin:0 0 0.35rem 0;">{title}</div>
        <div style="
            height:42vh;
            display:flex;
            align-items:center;
            justify-content:center;
            border:none;
            border-radius:0.5rem;
            color:#777;
            background:transparent;
        ">{note}</div>
        """,
        unsafe_allow_html=True,
    )


def render_copy_button(label: str, payload: str, button_id: str) -> None:
    escaped_payload = json.dumps(payload)
    components.html(
        f"""
        <div style="margin: 0.5rem 0 0.75rem 0;">
          <button id="{button_id}" style="
            width: 100%;
            padding: 0.45rem 0.75rem;
            border-radius: 0.5rem;
            border: 1px solid #d0d7de;
            background: white;
            cursor: pointer;
          ">{label}</button>
        </div>
        <script>
        const payload = {escaped_payload};
        const button = document.getElementById("{button_id}");
        button.addEventListener("click", async () => {{
          await navigator.clipboard.writeText(payload);
          button.innerText = "Copied";
          setTimeout(() => {{ button.innerText = "{label}"; }}, 1200);
        }});
        </script>
        """,
        height=58,
    )


def pil_to_grayscale_array(image) -> np.ndarray:
    return np.array(image.convert("L"))


def main() -> None:
    st.set_page_config(page_title="Precision Cath Viewer", layout="wide")
    st.markdown(
        """
        <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            overflow: hidden;
        }
        .block-container {
            padding-top: 0.5rem;
            padding-bottom: 0.25rem;
            padding-left: 1rem;
            padding-right: 1rem;
            max-width: 100%;
        }
        [data-testid="stImage"] img {
            max-height: 85vh;
        }
        .viewer-frame {
            height: 88vh;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
        }
        .viewer-frame img {
            max-width: 100%;
            max-height: 88vh;
            width: auto;
            height: auto;
            object-fit: contain;
            display: block;
            margin: 0 auto;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    records = load_records()
    if not records:
        st.error("No valid PNG + COCO records found.")
        return

    if "record_index" not in st.session_state:
        st.session_state["record_index"] = 0
    if "image_type" not in st.session_state:
        st.session_state["image_type"] = "PNG Compare"
    if "show_keypoints" not in st.session_state:
        st.session_state["show_keypoints"] = True
    if "annotate_mode" not in st.session_state:
        st.session_state["annotate_mode"] = False
    if "dicom_normalize_mode" not in st.session_state:
        st.session_state["dicom_normalize_mode"] = "window"
    if "dicom_invert" not in st.session_state:
        st.session_state["dicom_invert"] = False
    if "dicom_clahe" not in st.session_state:
        st.session_state["dicom_clahe"] = False
    if "dicom_clahe_clip_limit" not in st.session_state:
        st.session_state["dicom_clahe_clip_limit"] = 2.0
    if "dicom_clahe_tile_grid_size" not in st.session_state:
        st.session_state["dicom_clahe_tile_grid_size"] = 8

    record_ids = [record.image_id for record in records]
    current_index = st.session_state["record_index"]
    current_record = records[current_index]
    _porta_color, _carina_color = get_keypoint_colors(ANNOTATION_PATH)
    porta_color, carina_color = PORTA_COLOR, CARINA_COLOR
    dicom_presets = load_dicom_presets(str(PRESET_PATH))

    with st.sidebar:
        st.header("Viewer")
        selected_type = st.selectbox(
            "Type",
            IMAGE_TYPES,
            index=IMAGE_TYPES.index(st.session_state["image_type"]),
        )
        st.session_state["image_type"] = selected_type
        st.toggle("Show keypoints", key="show_keypoints")
        if selected_type != "PNG Compare":
            st.toggle("Annotate mode", key="annotate_mode")
        else:
            st.session_state["annotate_mode"] = False

        selected_id = st.selectbox("Case", record_ids, index=current_index)
        selected_index = record_ids.index(selected_id)
        if selected_index != current_index:
            set_record(selected_index)
            current_index = st.session_state["record_index"]
            current_record = records[current_index]

        current_preset = dicom_presets.get(str(current_record.image_id))

        if st.session_state["image_type"] == "DICOM":
            st.subheader("DICOM View")
            if st.button("Reset DICOM controls", use_container_width=True):
                reset_dicom_controls()
                st.rerun()
            if current_preset:
                st.caption(
                    f"Preset metric: {current_preset.get('metric', 'unknown')} "
                    f"score={current_preset.get('best_score', 'n/a')}"
                )
                if st.button("Load optimized preset", use_container_width=True):
                    apply_dicom_preset(current_preset["dicom_render_config"])
                    st.rerun()

            st.selectbox(
                "Normalize",
                ("window", "minmax", "percentile"),
                key="dicom_normalize_mode",
            )
            st.toggle("Invert", key="dicom_invert")
            st.toggle("CLAHE", key="dicom_clahe")

            if current_record.dicom_path is not None:
                defaults = get_dicom_defaults(str(current_record.dicom_path))
                default_wc = (
                    defaults.window_center if defaults.window_center is not None else 2048.0
                )
                default_ww = defaults.window_width if defaults.window_width is not None else 4096.0

                st.slider(
                    "Window center",
                    min_value=-2048,
                    max_value=4096,
                    value=int(default_wc),
                    key="dicom_window_center",
                )
                st.slider(
                    "Window width",
                    min_value=1,
                    max_value=8192,
                    value=max(int(default_ww), 1),
                    key="dicom_window_width",
                )

            if st.session_state["dicom_clahe"]:
                st.slider(
                    "CLAHE clip limit",
                    min_value=0.5,
                    max_value=8.0,
                    value=2.0,
                    step=0.5,
                    key="dicom_clahe_clip_limit",
                )
                st.slider(
                    "CLAHE tile size",
                    min_value=2,
                    max_value=32,
                    value=8,
                    step=2,
                    key="dicom_clahe_tile_grid_size",
                )

        prev_col, next_col = st.columns(2)
        with prev_col:
            if st.button("Previous", use_container_width=True, disabled=current_index == 0):
                set_record(current_index - 1)
                st.rerun()
        with next_col:
            if st.button(
                "Next",
                use_container_width=True,
                disabled=current_index == len(records) - 1,
            ):
                set_record(current_index + 1)
                st.rerun()

        summary = load_annotation_summary()
        st.caption(
            f"Valid cases: {len(records)} / images: {summary['images']} / "
            f"annotations: {summary['annotations']}"
        )
        with st.expander("Case Info"):
            st.json(
                {
                    "type": st.session_state["image_type"],
                    "image_id": current_record.image_id,
                    "file_name": current_record.file_name,
                    "png_path": str(current_record.png_path) if current_record.png_path else None,
                    "crop_png_path": str(PNG_DIR / current_record.file_name)
                    if st.session_state["image_type"] == "PNG Crop"
                    else None,
                    "preset_png_path": str(PRESET_PNG_DIR / current_record.file_name)
                    if st.session_state["image_type"] == "Preset PNG"
                    else None,
                    "compare_paths": {
                        "png_crop": str(PNG_DIR / current_record.file_name),
                        "preset_png": str(PRESET_PNG_DIR / current_record.file_name),
                    }
                    if st.session_state["image_type"] == "PNG Compare"
                    else None,
                    "dicom_path": str(current_record.dicom_path)
                    if current_record.dicom_path
                    else None,
                    "png_size": {
                        "width": current_record.png_width,
                        "height": current_record.png_height,
                    },
                    "original_size": {
                        "width": current_record.original_width,
                        "height": current_record.original_height,
                    },
                    "porta": {
                        "png_x": current_record.png_porta_x,
                        "png_y": current_record.png_porta_y,
                        "dicom_x": current_record.dicom_porta_x,
                        "dicom_y": current_record.dicom_porta_y,
                    },
                    "carina": {
                        "png_x": current_record.png_carina_x,
                        "png_y": current_record.png_carina_y,
                        "dicom_x": current_record.dicom_carina_x,
                        "dicom_y": current_record.dicom_carina_y,
                    },
                    "pixel_spacing": current_record.pixel_spacing,
                    "crop": current_record.crop,
                },
                expanded=False,
            )

        with st.expander("Legend"):
            st.markdown(f"- PORTA: rgb{porta_color}\n- CARINA: rgb{carina_color}")

        if st.session_state["annotate_mode"]:
            points = get_annotation_points(current_record.image_id)
            st.subheader("Annotation")
            st.caption("Click image: 1st = PORTA, 2nd = CARINA")
            st.json(
                {
                    "points_set": len(points),
                    "porta": points[0] if len(points) >= 1 else None,
                    "carina": points[1] if len(points) >= 2 else None,
                },
                expanded=False,
            )
            annotation_cols = st.columns(3)
            with annotation_cols[0]:
                if st.button("Load existing", use_container_width=True):
                    set_annotation_points(
                        current_record.image_id,
                        load_existing_annotation_points(
                            current_record, st.session_state["image_type"]
                        ),
                    )
                    st.rerun()
            with annotation_cols[1]:
                if st.button("Undo", use_container_width=True, disabled=not points):
                    set_annotation_points(current_record.image_id, points[:-1])
                    st.rerun()
            with annotation_cols[2]:
                if st.button("Clear", use_container_width=True, disabled=not points):
                    clear_annotation_points(current_record.image_id)
                    st.rerun()

            if st.button("Save annotation", use_container_width=True, disabled=len(points) != 2):
                save_annotation(current_record, st.session_state["image_type"], points)
                clear_annotation_points(current_record.image_id)
                st.success("Annotation saved")
                st.rerun()

    image_type = st.session_state["image_type"]
    if image_type == "PNG Crop":
        crop_png_path = PNG_DIR / current_record.file_name
        if not crop_png_path.exists():
            st.error(f"PNG crop not found: {crop_png_path}")
            return
        rendered = render_png_path(
            crop_png_path,
            current_record.png_porta_x,
            current_record.png_porta_y,
            current_record.png_carina_x,
            current_record.png_carina_y,
            porta_color,
            carina_color,
            show_keypoints=st.session_state["show_keypoints"],
        )
    elif image_type == "Preset PNG":
        preset_png_path = PRESET_PNG_DIR / current_record.file_name
        if not preset_png_path.exists():
            st.error(f"Preset PNG not found: {preset_png_path}. Generate preset PNG files first.")
            return
        rendered = render_png_path(
            preset_png_path,
            current_record.dicom_porta_x,
            current_record.dicom_porta_y,
            current_record.dicom_carina_x,
            current_record.dicom_carina_y,
            porta_color,
            carina_color,
            show_keypoints=st.session_state["show_keypoints"],
        )
    elif image_type == "PNG Compare":
        crop_png_path = PNG_DIR / current_record.file_name
        crop_rendered = (
            render_png_path(
                crop_png_path,
                current_record.png_porta_x,
                current_record.png_porta_y,
                current_record.png_carina_x,
                current_record.png_carina_y,
                porta_color,
                carina_color,
                show_keypoints=st.session_state["show_keypoints"],
            )
            if crop_png_path.exists()
            else None
        )
        crop_base = (
            render_png_path(
                crop_png_path,
                current_record.png_porta_x,
                current_record.png_porta_y,
                current_record.png_carina_x,
                current_record.png_carina_y,
                porta_color,
                carina_color,
                show_keypoints=False,
            )
            if crop_png_path.exists()
            else None
        )
    else:
        if current_record.dicom_path is None:
            st.error("Selected case does not have a DICOM image.")
            return
        dicom_config = DicomRenderConfig(
            normalize_mode=st.session_state["dicom_normalize_mode"],
            window_center=_to_float(st.session_state.get("dicom_window_center"))
            if "dicom_window_center" in st.session_state
            else None,
            window_width=_to_float(st.session_state.get("dicom_window_width"))
            if "dicom_window_width" in st.session_state
            else None,
            invert=bool(st.session_state["dicom_invert"]),
            clahe=bool(st.session_state["dicom_clahe"]),
            clahe_clip_limit=float(st.session_state["dicom_clahe_clip_limit"]),
            clahe_tile_grid_size=int(st.session_state["dicom_clahe_tile_grid_size"]),
        )
        dicom_pixels = render_dicom_pixels(current_record, config=dicom_config)
        rendered = render_dicom_record(
            current_record,
            porta_color,
            carina_color,
            show_keypoints=st.session_state["show_keypoints"],
            config=dicom_config,
        )
        scores = score_rendered_dicom(
            dicom_pixels,
            current_record.dicom_porta_x,
            current_record.dicom_porta_y,
            current_record.dicom_carina_x,
            current_record.dicom_carina_y,
            patch_size=PATCH_SIZE,
        )
        tuning_payload = {
            "image_id": current_record.image_id,
            "file_name": current_record.file_name,
            "image_type": image_type,
            "dicom_render_config": asdict(dicom_config),
            "score_patch_size": PATCH_SIZE,
            "scores": scores,
        }
        payload_text = json.dumps(tuning_payload, indent=2)

    if image_type != "PNG Compare" and st.session_state["annotate_mode"]:
        draw_annotation_preview(rendered, get_annotation_points(current_record.image_id))

    if image_type == "PNG Compare":
        top_left, top_right = st.columns(2)
        with top_left:
            if crop_rendered is not None:
                crop_scores = score_rendered_dicom(
                    pil_to_grayscale_array(crop_base),
                    current_record.png_porta_x,
                    current_record.png_porta_y,
                    current_record.png_carina_x,
                    current_record.png_carina_y,
                    patch_size=PATCH_SIZE,
                )
                render_panel(
                    "PNG Crop",
                    crop_rendered,
                    score=composite_quality_score(crop_scores),
                )
            else:
                render_empty_panel("PNG Crop", "Not found")
        with top_right:
            preset_png_path = PRESET_PNG_DIR / current_record.file_name
            preset_rendered = (
                render_png_path(
                    preset_png_path,
                    current_record.dicom_porta_x,
                    current_record.dicom_porta_y,
                    current_record.dicom_carina_x,
                    current_record.dicom_carina_y,
                    porta_color,
                    carina_color,
                    show_keypoints=st.session_state["show_keypoints"],
                )
                if preset_png_path.exists()
                else None
            )
            preset_base = (
                render_png_path(
                    preset_png_path,
                    current_record.dicom_porta_x,
                    current_record.dicom_porta_y,
                    current_record.dicom_carina_x,
                    current_record.dicom_carina_y,
                    porta_color,
                    carina_color,
                    show_keypoints=False,
                )
                if preset_png_path.exists()
                else None
            )
            if preset_rendered is not None:
                preset_scores = score_rendered_dicom(
                    pil_to_grayscale_array(preset_base),
                    current_record.dicom_porta_x,
                    current_record.dicom_porta_y,
                    current_record.dicom_carina_x,
                    current_record.dicom_carina_y,
                    patch_size=PATCH_SIZE,
                )
                render_panel(
                    "Preset PNG",
                    preset_rendered,
                    score=composite_quality_score(preset_scores),
                )
            else:
                render_empty_panel("Preset PNG", "Not found")

        bottom_left, bottom_right = st.columns(2)
        with bottom_left:
            render_empty_panel("Panel 3", "")
        with bottom_right:
            render_empty_panel("Panel 4", "")
    elif st.session_state["annotate_mode"]:
        display_width, display_height = get_annotation_display_size(*rendered.size)
        click_key = (
            f"annotate-{image_type}-{current_record.image_id}-"
            f"{len(get_annotation_points(current_record.image_id))}"
        )
        st.markdown(
            f"""
            <div class="viewer-frame" style="height:auto;min-height:0;">
              <div style="width:{display_width}px;max-width:100%;margin:0 auto;"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        clicked = streamlit_image_coordinates(
            rendered,
            key=click_key,
            width=display_width,
            height=display_height,
            use_column_width="never",
            cursor="crosshair",
        )
        if clicked:
            points = get_annotation_points(current_record.image_id)
            new_point = scale_click_to_image(
                clicked,
                (display_width, display_height),
                rendered.size,
            )
            if not points or points[-1] != new_point:
                updated_points = points[:2]
                if len(updated_points) >= 2:
                    updated_points = [updated_points[0]]
                updated_points.append(new_point)
                set_annotation_points(current_record.image_id, updated_points)
                st.rerun()
    else:
        st.markdown(
            f'<div class="viewer-frame"><img src="{image_to_data_url(rendered)}" alt="{current_record.file_name}"></div>',
            unsafe_allow_html=True,
        )

    if image_type == "DICOM":
        with st.sidebar:
            st.subheader("Scores")
            st.caption("Raw metrics only. No combined total score yet.")
            st.markdown("**Global**")
            st.json(scores["global"], expanded=False)
            st.markdown("**PORTA patch**")
            st.json(scores["porta_patch"], expanded=False)
            st.markdown("**CARINA patch**")
            st.json(scores["carina_patch"], expanded=False)
            st.markdown("**ROI mean**")
            st.json(scores["roi_mean"], expanded=False)

            st.subheader("Tuning Payload")
            render_copy_button(
                "Copy current tuning",
                payload_text,
                f"copy-tuning-{current_record.image_id}",
            )
            st.code(payload_text, language="json")


if __name__ == "__main__":
    main()
