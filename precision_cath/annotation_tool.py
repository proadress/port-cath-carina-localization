"""
precision_cath_final_working.py
PrecisionCath最終工作版本 - 修正dual view關鍵點座標問題
"""

from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
from loguru import logger
import numpy as np

from precision_cath.config import PROJ_ROOT

# ============================= 配置 =============================


@dataclass
class AnnotationConfig:
    """Configuration"""

    png_folder: Path = PROJ_ROOT / "data/interim/png"
    output_file: Path = PROJ_ROOT / "data/interim/annotations_coco.json"

    max_width: int = 2000
    max_height: int = 1000
    panel_width: int = 320
    border_size: int = 10

    bbox_size: int = 200
    point_size: int = 4
    line_width: int = 2
    line_length: int = 50
    cache_size_limit: int = 15

    colors = {
        "porta_saved": (0, 0, 255),
        "carina_saved": (0, 255, 0),
        "porta_editing": (0, 255, 255),
        "carina_editing": (255, 255, 0),
        "panel_bg": (50, 50, 50),
        "border": (255, 255, 255),
        "text_primary": (0, 255, 255),
        "text_secondary": (255, 255, 255),
        "text_status": (200, 200, 255),
        "crop_normal": (0, 200, 0),
        "crop_selected": (0, 255, 255),
        "crop_mask": (0, 0, 0),
    }


# ============================= 管理器 =============================


class ImageManager:
    def __init__(self, png_folder: Path, cache_limit: int = 15):
        self.png_folder = Path(png_folder)
        self.cache_limit = cache_limit
        self.image_cache = {}
        self._scan_available_images()

    def _scan_available_images(self):
        png_files = list(self.png_folder.glob("*.png"))
        valid_ids = []
        for png_file in png_files:
            try:
                valid_ids.append(int(png_file.stem))
            except ValueError:
                continue
        self.available_ids = sorted(valid_ids)
        logger.info(f"Found {len(self.available_ids)} images")

    def load_image(self, image_id: int) -> Optional[np.ndarray]:
        if image_id not in self.available_ids:
            return None
        if image_id in self.image_cache:
            return self.image_cache[image_id]

        img = cv2.imread(str(self.png_folder / f"{image_id}.png"))
        if img is None:
            return None

        if len(self.image_cache) >= self.cache_limit:
            oldest_key = next(iter(self.image_cache))
            del self.image_cache[oldest_key]

        self.image_cache[image_id] = img
        return img

    def get_image_position(self, image_id: int) -> Tuple[int, int]:
        try:
            current_idx = self.available_ids.index(image_id) + 1
            return current_idx, len(self.available_ids)
        except ValueError:
            return 0, len(self.available_ids)

    def navigate(self, current_id: int, direction: int) -> int:
        try:
            current_idx = self.available_ids.index(current_id)
            new_idx = max(0, min(len(self.available_ids) - 1, current_idx + direction))
            return self.available_ids[new_idx]
        except ValueError:
            return self.available_ids[0] if self.available_ids else current_id

    def cleanup(self):
        self.image_cache.clear()
        gc.collect()


class COCOManager:
    def __init__(self, output_path: Path):
        self.output_path = Path(output_path)
        self.data = self._create_base_structure()
        self.load_existing_data()

    def _create_base_structure(self) -> Dict:
        return {
            "info": {
                "description": "PrecisionCath Dataset",
                "version": "6.0",
                "year": 2025,
                "contributor": "PrecisionCath Team",
            },
            "images": [],
            "annotations": [],
            "categories": [
                {
                    "id": 1,
                    "name": "medical_keypoint",
                    "supercategory": "medical",
                    "keypoints": ["PORTA", "CARINA"],
                    "skeleton": [],
                }
            ],
        }

    def load_existing_data(self):
        if self.output_path.exists():
            try:
                with open(self.output_path, "r", encoding="utf-8") as f:
                    self.data = json.load(f)
                logger.info(f"Loaded {len(self.data.get('annotations', []))} annotations")
            except Exception as e:
                logger.warning(f"Failed to load data: {e}")

    def get_annotation(self, image_id: int) -> Optional[Dict]:
        for ann in self.data.get("annotations", []):
            if ann["image_id"] == image_id:
                return ann
        return None

    def get_image_info(self, image_id: int) -> Optional[Dict]:
        for img in self.data.get("images", []):
            if img["id"] == image_id:
                return img
        return None

    def save_annotation(
        self, image_id: int, keypoints: List[float], image_size: Tuple[int, int]
    ) -> bool:
        try:
            self.data["annotations"] = [
                ann for ann in self.data["annotations"] if ann["image_id"] != image_id
            ]
            bbox = self._calculate_bbox(keypoints, image_size[0], image_size[1])

            annotation_entry = {
                "id": len(self.data["annotations"]) + 1,
                "image_id": image_id,
                "category_id": 1,
                "keypoints": keypoints,
                "num_keypoints": 2,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0,
            }

            self.data["annotations"].append(annotation_entry)
            self._save_to_file()
            return True
        except Exception as e:
            logger.error(f"Save failed: {e}")
            return False

    def save_crop_info(
        self,
        image_id: int,
        crop_values: Dict,
        original_size: Tuple[int, int],
        cropped_size: Tuple[int, int],
    ) -> bool:
        try:
            self.data["images"] = [img for img in self.data["images"] if img["id"] != image_id]

            crop_info = crop_values.copy()
            crop_info["was_cropped"] = any(v > 0 for v in crop_values.values())

            image_entry = {
                "id": image_id,
                "width": cropped_size[0],
                "height": cropped_size[1],
                "file_name": f"{image_id}.png",
                "original_width": original_size[0],
                "original_height": original_size[1],
                "crop": crop_info,
            }

            self.data["images"].append(image_entry)
            self._save_to_file()
            return True
        except Exception as e:
            logger.error(f"Save crop failed: {e}")
            return False

    def _save_to_file(self):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def _calculate_bbox(
        self, keypoints: List[float], width: int, height: int, bbox_size: int = 200
    ) -> List[float]:
        porta_x, porta_y = keypoints[0], keypoints[1]
        carina_x, carina_y = keypoints[3], keypoints[4]

        center_x = (porta_x + carina_x) / 2
        center_y = (porta_y + carina_y) / 2

        half_size = bbox_size / 2
        bbox_x = max(0, min(center_x - half_size, width - bbox_size))
        bbox_y = max(0, min(center_y - half_size, height - bbox_size))

        actual_width = min(bbox_size, width)
        actual_height = min(bbox_size, height)

        return [bbox_x, bbox_y, actual_width, actual_height]


# ============================= 渲染器 =============================


class DisplayRenderer:
    def __init__(self, config: AnnotationConfig):
        self.config = config

    def create_cropped_preview(
        self, img: np.ndarray, crop_values: Dict
    ) -> Tuple[np.ndarray, float]:
        """Create cropped preview"""
        if any(v > 0 for v in crop_values.values()):
            h, w = img.shape[:2]
            top = crop_values.get("top", 0)
            bottom = h - crop_values.get("bottom", 0)
            left = crop_values.get("left", 0)
            right = w - crop_values.get("right", 0)

            if left < right and top < bottom:
                cropped = img[top:bottom, left:right]
            else:
                cropped = img
        else:
            cropped = img

        return self._scale_and_border(cropped)

    def create_original_with_overlay(
        self, img: np.ndarray, crop_values: Dict, crop_mode: int
    ) -> Tuple[np.ndarray, float]:
        """Create original with crop overlay"""
        display_img, scale = self._scale_and_border(img)
        self._draw_crop_overlay(display_img, crop_values, crop_mode, scale, img.shape[:2])
        return display_img, scale

    def _scale_and_border(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        """Scale and add border"""
        bordered = cv2.copyMakeBorder(
            img,
            self.config.border_size,
            self.config.border_size,
            self.config.border_size,
            self.config.border_size,
            cv2.BORDER_CONSTANT,
            value=self.config.colors["border"],
        )

        available_width = self.config.max_width - self.config.panel_width
        available_height = self.config.max_height

        h, w = bordered.shape[:2]
        if w > available_width or h > available_height:
            scale_w = available_width / w
            scale_h = available_height / h
            final_scale = min(scale_w, scale_h)
            new_w = int(w * final_scale)
            new_h = int(h * final_scale)
            display_img = cv2.resize(bordered, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            display_img = bordered
            final_scale = 1.0

        return display_img, final_scale

    def _draw_crop_overlay(
        self,
        img: np.ndarray,
        crop_values: Dict,
        crop_mode: int,
        scale: float,
        original_shape: Tuple[int, int],
    ):
        """Draw crop overlay"""
        if not any(v > 0 for v in crop_values.values()):
            return

        orig_h, orig_w = original_shape
        border_offset = int(self.config.border_size * scale)

        top = int(crop_values.get("top", 0) * scale) + border_offset
        bottom = int(orig_h * scale) + border_offset - int(crop_values.get("bottom", 0) * scale)
        left = int(crop_values.get("left", 0) * scale) + border_offset
        right = int(orig_w * scale) + border_offset - int(crop_values.get("right", 0) * scale)

        # Semi-transparent mask
        overlay = img.copy()
        h, w = img.shape[:2]

        if top > border_offset:
            cv2.rectangle(
                overlay,
                (border_offset, border_offset),
                (w - border_offset, top),
                self.config.colors["crop_mask"],
                -1,
            )
        if bottom < h - border_offset:
            cv2.rectangle(
                overlay,
                (border_offset, bottom),
                (w - border_offset, h - border_offset),
                self.config.colors["crop_mask"],
                -1,
            )
        cv2.rectangle(
            overlay, (border_offset, top), (left, bottom), self.config.colors["crop_mask"], -1
        )
        cv2.rectangle(
            overlay, (right, top), (w - border_offset, bottom), self.config.colors["crop_mask"], -1
        )

        cv2.addWeighted(img, 0.82, overlay, 0.18, 0, img)

        # Draw lines
        directions = ["", "top", "right", "bottom", "left"]
        if crop_values.get("top", 0) > 0:
            color = (
                self.config.colors["crop_selected"]
                if crop_mode == 1
                else self.config.colors["crop_normal"]
            )
            cv2.line(img, (left, top), (right, top), color, 3 if crop_mode == 1 else 1)
        if crop_values.get("right", 0) > 0:
            color = (
                self.config.colors["crop_selected"]
                if crop_mode == 2
                else self.config.colors["crop_normal"]
            )
            cv2.line(img, (right, top), (right, bottom), color, 3 if crop_mode == 2 else 1)
        if crop_values.get("bottom", 0) > 0:
            color = (
                self.config.colors["crop_selected"]
                if crop_mode == 3
                else self.config.colors["crop_normal"]
            )
            cv2.line(img, (left, bottom), (right, bottom), color, 3 if crop_mode == 3 else 1)
        if crop_values.get("left", 0) > 0:
            color = (
                self.config.colors["crop_selected"]
                if crop_mode == 4
                else self.config.colors["crop_normal"]
            )
            cv2.line(img, (left, top), (left, bottom), color, 3 if crop_mode == 4 else 1)

        # Show value text
        if crop_mode > 0:
            direction = ["", "TOP", "RIGHT", "BOTTOM", "LEFT"][crop_mode]
            value = crop_values[directions[crop_mode]]
            text = f"{direction}: {value}px"

            positions = [
                None,
                (left + 10, top - 10),
                (right - 150, top + 25),
                (left + 10, bottom + 25),
                (left + 10, top + 25),
            ]
            text_pos = positions[crop_mode]
            if text_pos:
                text_pos = (max(5, min(text_pos[0], w - 150)), max(20, min(text_pos[1], h - 10)))
                cv2.putText(
                    img,
                    text,
                    text_pos,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    self.config.colors["crop_selected"],
                    2,
                )

    def draw_keypoints(
        self, image: np.ndarray, keypoints: List[float], scale: float, is_editing: bool = False
    ):
        """Draw keypoints"""
        if len(keypoints) < 6:
            return

        border_offset = self.config.border_size * scale
        porta_x = keypoints[0] * scale + border_offset
        porta_y = keypoints[1] * scale + border_offset
        carina_x = keypoints[3] * scale + border_offset
        carina_y = keypoints[4] * scale + border_offset

        porta_color = (
            self.config.colors["porta_editing"]
            if is_editing
            else self.config.colors["porta_saved"]
        )
        carina_color = (
            self.config.colors["carina_editing"]
            if is_editing
            else self.config.colors["carina_saved"]
        )

        cv2.circle(image, (int(porta_x), int(porta_y)), self.config.point_size, porta_color, -1)
        self._draw_carina_v(image, carina_x, carina_y, carina_color)

    def _draw_carina_v(self, image: np.ndarray, x: float, y: float, color: Tuple[int, int, int]):
        """Draw CARINA V shape"""
        angle_rad = math.radians(40)
        x1_left = x - self.config.line_length * math.sin(angle_rad)
        y1_left = y + self.config.line_length * math.cos(angle_rad)
        x1_right = x + self.config.line_length * math.sin(angle_rad)
        y1_right = y + self.config.line_length * math.cos(angle_rad)

        cv2.line(
            image, (int(x), int(y)), (int(x1_left), int(y1_left)), color, self.config.line_width
        )
        cv2.line(
            image, (int(x), int(y)), (int(x1_right), int(y1_right)), color, self.config.line_width
        )
        cv2.circle(image, (int(x), int(y)), 4, color, -1)

    def create_single_view(
        self,
        img: np.ndarray,
        crop_values: Dict,
        crop_mode: int,
        keypoints_data: Optional[Dict] = None,
        show_points: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """Create single view with keypoints"""
        if crop_mode > 0:
            display_img, scale = self.create_original_with_overlay(img, crop_values, crop_mode)
        else:
            display_img, scale = self.create_cropped_preview(img, crop_values)

            # Draw keypoints only in annotation mode (crop_mode == 0)
            if show_points and keypoints_data:
                if "existing" in keypoints_data and keypoints_data["existing"]:
                    self.draw_keypoints(
                        display_img, keypoints_data["existing"]["keypoints"], scale, False
                    )
                if "editing" in keypoints_data and keypoints_data["editing"]:
                    self.draw_keypoints(display_img, keypoints_data["editing"], scale, True)

        return display_img, scale

    def create_dual_view(
        self,
        img: np.ndarray,
        crop_values: Dict,
        crop_mode: int,
        keypoints_data: Optional[Dict] = None,
        show_points: bool = True,
    ) -> Tuple[np.ndarray, float, Dict]:
        """Create dual view with proper keypoint handling"""
        # Left: cropped preview with keypoints
        left_img, left_scale = self.create_cropped_preview(img, crop_values)

        # Draw keypoints on left image (only in annotation mode)
        if show_points and crop_mode == 0 and keypoints_data:
            if "existing" in keypoints_data and keypoints_data["existing"]:
                self.draw_keypoints(
                    left_img, keypoints_data["existing"]["keypoints"], left_scale, False
                )
            if "editing" in keypoints_data and keypoints_data["editing"]:
                self.draw_keypoints(left_img, keypoints_data["editing"], left_scale, True)

        # Right: original with overlay (no keypoints)
        right_img, right_scale = self.create_original_with_overlay(img, crop_values, crop_mode)

        # Make same height
        h1, w1 = left_img.shape[:2]
        h2, w2 = right_img.shape[:2]
        target_height = max(h1, h2)

        if h1 != target_height:
            left_img = cv2.resize(left_img, (int(w1 * target_height / h1), target_height))
        if h2 != target_height:
            right_img = cv2.resize(right_img, (int(w2 * target_height / h2), target_height))

        # Combine with gap
        gap_width = 15
        gap = np.full((target_height, gap_width, 3), (100, 100, 100), dtype=np.uint8)
        combined = np.hstack([left_img, gap, right_img])

        # Layout info for mouse clicks
        layout_info = {
            "left_width": left_img.shape[1],
            "gap_width": gap_width,
            "left_scale": left_scale,
        }

        return combined, left_scale, layout_info

    def create_info_panel(self, image: np.ndarray, status_data: Dict) -> np.ndarray:
        """Create info panel"""
        h, w = image.shape[:2]
        panel_width = self.config.panel_width

        display_img = np.zeros((h, w + panel_width, 3), dtype=np.uint8)
        display_img[:h, panel_width : w + panel_width] = image

        cv2.rectangle(display_img, (0, 0), (panel_width, h), self.config.colors["panel_bg"], -1)
        cv2.line(display_img, (panel_width, 0), (panel_width, h), (100, 100, 100), 2)

        self._draw_panel_content(display_img, status_data)
        return display_img

    def _draw_panel_content(self, image: np.ndarray, status_data: Dict):
        """Draw panel content"""
        font = cv2.FONT_HERSHEY_SIMPLEX
        # font_scale = 0.45
        thickness = 1
        line_height = 20
        y_pos = 30

        cv2.putText(
            image,
            "PrecisionCath v6.0",
            (10, y_pos),
            font,
            0.65,
            self.config.colors["text_primary"],
            2,
        )
        y_pos += 35

        # Crop controls
        cv2.putText(image, "CROP CONTROLS:", (10, y_pos), font, 0.5, (0, 255, 0), thickness)
        y_pos += 22

        controls = [
            "0 - Toggle crop mode",
            "+/- - Adjust crop value",
            f"Current: {status_data.get('crop_mode_name', 'None')}",
        ]
        for i, text in enumerate(controls):
            color = (
                self.config.colors["crop_selected"]
                if i == 2 and status_data.get("crop_mode", 0) > 0
                else self.config.colors["text_secondary"]
            )
            cv2.putText(image, text, (15, y_pos), font, 0.4, color, thickness)
            y_pos += line_height

        y_pos += 10
        cv2.putText(image, "ANNOTATION:", (10, y_pos), font, 0.5, (0, 255, 0), thickness)
        y_pos += 22

        for text in ["Click - Mark point", "Enter - Save points", "R - Reset points"]:
            cv2.putText(
                image,
                text,
                (15, y_pos),
                font,
                0.4,
                self.config.colors["text_secondary"],
                thickness,
            )
            y_pos += line_height

        y_pos += 10
        cv2.putText(image, "DISPLAY:", (10, y_pos), font, 0.5, (0, 255, 0), thickness)
        y_pos += 22

        for text in [
            "S - Toggle points",
            "W - Single/Dual view",
            "A/D - Navigate",
            "Q - Jump to ID",
            "ESC - Exit",
        ]:
            cv2.putText(
                image,
                text,
                (15, y_pos),
                font,
                0.4,
                self.config.colors["text_secondary"],
                thickness,
            )
            y_pos += line_height

        y_pos += 15
        cv2.putText(image, "STATUS:", (10, y_pos), font, 0.5, (0, 255, 0), thickness)
        y_pos += 22

        status_lines = [
            f"Image: {status_data.get('current_idx', '?')}/{status_data.get('total_images', 0)}",
            f"ID: {status_data.get('current_id', '?')}",
            f"Points: {status_data.get('current_points', 0)}/2",
            f"View: {'Dual' if status_data.get('show_dual', False) else 'Single'}",
            f"Points: {'ON' if status_data.get('show_points', True) else 'OFF'}",
        ]

        for line in status_lines:
            cv2.putText(
                image, line, (15, y_pos), font, 0.4, self.config.colors["text_status"], thickness
            )
            y_pos += line_height

        # Crop status
        crop_values = status_data.get("crop_values", {})
        has_crop = any(v > 0 for v in crop_values.values())
        crop_text = f"Crop: T{crop_values.get('top', 0)} R{crop_values.get('right', 0)} B{crop_values.get('bottom', 0)} L{crop_values.get('left', 0)}"
        crop_color = (
            self.config.colors["crop_selected"] if has_crop else self.config.colors["text_status"]
        )
        cv2.putText(image, crop_text, (15, y_pos), font, 0.4, crop_color, thickness)


# ============================= 主工具 =============================


class PrecisionCathTool:
    def __init__(self, config: AnnotationConfig, start_image_id: Optional[int] = None):
        self.config = config
        self.image_manager = ImageManager(config.png_folder, config.cache_size_limit)
        self.coco_manager = COCOManager(config.output_file)
        self.renderer = DisplayRenderer(config)

        self.current_image_id = self._get_start_image_id(start_image_id)
        self.current_points = []
        self.current_scale = 1.0
        self.layout_info = {}

        self.crop_values = {"top": 0, "right": 0, "bottom": 0, "left": 0}
        self.crop_mode = 0
        self.crop_mode_names = ["None", "Top", "Right", "Bottom", "Left"]

        self.show_points = True
        self.show_dual_view = False
        self.window_name = "PrecisionCath Final Tool v6.0"

        self._load_current_crop_info()
        logger.info(f"Tool initialized - Image: {self.current_image_id}")

    def _get_start_image_id(self, start_id: Optional[int]) -> int:
        available_ids = self.image_manager.available_ids
        if not available_ids:
            return 1
        if start_id and start_id in available_ids:
            return start_id
        return available_ids[0]

    def _load_current_crop_info(self):
        image_info = self.coco_manager.get_image_info(self.current_image_id)
        if image_info and "crop" in image_info:
            crop_info = image_info["crop"]
            for direction in ["top", "right", "bottom", "left"]:
                self.crop_values[direction] = crop_info.get(direction, 0)
        else:
            self.crop_values = {"top": 0, "right": 0, "bottom": 0, "left": 0}

    def handle_mouse_click(self, x: int, y: int):
        """Handle mouse click with proper dual view support"""
        if self.crop_mode != 0:
            logger.warning("Switch to annotation mode (press 0)")
            return

        if len(self.current_points) >= 2:
            return

        adjusted_x = x - self.config.panel_width
        if adjusted_x < 0:
            return

        # Handle dual view clicks
        if self.show_dual_view and self.layout_info:
            left_width = self.layout_info["left_width"]
            gap_width = self.layout_info["gap_width"]

            if adjusted_x <= left_width:
                # Clicked on left (cropped) image
                click_x = adjusted_x
                click_y = y
                scale_to_use = self.layout_info["left_scale"]
            elif adjusted_x <= left_width + gap_width:
                # Clicked on gap
                logger.warning("Click on image, not gap")
                return
            else:
                # Clicked on right (original) image
                logger.warning("Click on left (cropped) side for annotation")
                return
        else:
            # Single view
            click_x = adjusted_x
            click_y = y
            scale_to_use = self.current_scale

        # Convert to image coordinates
        border_offset = self.config.border_size * scale_to_use
        final_x = click_x - border_offset
        final_y = click_y - border_offset

        original_x = final_x / scale_to_use
        original_y = final_y / scale_to_use

        if original_x < 0 or original_y < 0:
            return

        self.current_points.append((original_x, original_y))
        point_type = "PORTA" if len(self.current_points) == 1 else "CARINA"
        logger.info(f"Marked {point_type}: ({original_x:.1f}, {original_y:.1f})")

    def save_current_annotation(self) -> bool:
        if len(self.current_points) != 2:
            logger.warning("Need 2 points")
            return False

        img = self.image_manager.load_image(self.current_image_id)
        if img is None:
            return False

        if any(v > 0 for v in self.crop_values.values()):
            h, w = img.shape[:2]
            final_width = w - self.crop_values["left"] - self.crop_values["right"]
            final_height = h - self.crop_values["top"] - self.crop_values["bottom"]
        else:
            final_height, final_width = img.shape[:2]

        porta_x, porta_y = self.current_points[0]
        carina_x, carina_y = self.current_points[1]
        keypoints = [float(porta_x), float(porta_y), 2, float(carina_x), float(carina_y), 2]

        success = self.coco_manager.save_annotation(
            self.current_image_id, keypoints, (final_width, final_height)
        )
        if success:
            logger.success(f"Saved annotation for image {self.current_image_id}")
            self.current_points = []
        return success

    def adjust_crop(self, direction: str, amount: int):
        if direction in self.crop_values:
            old_value = self.crop_values[direction]
            self.crop_values[direction] = max(0, self.crop_values[direction] + amount)

            if old_value != self.crop_values[direction]:
                logger.info(f"Crop {direction}: {self.crop_values[direction]}")
                self._save_crop_info()

    def _save_crop_info(self):
        img = self.image_manager.load_image(self.current_image_id)
        if img is None:
            return

        original_height, original_width = img.shape[:2]
        cropped_width = original_width - self.crop_values["left"] - self.crop_values["right"]
        cropped_height = original_height - self.crop_values["top"] - self.crop_values["bottom"]

        self.coco_manager.save_crop_info(
            self.current_image_id,
            self.crop_values,
            (original_width, original_height),
            (cropped_width, cropped_height),
        )

    def navigate_image(self, direction: int):
        new_id = self.image_manager.navigate(self.current_image_id, direction)
        if new_id != self.current_image_id:
            self.current_image_id = new_id
            self.current_points = []
            self._load_current_crop_info()
            logger.info(f"Image: {self.current_image_id}")

    def jump_to_image(self, target_id: int):
        if target_id in self.image_manager.available_ids:
            self.current_image_id = target_id
            self.current_points = []
            self._load_current_crop_info()
            logger.info(f"Jumped to: {target_id}")
        else:
            logger.warning(f"Image {target_id} not found")

    def get_current_status(self) -> Dict:
        current_idx, total_images = self.image_manager.get_image_position(self.current_image_id)
        return {
            "current_idx": current_idx,
            "total_images": total_images,
            "current_id": self.current_image_id,
            "current_points": len(self.current_points),
            "show_dual": self.show_dual_view,
            "show_points": self.show_points,
            "crop_mode": self.crop_mode,
            "crop_mode_name": self.crop_mode_names[self.crop_mode],
            "crop_values": self.crop_values,
        }

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.config.max_width, self.config.max_height)

        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                self.handle_mouse_click(x, y)

        cv2.setMouseCallback(self.window_name, mouse_callback)
        logger.info("PrecisionCath Final Tool v6.0 - Started")

        input_mode = False
        input_buffer = ""

        while True:
            img = self.image_manager.load_image(self.current_image_id)
            if img is None:
                break

            # Prepare keypoints data
            keypoints_data = {}
            existing_ann = self.coco_manager.get_annotation(self.current_image_id)
            if existing_ann:
                keypoints_data["existing"] = existing_ann

            if self.current_points:
                editing_keypoints = []
                for x, y in self.current_points:
                    editing_keypoints.extend([x, y, 2])
                if len(editing_keypoints) >= 6:
                    keypoints_data["editing"] = editing_keypoints
                elif len(editing_keypoints) >= 3:
                    keypoints_data["editing"] = editing_keypoints + [0, 0, 0]

            # Create display
            if self.show_dual_view:
                display_img, scale, layout_info = self.renderer.create_dual_view(
                    img, self.crop_values, self.crop_mode, keypoints_data, self.show_points
                )
                self.layout_info = layout_info
            else:
                display_img, scale = self.renderer.create_single_view(
                    img, self.crop_values, self.crop_mode, keypoints_data, self.show_points
                )
                self.layout_info = {}

            self.current_scale = scale

            # Create final display
            status = self.get_current_status()
            final_display = self.renderer.create_info_panel(display_img, status)

            if input_mode:
                cv2.putText(
                    final_display,
                    f"Jump to ID: {input_buffer}_",
                    (10, final_display.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )

            cv2.imshow(self.window_name, final_display)

            # Handle keys
            key = cv2.waitKey(1) & 0xFF

            if input_mode:
                if key == 13:  # Enter
                    if input_buffer.isdigit():
                        self.jump_to_image(int(input_buffer))
                    input_mode = False
                    input_buffer = ""
                elif key == 27:  # ESC
                    input_mode = False
                    input_buffer = ""
                elif key == 8:  # Backspace
                    input_buffer = input_buffer[:-1]
                elif 48 <= key <= 57:  # Numbers
                    input_buffer += chr(key)
            else:
                if key == 27:  # ESC
                    break
                elif key == ord("a"):
                    self.navigate_image(-1)
                elif key == ord("d"):
                    self.navigate_image(1)
                elif key == 13:  # Enter
                    self.save_current_annotation()
                elif key == ord("r"):
                    self.current_points = []
                    logger.info("Reset points")
                elif key == ord("s"):
                    self.show_points = not self.show_points
                    logger.info(f"Points: {'ON' if self.show_points else 'OFF'}")
                elif key == ord("w"):
                    self.show_dual_view = not self.show_dual_view
                    self.current_points = []
                    logger.info(f"View: {'Dual' if self.show_dual_view else 'Single'}")
                elif key == ord("q"):
                    input_mode = True
                    input_buffer = ""
                    logger.info("Jump mode")
                elif key == ord("0"):
                    self.crop_mode = (self.crop_mode + 1) % 5
                    if self.crop_mode > 0:
                        self.current_points = []
                    logger.info(f"Crop mode: {self.crop_mode_names[self.crop_mode]}")
                elif key == ord("=") or key == ord("+"):
                    if self.crop_mode > 0:
                        direction = ["", "top", "right", "bottom", "left"][self.crop_mode]
                        self.adjust_crop(direction, 1)
                elif key == ord("-"):
                    if self.crop_mode > 0:
                        direction = ["", "top", "right", "bottom", "left"][self.crop_mode]
                        self.adjust_crop(direction, -1)

        self.image_manager.cleanup()
        cv2.destroyAllWindows()
        logger.success("Tool ended")


# ============================= 主函數 =============================


def main(start_from: Optional[int] = None):
    config = AnnotationConfig()

    if not config.png_folder.exists():
        logger.error(f"PNG folder not found: {config.png_folder}")
        return

    tool = PrecisionCathTool(config, start_from)
    tool.run()


if __name__ == "__main__":
    main(start_from=None)
