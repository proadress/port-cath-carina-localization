"""
update_coco_workspace.py
更新COCO工作區：智慧合併現有資料和新DICOM資料
保留已有的裁切設定和標註，只初始化新檔案
"""

from functools import partial
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from loguru import logger
import numpy as np
from PIL import Image
import pydicom
from tqdm.contrib.concurrent import process_map

from precision_cath.config import PROJ_ROOT


def load_existing_coco(coco_file: Path) -> Dict[str, Any] | None:
    """載入現有COCO檔案"""
    if coco_file.exists():
        try:
            with open(coco_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"載入現有COCO失敗: {e}")
            return None
    return None


def convert_old_crop_to_trbl(crop_info: Dict, original_width: int, original_height: int) -> Dict:
    """將舊格式的crop_info轉換為TRBL格式"""
    if "top" in crop_info:
        # 已經是TRBL格式
        return crop_info

    # 舊格式轉換
    x_offset = crop_info.get("x_offset", 0)
    y_offset = crop_info.get("y_offset", 0)
    cropped_width = crop_info.get("cropped_width", original_width)
    cropped_height = crop_info.get("cropped_height", original_height)
    was_cropped = crop_info.get("was_cropped", False)

    # 計算TRBL值
    top = y_offset
    left = x_offset
    bottom = original_height - y_offset - cropped_height
    right = original_width - x_offset - cropped_width

    return {
        "top": max(0, top),
        "right": max(0, right),
        "bottom": max(0, bottom),
        "left": max(0, left),
        "was_cropped": was_cropped,
    }


def extract_dicom_metadata(ds: pydicom.Dataset) -> dict:
    """從已讀取的DICOM Dataset提取非識別性元資料"""
    metadata = {
        "pixel_spacing": None,
        "slice_thickness": None,
        "modality": getattr(ds, "Modality", None),
        "is_multiframe": False,
    }

    # 檢查是否為多幀DICOM
    pixel_array = ds.pixel_array
    if len(pixel_array.shape) > 2:
        metadata["is_multiframe"] = True

    # 提取PixelSpacing - 多種可能的位置
    pixel_spacing = None

    # 方法1: 直接從根層級取得
    if hasattr(ds, "PixelSpacing") and ds.PixelSpacing:
        pixel_spacing = [float(x) for x in ds.PixelSpacing]

    # 方法2: 從SharedFunctionalGroupsSequence取得
    elif hasattr(ds, "SharedFunctionalGroupsSequence") and ds.SharedFunctionalGroupsSequence:
        try:
            shared_groups = ds.SharedFunctionalGroupsSequence[0]
            if hasattr(shared_groups, "PixelMeasuresSequence"):
                pixel_measures = shared_groups.PixelMeasuresSequence[0]
                if hasattr(pixel_measures, "PixelSpacing"):
                    pixel_spacing = [float(x) for x in pixel_measures.PixelSpacing]
        except (IndexError, AttributeError):
            pass

    # 方法3: 從PerFrameFunctionalGroupsSequence的第一幀取得
    elif hasattr(ds, "PerFrameFunctionalGroupsSequence") and ds.PerFrameFunctionalGroupsSequence:
        try:
            first_frame = ds.PerFrameFunctionalGroupsSequence[0]
            if hasattr(first_frame, "PixelMeasuresSequence"):
                pixel_measures = first_frame.PixelMeasuresSequence[0]
                if hasattr(pixel_measures, "PixelSpacing"):
                    pixel_spacing = [float(x) for x in pixel_measures.PixelSpacing]
        except (IndexError, AttributeError):
            pass

    # 方法4: 檢查ImagerPixelSpacing
    elif hasattr(ds, "ImagerPixelSpacing") and ds.ImagerPixelSpacing:
        pixel_spacing = [float(x) for x in ds.ImagerPixelSpacing]

    metadata["pixel_spacing"] = pixel_spacing

    # 提取SliceThickness
    if hasattr(ds, "SliceThickness"):
        metadata["slice_thickness"] = float(ds.SliceThickness)

    return metadata


def process_single_dicom_with_metadata(
    file_path: Path, input_dir: Path, output_dir: Path
) -> Optional[Tuple[int, int, int, Dict]]:
    """處理單一DICOM檔案，轉PNG並提取元資料"""
    try:
        file_id = int(file_path.stem)
        relative_path = file_path.relative_to(input_dir)
        output_file = output_dir / relative_path.with_suffix(".png")
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # 讀取DICOM
        ds = pydicom.dcmread(str(file_path))
        dicom_metadata = extract_dicom_metadata(ds)

        # 取得像素陣列
        pixel_array = ds.pixel_array
        if len(pixel_array.shape) > 2:
            pixel_array = pixel_array[0]

        # 轉換處理
        pixel_array = pixel_array.astype(np.float64)

        if hasattr(ds, "RescaleSlope") and hasattr(ds, "RescaleIntercept"):
            slope = float(ds.RescaleSlope)
            intercept = float(ds.RescaleIntercept)
            pixel_array = pixel_array * slope + intercept

        # 正規化
        pixel_min, pixel_max = pixel_array.min(), pixel_array.max()
        if pixel_max > pixel_min:
            pixel_array = (pixel_array - pixel_min) / (pixel_max - pixel_min) * 255
        else:
            pixel_array = np.zeros_like(pixel_array)

        pixel_array = pixel_array.astype(np.uint8)
        height, width = pixel_array.shape

        image = Image.fromarray(pixel_array, mode="L")
        image.save(str(output_file), "PNG")

        return file_id, width, height, dicom_metadata

    except Exception as e:
        logger.error(f"處理失敗 {file_path.name}: {e}")
        return None


def update_coco_workspace(
    dicom_folder: Path,
    png_folder: Path,
    coco_file: Path,
    exclude_images: set[int] | None = None,
    max_workers: int = 4,
):
    """
    更新COCO工作區 - 智慧合併現有資料
    """

    exclude_images = exclude_images or set()

    logger.info("開始更新COCO工作區...")

    # 載入現有COCO資料
    existing_coco = load_existing_coco(coco_file)

    if existing_coco:
        logger.info(
            f"載入現有COCO: {len(existing_coco.get('images', []))} 張圖片, {len(existing_coco.get('annotations', []))} 個標註"
        )

        # 建立現有圖片ID集合
        existing_image_ids = {img["id"] for img in existing_coco.get("images", [])}
        existing_annotation_ids = {ann["image_id"] for ann in existing_coco.get("annotations", [])}

        logger.info(f"現有圖片ID: {len(existing_image_ids)} 個")
        logger.info(f"已標註圖片: {len(existing_annotation_ids)} 個")
    else:
        logger.info("沒有現有COCO檔案，將建立新的")
        existing_coco = None
        existing_image_ids = set()
        existing_annotation_ids = set()

    # 掃描DICOM檔案
    png_folder.mkdir(parents=True, exist_ok=True)

    all_dicom_files = []
    for pattern in ["*.dcm", "*.dicom"]:
        all_dicom_files.extend(dicom_folder.glob(pattern))

    if not all_dicom_files:
        logger.error(f"在 {dicom_folder} 中找不到DICOM檔案")
        return

    # 過濾檔案
    dicom_files = []
    excluded_files = []
    existing_files = []

    for file_path in all_dicom_files:
        try:
            file_id = int(file_path.stem)

            if file_id in exclude_images:
                excluded_files.append(file_path)
            elif file_id in existing_image_ids:
                existing_files.append(file_path)
            else:
                dicom_files.append(file_path)
        except ValueError:
            excluded_files.append(file_path)

    logger.info(f"總DICOM檔案: {len(all_dicom_files)}")
    logger.info(f"排除檔案: {len(excluded_files)}")
    logger.info(f"已存在圖片: {len(existing_files)}")
    logger.info(f"需要新處理: {len(dicom_files)}")

    # 處理新檔案
    new_results = []
    if dicom_files:
        logger.info("處理新的DICOM檔案...")
        process_func = partial(
            process_single_dicom_with_metadata, input_dir=dicom_folder, output_dir=png_folder
        )

        results = process_map(
            process_func, dicom_files, max_workers=max_workers, desc="處理新DICOM"
        )

        new_results = [r for r in results if r is not None]
        logger.info(f"新處理成功: {len(new_results)} 張")
    else:
        logger.info("沒有新檔案需要處理")

    # 建立或更新COCO結構
    if existing_coco:
        # 更新現有COCO
        coco_data = existing_coco.copy()
        coco_data["info"]["note"] = "Updated workspace with new files"
        coco_data["info"]["version"] = "5.1"

        existing_images = {img["id"]: img for img in coco_data.get("images", [])}
    else:
        # 建立新COCO
        coco_data = {
            "info": {
                "description": "PrecisionCath Dataset - Updated Workspace",
                "version": "5.1",
                "year": 2025,
                "contributor": "PrecisionCath Team",
                "date_created": "2025-09-27",
                "note": "Smart incremental update preserving existing crop and annotation data",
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
        existing_images = {}

    # 處理現有圖片（更新DICOM元資料，保留裁切和標註）
    updated_existing = 0
    for file_path in existing_files:
        try:
            file_id = int(file_path.stem)
            existing_img = existing_images.get(file_id)

            if existing_img:
                # 只更新DICOM元資料，保留其他所有資訊
                ds = pydicom.dcmread(str(file_path))
                new_metadata = extract_dicom_metadata(ds)

                existing_img["dicom_metadata"] = new_metadata

                # 確保crop格式是TRBL
                if "crop" in existing_img:
                    original_width = existing_img.get("original_width", existing_img["width"])
                    original_height = existing_img.get("original_height", existing_img["height"])
                    existing_img["crop"] = convert_old_crop_to_trbl(
                        existing_img["crop"], original_width, original_height
                    )

                updated_existing += 1

        except Exception as e:
            logger.error(f"更新現有圖片失敗 {file_path.name}: {e}")

    if updated_existing > 0:
        logger.info(f"更新現有圖片的DICOM元資料: {updated_existing} 張")

    # 添加新圖片
    new_images = []
    for file_id, width, height, dicom_metadata in new_results:
        image_info = {
            "id": file_id,
            "width": width,
            "height": height,
            "file_name": f"{file_id}.png",
            "original_width": width,
            "original_height": height,
            # 新圖片：初始裁切設定
            "crop": {"top": 0, "right": 0, "bottom": 0, "left": 0, "was_cropped": False},
            "dicom_metadata": dicom_metadata,
            "annotation_status": "pending",
        }

        new_images.append(image_info)

    # 合併所有圖片資料
    all_images = list(existing_images.values()) + new_images
    all_images.sort(key=lambda x: x["id"])
    coco_data["images"] = all_images

    # 保存更新的COCO檔案
    coco_file.parent.mkdir(parents=True, exist_ok=True)
    with open(coco_file, "w", encoding="utf-8") as f:
        json.dump(coco_data, f, indent=2, ensure_ascii=False)

    # 統計報告
    logger.success("COCO工作區更新完成！")
    logger.info(f"COCO檔案: {coco_file}")
    logger.info(f"總圖片數量: {len(all_images)}")
    logger.info(f"新增圖片: {len(new_images)}")
    logger.info(f"現有圖片: {len(existing_images)}")
    logger.info(f"總標註數量: {len(coco_data.get('annotations', []))}")


def main():
    """主函數"""
    # 設定路徑
    dicom_folder = PROJ_ROOT / "data/raw/dcm"
    png_folder = PROJ_ROOT / "data/interim/png"
    coco_file = PROJ_ROOT / "data/interim/annotations_coco.json"

    # 排除檔案
    EXCLUDE_IMAGES = {235, 255, 294, 313, 415}

    logger.info("PrecisionCath COCO工作區智慧更新")
    logger.info("功能：保留現有裁切和標註，只處理新檔案")

    if not dicom_folder.exists():
        logger.error(f"DICOM資料夾不存在: {dicom_folder}")
        return

    update_coco_workspace(
        dicom_folder=dicom_folder,
        png_folder=png_folder,
        coco_file=coco_file,
        exclude_images=EXCLUDE_IMAGES,
        max_workers=4,
    )


if __name__ == "__main__":
    main()
