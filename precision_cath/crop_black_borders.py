"""
Crop black borders from base PNG images and record crop metadata.
"""

from functools import partial
import json
from pathlib import Path

from loguru import logger
import numpy as np
from PIL import Image
from tqdm.contrib.concurrent import process_map

from precision_cath.config import PROJ_ROOT


def find_content_bbox(image_array: np.ndarray, threshold: int) -> tuple:
    """找到影像內容的邊界框"""
    # 找到非黑色像素的位置
    non_black = image_array > threshold

    # 找到有內容的行和列
    rows = np.any(non_black, axis=1)
    cols = np.any(non_black, axis=0)

    # 找到邊界
    if not np.any(rows) or not np.any(cols):
        # 如果完全是黑色，返回原始尺寸
        return 0, 0, image_array.shape[1], image_array.shape[0]

    row_min, row_max = np.where(rows)[0][[0, -1]]
    col_min, col_max = np.where(cols)[0][[0, -1]]

    return col_min, row_min, col_max + 1, row_max + 1


def process_single_png(file_path: Path, input_dir: Path, output_dir: Path, threshold) -> dict:
    """處理單一PNG檔案，返回圖像資訊"""
    try:
        # 保持檔名結構
        relative_path = file_path.relative_to(input_dir)
        output_file = output_dir / relative_path
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # 讀取PNG
        image = Image.open(file_path).convert("L")
        image_array = np.array(image)
        original_height, original_width = image_array.shape

        # 找到內容邊界
        x_min, y_min, x_max, y_max = find_content_bbox(image_array, threshold)

        # 裁切影像
        if (x_min, y_min, x_max, y_max) != (0, 0, original_width, original_height):
            cropped_image = image.crop((x_min, y_min, x_max, y_max))
            cropped_image.save(str(output_file), "PNG")
        else:
            # 沒有黑邊，直接複製
            image.save(str(output_file), "PNG")

        # 計算裁切後尺寸 - 轉換為Python原生int
        cropped_width = int(x_max - x_min)
        cropped_height = int(y_max - y_min)

        # 從檔名提取image_id
        image_id = int(file_path.stem)

        # 返回完整的COCO image資訊 - 所有數值都轉為Python原生類型
        return {
            "success": True,
            "id": image_id,
            "width": cropped_width,  # 裁切後尺寸 (訓練用)
            "height": cropped_height,
            "file_name": f"{image_id}.png",  # 裁切後檔名 (訓練用)
            # 原始圖片資訊 (映射用) - 轉換為Python原生int
            "original_width": int(original_width),
            "original_height": int(original_height),
            "original_file_name": f"{image_id}.png",
            # 裁切映射資訊 (座標轉換用) - 轉換為Python原生int
            "crop_info": {
                "x_offset": int(x_min),
                "y_offset": int(y_min),
                "cropped_width": cropped_width,
                "cropped_height": cropped_height,
                "was_cropped": (x_min, y_min, x_max, y_max)
                != (0, 0, original_width, original_height),
            },
        }

    except Exception as e:
        logger.error(f"處理失敗 {file_path.name}: {e}")
        return {"success": False, "file": str(file_path), "error": str(e)}


def create_unified_coco(image_infos: list) -> dict:
    """建立統一的COCO格式結構，包含所有資訊"""
    return {
        "info": {
            "description": "PrecisionCath Dataset - Unified COCO with Crop Mapping",
            "version": "1.0",
            "year": 2025,
            "contributor": "PrecisionCath Team",
            "date_created": "2025-09-27",
            "note": "Contains both cropped images info and original mapping data",
        },
        "images": image_infos,
        "annotations": [],  # 等標註工具填入
        "categories": [
            {
                "id": 1,
                "name": "medical_image",
                "supercategory": "medical",
                "keypoints": ["PORTA", "CARINA"],
                "skeleton": [],
                "keypoint_colors": [[255, 0, 0], [0, 255, 0]],
            }
        ],
    }


def main():
    """主函數"""
    # 設定路徑 - 統一的COCO檔案
    input_dir = PROJ_ROOT / "data/interim/png"
    output_dir = PROJ_ROOT / "data/interim/png_crop"
    coco_output = PROJ_ROOT / "data/processed/annotations_coco.json"  # 統一檔案
    threshold = 50

    output_dir.mkdir(exist_ok=True)
    coco_output.parent.mkdir(exist_ok=True)

    # 尋找所有PNG檔案
    png_files = sorted(list(input_dir.glob("*.png")))
    # # png_files[5]
    # print(png_files)
    # return

    if not png_files:
        logger.error(f"在 {input_dir} 中找不到PNG檔案")
        return

    logger.info(f"找到 {len(png_files)} 個PNG檔案")
    logger.info(f"使用threshold={threshold}進行黑邊檢測")

    # 建立部分函數
    process_func = partial(
        process_single_png, input_dir=input_dir, output_dir=output_dir, threshold=threshold
    )

    # 多核心處理
    results = process_map(process_func, png_files, max_workers=6, desc="裁切PNG黑邊")

    # 分離成功和失敗的結果
    successful_results = [r for r in results if r["success"]]
    failed_results = [r for r in results if not r["success"]]

    # 統計結果
    logger.info(f"裁切完成: {len(successful_results)}/{len(png_files)} 成功")

    if failed_results:
        logger.warning(f"失敗檔案: {len(failed_results)} 個")
        for failed in failed_results:
            logger.error(f"  - {failed['file']}: {failed['error']}")

    # 統計裁切情況
    cropped_count = sum(1 for r in successful_results if r["crop_info"]["was_cropped"])
    logger.info(f"實際裁切: {cropped_count} 個檔案")
    logger.info(f"無需裁切: {len(successful_results) - cropped_count} 個檔案")

    # 準備COCO圖片資訊
    image_infos = []
    for result in successful_results:
        # 移除處理狀態，保留COCO需要的所有資訊
        image_info = {
            "id": result["id"],
            "width": result["width"],  # 訓練用
            "height": result["height"],  # 訓練用
            "file_name": result["file_name"],  # 訓練用
            "original_width": result["original_width"],  # 映射用
            "original_height": result["original_height"],  # 映射用
            "original_file_name": result["original_file_name"],  # 映射用
            "crop_info": result["crop_info"],  # 座標轉換用
        }
        image_infos.append(image_info)

    # 按id排序
    image_infos.sort(key=lambda x: x["id"])

    # 建立並保存統一COCO結構
    coco_data = create_unified_coco(image_infos)

    with open(coco_output, "w", encoding="utf-8") as f:
        json.dump(coco_data, f, indent=2, ensure_ascii=False)

    logger.success(f"統一COCO檔案已建立: {coco_output}")
    logger.info(f"包含 {len(image_infos)} 張圖片的完整資訊")
    logger.info("後續標註工具將直接更新此檔案的annotations欄位")


if __name__ == "__main__":
    main()
