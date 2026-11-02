#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2: PrecisionCath Inference with Metrics Calculation
- Perform model inference
- Calculate prediction errors (pixel + mm)
- Calculate vertical distance and its error
- Output predictions_best.json
"""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger
from PIL import Image
import torch
from torchvision.models.detection import retinanet_resnet50_fpn_v2
from torchvision.transforms import ToTensor

from precision_cath.config import INTERIM_DATA_DIR
from precision_cath.spacing import require_pixel_spacing

MODEL_NAME = "best_model.pth"


def find_experiments(experiment_prefix: Optional[str] = None, force: bool = False) -> List[Path]:
    """Find all experiments that need inference"""
    experiments = []
    for exp_dir in Path("experiments").glob("exp_*"):
        if not exp_dir.is_dir():
            continue

        if experiment_prefix and experiment_prefix not in exp_dir.name:
            continue

        # Check if predictions_best.json already exists
        if not force and (exp_dir / "inference" / "predictions_best.json").exists():
            continue

        # Check if model file exists
        model_path = exp_dir / "checkpoints" / MODEL_NAME
        if not model_path.exists():
            continue

        experiments.append(exp_dir)
        print(f"✓ {exp_dir.name}")

    return experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference for PrecisionCath experiments")
    parser.add_argument(
        "--experiment-prefix",
        type=str,
        default=None,
        help="Only run experiments whose directory name contains this prefix",
    )
    parser.add_argument(
        "--coco-path",
        type=Path,
        default=Path("data/interim/annotations_coco.json"),
        help="Path to COCO annotations",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run inference even if predictions_best.json already exists",
    )
    return parser.parse_args()


def load_model(model_path: Path, device: torch.device) -> torch.nn.Module:
    """Load trained model"""
    model = retinanet_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=2)
    checkpoint = torch.load(model_path, map_location=device)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device).eval()
    return model


def load_split_data(exp_dir: Path) -> List[int]:
    """Load test IDs using the saved training configuration or a local split."""
    import yaml

    config_path = exp_dir / "metadata" / "config_used.yaml"
    if not config_path.exists():
        config_path = exp_dir / "configs" / "config_used.yaml"
    if config_path.exists():
        with config_path.open(encoding="utf-8") as f:
            config = yaml.safe_load(f)
        split_path = Path(config["dataset_split_file"])
    else:
        candidates = sorted(exp_dir.glob("*.json"))
        if len(candidates) != 1:
            raise ValueError("Expected exactly one split JSON when training metadata is missing")
        split_path = candidates[0]
    with split_path.open(encoding="utf-8") as f:
        split_data = json.load(f)
    return [int(Path(name).stem) for images in split_data["test"].values() for name in images]


def load_coco_annotations(coco_path: Path) -> Dict[str, Any]:
    """Load COCO format annotations"""
    with open(coco_path, "r") as f:
        coco_data = json.load(f)
    return coco_data


def calculate_error(
    pred_center: Tuple[float, float], gt_center: Tuple[float, float], pixel_spacing: Dict[str, Any]
) -> Dict[str, Dict[str, float]]:
    """
    Calculate prediction error

    Args:
        pred_center: (x, y) Predicted coordinates
        gt_center: (x, y) GT coordinates
        pixel_spacing: dict {"row": float, "col": float}

    Returns:
        dict: {"error_pixels": {...}, "error_mm": {...}}
    """
    pred_x, pred_y = pred_center
    gt_x, gt_y = gt_center

    # Pixel error
    error_x_px = abs(pred_x - gt_x)
    error_y_px = abs(pred_y - gt_y)
    error_euclidean_px = math.sqrt(error_x_px**2 + error_y_px**2)

    # Millimeter error
    # Note: row spacing is y-axis spacing, col spacing is x-axis spacing usually?
    # Original code: x * col, y * row.
    error_x_mm = error_x_px * pixel_spacing["col"]
    error_y_mm = error_y_px * pixel_spacing["row"]
    error_euclidean_mm = math.sqrt(error_x_mm**2 + error_y_mm**2)

    return {
        "error_pixels": {
            "x": round(error_x_px, 2),
            "y": round(error_y_px, 2),
            "euclidean": round(error_euclidean_px, 2),
        },
        "error_mm": {
            "x": round(error_x_mm, 2),
            "y": round(error_y_mm, 2),
            "euclidean": round(error_euclidean_mm, 2),
        },
    }


def calculate_vertical_distance_metrics(
    pred_dict: Dict[str, Any], gt_dict: Dict[str, Any], pixel_spacing: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """
    Calculate vertical distance and its error

    Args:
        pred_dict: {"CARINA": {...}, "PORTA": {...}}
        gt_dict: {"CARINA": {...}, "PORTA": {...}}
        pixel_spacing: dict {"row": float, "col": float}

    Returns:
        dict: vertical_distance metrics or None
    """
    # Check if both points exist
    if "CARINA" not in pred_dict or "PORTA" not in pred_dict:
        return None
    if "CARINA" not in gt_dict or "PORTA" not in gt_dict:
        return None

    # Predicted vertical distance
    pred_carina_y = pred_dict["CARINA"]["center"][1]
    pred_porta_y = pred_dict["PORTA"]["center"][1]
    pred_distance_px = abs(pred_porta_y - pred_carina_y)
    pred_distance_cm = (pred_distance_px * pixel_spacing["row"]) / 10.0

    # GT vertical distance
    gt_carina_y = gt_dict["CARINA"]["center"][1]
    gt_porta_y = gt_dict["PORTA"]["center"][1]
    gt_distance_px = abs(gt_porta_y - gt_carina_y)
    gt_distance_cm = (gt_distance_px * pixel_spacing["row"]) / 10.0

    # Error
    error_px = abs(pred_distance_px - gt_distance_px)
    error_cm = abs(pred_distance_cm - gt_distance_cm)

    return {
        "predicted": {"pixels": round(pred_distance_px, 2), "cm": round(pred_distance_cm, 2)},
        "ground_truth": {"pixels": round(gt_distance_px, 2), "cm": round(gt_distance_cm, 2)},
        "error": {"pixels": round(error_px, 2), "cm": round(error_cm, 2)},
    }


def load_test_data(exp_dir: Path, coco_path: Path) -> Dict[Path, Any]:
    """Load test data"""
    test_image_ids = load_split_data(exp_dir)
    print(f"Found {len(test_image_ids)} test images")
    image_folder = INTERIM_DATA_DIR / "png_crop"
    coordinate_space = "cropped"
    config_path = exp_dir / "metadata" / "config_used.yaml"
    if not config_path.exists():
        config_path = exp_dir / "configs" / "config_used.yaml"
    if config_path.exists():
        import yaml

        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        image_folder = Path(config.get("image_folder", image_folder))
        coordinate_space = str(config.get("coordinate_space", "cropped"))

    coco_data = load_coco_annotations(coco_path)

    # Create lookup dict
    images_dict = {img["id"]: img for img in coco_data["images"]}
    annotations_dict = {}
    for ann in coco_data["annotations"]:
        img_id = ann["image_id"]
        if img_id not in annotations_dict:
            annotations_dict[img_id] = []
        annotations_dict[img_id].append(ann)

    # Prepare test data
    image_data = {}
    for test_img_id in test_image_ids:
        if test_img_id not in images_dict:
            logger.warning(f"Test image {test_img_id} not found in COCO")
            continue

        img_info = images_dict[test_img_id]
        img_path = image_folder / img_info["file_name"]

        if test_img_id not in annotations_dict:
            logger.warning(f"No annotations for test image {test_img_id}")
            continue

        # Get pixel_spacing
        pixel_spacing = require_pixel_spacing(img_info.get("pixel_spacing"), test_img_id)

        image_data[img_path] = {
            "ground_truth": {},
            "image_id": test_img_id,
            "pixel_spacing": pixel_spacing,
        }

        # Process annotations in the same coordinate space used for training.
        for ann in annotations_dict[test_img_id]:
            keypoints = (
                ann.get("keypoints_original", ann["keypoints"])
                if coordinate_space == "original"
                else ann["keypoints"]
            )

            if len(keypoints) >= 6:
                # PORTA (1st keypoint)
                porta_x, porta_y = keypoints[0], keypoints[1]
                porta_bbox = [
                    int(porta_x - 100),
                    int(porta_y - 100),
                    int(porta_x + 100),
                    int(porta_y + 100),
                ]

                # CARINA (2nd keypoint)
                carina_x, carina_y = keypoints[3], keypoints[4]
                carina_bbox = [
                    int(carina_x - 100),
                    int(carina_y - 100),
                    int(carina_x + 100),
                    int(carina_y + 100),
                ]

                image_data[img_path]["ground_truth"] = {
                    "CARINA": {"bbox": carina_bbox, "center": (float(carina_x), float(carina_y))},
                    "PORTA": {"bbox": porta_bbox, "center": (float(porta_x), float(porta_y))},
                }

    return image_data


def apply_top1_predictions(predictions: Dict[str, torch.Tensor]) -> Dict[int, Dict[str, Any]]:
    """Keep only the highest confidence prediction for each class"""
    result = {}

    if len(predictions["scores"]) == 0:
        return result

    # For each class (CARINA=0, PORTA=1)
    for class_id in [0, 1]:
        mask = predictions["labels"] == class_id
        if torch.any(mask):
            scores = predictions["scores"][mask]
            boxes = predictions["boxes"][mask]

            best_idx = torch.argmax(scores)
            best_box = boxes[best_idx].tolist()

            result[class_id] = {
                "bbox": best_box,
                "center": ((best_box[0] + best_box[2]) / 2, (best_box[1] + best_box[3]) / 2),
                "confidence": scores[best_idx].item(),
            }

    return result


def run_inference(exp_dir: Path, coco_path: Path):
    """Run inference and calculate metrics"""
    print(f"\n{'=' * 60}")
    print(f"Experiment: {exp_dir.name}")
    print(f"{'=' * 60}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model_path = exp_dir / "checkpoints" / MODEL_NAME
    model = load_model(model_path, device)

    # Load test data
    image_data = load_test_data(exp_dir, coco_path)

    # Run inference
    results = []
    transform = ToTensor()

    with torch.no_grad():
        for img_path, data in image_data.items():
            if not img_path.exists():
                logger.warning(f"Image not found {img_path}")
                continue

            image = Image.open(img_path).convert("RGB")
            image_tensor = transform(image).unsqueeze(0).to(device)

            outputs = model(image_tensor)[0]

            # Top-1 predictions
            predictions = apply_top1_predictions(
                {
                    "boxes": outputs["boxes"].cpu(),
                    "scores": outputs["scores"].cpu(),
                    "labels": outputs["labels"].cpu(),
                }
            )

            pred_dict = {}
            for class_id, pred in predictions.items():
                class_name = "CARINA" if class_id == 0 else "PORTA"
                pred_dict[class_name] = {
                    "bbox": pred["bbox"],
                    "center": pred["center"],
                    "confidence": pred["confidence"],
                }

            # Calculate metrics
            metrics = {}
            pixel_spacing = data["pixel_spacing"]
            gt_dict = data["ground_truth"]

            # Error for each point
            for class_name in ["CARINA", "PORTA"]:
                if class_name in pred_dict and class_name in gt_dict:
                    error = calculate_error(
                        pred_dict[class_name]["center"],
                        gt_dict[class_name]["center"],
                        pixel_spacing,
                    )
                    metrics[class_name] = error

            # Vertical distance error
            vertical_distance = calculate_vertical_distance_metrics(
                pred_dict, gt_dict, pixel_spacing
            )
            if vertical_distance is not None:
                metrics["vertical_distance"] = vertical_distance

            # Save result
            result_item = {
                "image_id": data["image_id"],
                "image_path": str(img_path),
                "predictions": pred_dict,
                "ground_truth": gt_dict,
                "pixel_spacing": pixel_spacing,
                "metrics": metrics,
            }

            results.append(result_item)

    # Save JSON
    output_dir = exp_dir / "inference"
    output_dir.mkdir(exist_ok=True)

    json_data = {
        "metadata": {
            "model_path": str(model_path),
            "coco_annotations": str(coco_path),
            "inference_time": datetime.now().isoformat(),
            "total_images": len(results),
            "class_mapping": {"0": "CARINA", "1": "PORTA"},
        },
        "results": results,
    }

    with open(output_dir / "predictions_best.json", "w") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    print(f"✓ {exp_dir.name}: {len(results)} images processed")


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("Step 2: PrecisionCath Inference with Metrics")
    print("=" * 60)

    experiments = find_experiments(args.experiment_prefix, force=args.force)

    if not experiments:
        print("\n✓ All experiments have completed inference")
        return

    print(f"\nFound {len(experiments)} experiments to run inference")

    coco_path = args.coco_path
    if not coco_path.exists():
        print(f"\n❌ COCO annotations file not found: {coco_path}")
        raise SystemExit(1)

    failures = 0
    for exp_dir in experiments:
        try:
            run_inference(exp_dir, coco_path)
        except Exception as e:
            failures += 1
            print(f"❌ {exp_dir.name} Failed: {e}")
            logger.exception(e)

    if failures:
        raise SystemExit(1)
    print("\n" + "=" * 60)
    print("✅ Inference Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
