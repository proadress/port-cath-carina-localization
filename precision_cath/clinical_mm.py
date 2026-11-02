from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader


def calculate_center_points(boxes: torch.Tensor) -> torch.Tensor:
    return torch.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], dim=1)


def filter_by_class(
    boxes: torch.Tensor, labels: torch.Tensor, class_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = labels == class_id
    return boxes[mask], mask


def compute_clinical_accuracy_mm(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    pred_labels: torch.Tensor,
    target_labels: torch.Tensor,
    pixel_spacing_row: float,
    pixel_spacing_col: float,
    mm_threshold: float,
    class_id: int = 1,
) -> Dict[str, Any]:
    pred_class_boxes, pred_mask = filter_by_class(pred_boxes, pred_labels, class_id)
    target_class_boxes, target_mask = filter_by_class(target_boxes, target_labels, class_id)

    if not torch.any(pred_mask) or not torch.any(target_mask):
        return {
            "accuracy": 0.0,
            "mean_distance_error_mm": float("inf"),
            "distance_mm": float("inf"),
            "matched": False,
        }

    pred_centers = calculate_center_points(pred_class_boxes)
    target_centers = calculate_center_points(target_class_boxes)
    distances = torch.cdist(pred_centers, target_centers, p=2)
    min_index = int(torch.argmin(distances[:, 0]).item())
    pred_center = pred_centers[min_index]
    target_center = target_centers[0]

    error_x_mm = abs(pred_center[0].item() - target_center[0].item()) * pixel_spacing_col
    error_y_mm = abs(pred_center[1].item() - target_center[1].item()) * pixel_spacing_row
    error_euclidean_mm = float(np.sqrt(error_x_mm**2 + error_y_mm**2))

    return {
        "accuracy": float(error_euclidean_mm <= mm_threshold),
        "mean_distance_error_mm": error_euclidean_mm,
        "distance_mm": error_euclidean_mm,
        "matched": True,
    }


def safe_mean(values: List[float], empty_value: float = 0.0) -> float:
    valid_values = [v for v in values if v != float("inf") and not np.isnan(v)]
    return float(np.mean(valid_values)) if valid_values else empty_value


def aggregate_clinical_metrics(
    all_clinical_metrics: Dict[str, List[float]],
) -> Dict[str, Any]:
    both_score = safe_mean(all_clinical_metrics["both_5mm_5p8mm"])
    porta_mean_mm = safe_mean(all_clinical_metrics["porta_distances_mm"], float("nan"))
    carina_mean_mm = safe_mean(all_clinical_metrics["carina_distances_mm"], float("nan"))
    # Preserve the historical checkpoint-selection score when no detection exists.
    selection_error = sum(0.0 if np.isnan(v) else v for v in (porta_mean_mm, carina_mean_mm))
    return {
        "porta_accuracy_5mm": safe_mean(all_clinical_metrics["porta_5mm"]),
        "carina_accuracy_5p8mm": safe_mean(all_clinical_metrics["carina_5p8mm"]),
        "both_accuracy_5mm_5p8mm": both_score,
        "porta_mean_distance_error_mm": porta_mean_mm,
        "carina_mean_distance_error_mm": carina_mean_mm,
        "combined_mean_error_mm": porta_mean_mm + carina_mean_mm,
        "selection_score": both_score - 1e-4 * selection_error,
    }


def evaluate_model_with_clinical_metrics(
    model: torch.nn.Module, dataloader: DataLoader, device: torch.device
) -> Dict[str, Any]:
    model.eval()
    all_clinical_metrics = {
        "porta_5mm": [],
        "carina_5p8mm": [],
        "both_5mm_5p8mm": [],
        "porta_distances_mm": [],
        "carina_distances_mm": [],
    }

    with torch.no_grad():
        for images, targets in dataloader:
            images = [img.to(device) for img in images]
            predictions = model(images)

            for i, pred in enumerate(predictions):
                valid_idx = pred["scores"] > 0.3
                pred_filtered = {
                    "boxes": pred["boxes"][valid_idx].cpu(),
                    "labels": pred["labels"][valid_idx].cpu(),
                }

                target = {
                    "boxes": targets[i]["boxes"].cpu(),
                    "labels": targets[i]["labels"].cpu(),
                }
                pixel_spacing_row = float(
                    targets[i].get("pixel_spacing_row", torch.tensor(2.0)).item()
                )
                pixel_spacing_col = float(
                    targets[i].get("pixel_spacing_col", torch.tensor(2.0)).item()
                )
                porta_5mm = compute_clinical_accuracy_mm(
                    pred_filtered["boxes"],
                    target["boxes"],
                    pred_filtered["labels"],
                    target["labels"],
                    pixel_spacing_row=pixel_spacing_row,
                    pixel_spacing_col=pixel_spacing_col,
                    mm_threshold=5.0,
                    class_id=1,
                )
                carina_5p8mm = compute_clinical_accuracy_mm(
                    pred_filtered["boxes"],
                    target["boxes"],
                    pred_filtered["labels"],
                    target["labels"],
                    pixel_spacing_row=pixel_spacing_row,
                    pixel_spacing_col=pixel_spacing_col,
                    mm_threshold=5.8,
                    class_id=0,
                )

                all_clinical_metrics["porta_5mm"].append(porta_5mm["accuracy"])
                all_clinical_metrics["carina_5p8mm"].append(carina_5p8mm["accuracy"])
                all_clinical_metrics["porta_distances_mm"].append(
                    porta_5mm["mean_distance_error_mm"]
                )
                all_clinical_metrics["carina_distances_mm"].append(
                    carina_5p8mm["mean_distance_error_mm"]
                )
                all_clinical_metrics["both_5mm_5p8mm"].append(
                    float(porta_5mm["accuracy"] == 1.0 and carina_5p8mm["accuracy"] == 1.0)
                )

    return aggregate_clinical_metrics(all_clinical_metrics)


def update_clinical_summary(
    current_summary: Dict[str, Any], metrics: Dict[str, Any], epoch_number: int
) -> Dict[str, Any]:
    summary = dict(current_summary)

    if not summary or metrics["both_accuracy_5mm_5p8mm"] > summary["best_both_accuracy_5mm_5p8mm"]:
        summary["best_both_accuracy_5mm_5p8mm"] = float(metrics["both_accuracy_5mm_5p8mm"])
        summary["best_both_epoch"] = epoch_number

    summary["best_porta_accuracy_5mm"] = max(
        float(metrics["porta_accuracy_5mm"]),
        float(summary.get("best_porta_accuracy_5mm", 0.0)),
    )
    summary["best_carina_accuracy_5p8mm"] = max(
        float(metrics["carina_accuracy_5p8mm"]),
        float(summary.get("best_carina_accuracy_5p8mm", 0.0)),
    )
    summary["best_porta_mean_error_mm"] = min(
        float(metrics["porta_mean_distance_error_mm"]),
        float(summary.get("best_porta_mean_error_mm", float("inf"))),
    )
    summary["best_carina_mean_error_mm"] = min(
        float(metrics["carina_mean_distance_error_mm"]),
        float(summary.get("best_carina_mean_error_mm", float("inf"))),
    )

    return summary


def build_final_epoch_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    return {
        "both_accuracy_5mm_5p8mm": float(metrics["both_accuracy_5mm_5p8mm"]),
        "porta_accuracy_5mm": float(metrics["porta_accuracy_5mm"]),
        "carina_accuracy_5p8mm": float(metrics["carina_accuracy_5p8mm"]),
        "porta_mean_error_mm": float(metrics["porta_mean_distance_error_mm"]),
        "carina_mean_error_mm": float(metrics["carina_mean_distance_error_mm"]),
    }
