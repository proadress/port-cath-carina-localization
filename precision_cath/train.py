#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
=============================================================================
🏥 PrecisionCath - Automated Port-A Catheter and Carina Detection System
=============================================================================
📊 Version: 3.0-Improved
👥 Author: PrecisionCath Team
📅 Date: 2025-09-22
🎯 Improved Version: Retains all functionality, refactors code structure, improves maintainability.
⚡ Features: Concise, direct, fully functional.
"""

import argparse
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple, cast

from loguru import logger
from PIL import Image, ImageEnhance
from PIL.ImageOps import mirror
import pytz
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.models.detection import (
    RetinaNet_ResNet50_FPN_V2_Weights,
    retinanet_resnet50_fpn_v2,
)
from torchvision.transforms import ToTensor
from tqdm import tqdm
import yaml

from precision_cath.clinical_mm import (
    build_final_epoch_metrics,
    evaluate_model_with_clinical_metrics,
    update_clinical_summary,
)
from precision_cath.spacing import require_pixel_spacing

# Configure Timezone
TIMEZONE = pytz.timezone("Asia/Taipei")

DEFAULT_CONFIG: Dict[str, Any] = {
    "experiment_name": "final_default",
    "epochs": 20,
    "early_stopping_patience": 5,
    "batch_size": 2,
    "learning_rate": 5.0e-05,
    "weight_decay": 5.0e-04,
    "grad_accumulation_steps": 1,
    "dataset_split_file": "data/interim/split_json/pilot_fixedtest/pilot_fixedtest_k1_fold1.json",
    "coco_file": "data/interim/annotations_coco.json",
    "image_folder": "data/interim/png_crop",
    "coordinate_space": "cropped",
    "box_size": [100, 100],
    "flip_prob": 0.5,
    "rotation_deg": 0.0,
    "brightness_jitter": 0.0,
    "lr_factor": 0.5,
    "lr_patience": 3,
    "min_lr": 1.0e-07,
    "save": True,
}

# =============================================================================
# 📂 Data Loading Module
# =============================================================================


def load_dataset_from_split_json(
    split_file: Path,
    coco_file: Path,
    box_size: Tuple[int, int] = (200, 200),
    image_folder: Path = Path("data/interim/png_crop"),
    coordinate_space: str = "cropped",
) -> Dict[str, Dict[str, Any]]:
    """
    Load dataset using split JSON and COCO annotations with crop support.
    """

    # Load split file
    with open(split_file, "r") as f:
        split_data = json.load(f)

    # Load COCO file
    with open(coco_file, "r") as f:
        coco_data = json.load(f)

    image_info_dict = {img["id"]: img for img in coco_data.get("images", [])}

    # Create annotations dictionary
    ann_dict = {}
    for ann in coco_data.get("annotations", []):
        image_id = ann["image_id"]
        if image_id not in ann_dict:
            ann_dict[image_id] = []
        ann_dict[image_id].append(ann)

    # Process splits
    dataset_splits = {}
    for split_name in ["train", "val", "test"]:
        files = []
        for cluster, file_list in split_data[split_name].items():
            files.extend(file_list)
        dataset_splits[split_name] = files

    result = {}
    for split_name, image_files in dataset_splits.items():
        image_data = {}

        for image_file in image_files:
            image_id = int(image_file.split(".")[0])

            # Check if annotation exists
            if image_id not in ann_dict:
                continue

            # Get crop info
            # crop_info = image_info_dict.get(image_id, {}).get("crop", {})
            # use_cropped = crop_info.get("was_cropped", False)
            img_path = image_folder / image_file
            img_info = image_info_dict.get(image_id, {})
            pixel_spacing = require_pixel_spacing(img_info.get("pixel_spacing"), image_id)

            boxes = []
            labels = []
            keypoints_centers: List[Tuple[float, float]] = []

            # Process keypoints (COCO format)
            for ann in ann_dict[image_id]:
                keypoints = (
                    ann.get("keypoints_original", ann["keypoints"])
                    if coordinate_space == "original"
                    else ann["keypoints"]
                )
                if len(keypoints) >= 6:
                    # PORTA (keypoints[0:3])
                    porta_x, porta_y = keypoints[0], keypoints[1]
                    half_w, half_h = box_size[0] // 2, box_size[1] // 2
                    box = [
                        max(0, porta_x - half_w),
                        max(0, porta_y - half_h),
                        porta_x + half_w,
                        porta_y + half_h,
                    ]
                    boxes.append([int(x) for x in box])
                    labels.append(1)  # PORTA class
                    keypoints_centers.append((float(porta_x), float(porta_y)))

                    # CARINA (keypoints[3:6])
                    carina_x, carina_y = keypoints[3], keypoints[4]
                    box = [
                        max(0, carina_x - half_w),
                        max(0, carina_y - half_h),
                        carina_x + half_w,
                        carina_y + half_h,
                    ]
                    boxes.append([int(x) for x in box])
                    labels.append(0)  # CARINA class
                    keypoints_centers.append((float(carina_x), float(carina_y)))

            if boxes:
                image_data[str(img_path)] = {
                    "boxes": boxes,
                    "labels": labels,
                    "keypoints": keypoints_centers,
                    "box_size": box_size,
                    "image_id": image_id,
                    "pixel_spacing": pixel_spacing,
                }

        result[split_name] = {
            "image_data": image_data,
            "image_paths": list(image_data.keys()),
        }

        logger.success(f"{split_name.capitalize()}: {len(image_data)} images processed")

    return result


def _rotate_point(x: float, y: float, w: int, h: int, angle_deg: float) -> Tuple[float, float]:
    angle_rad = math.radians(angle_deg)
    cx, cy = w / 2.0, h / 2.0
    tx, ty = x - cx, y - cy
    rx = tx * math.cos(angle_rad) - ty * math.sin(angle_rad)
    ry = tx * math.sin(angle_rad) + ty * math.cos(angle_rad)
    return rx + cx, ry + cy


def _apply_augmentations(
    image: Image.Image,
    keypoints: List[Tuple[float, float]],
    rng: random.Random,
    flip_prob: float = 0.0,
    rotation_deg: float = 0.0,
    brightness_jitter: float = 0.0,
) -> Tuple[Image.Image, List[Tuple[float, float]]]:
    w, h = image.size
    pts = list(keypoints)
    if flip_prob > 0 and rng.random() < flip_prob:
        image = mirror(image)
        pts = [(w - x, y) for x, y in pts]
    if rotation_deg > 0:
        angle = rng.uniform(-rotation_deg, rotation_deg)
        image = image.rotate(angle, resample=Image.Resampling.BILINEAR)
        pts = [_rotate_point(x, y, w, h, angle) for x, y in pts]
    if brightness_jitter > 0:
        factor = rng.uniform(max(0.0, 1.0 - brightness_jitter), 1.0 + brightness_jitter)
        image = ImageEnhance.Brightness(image).enhance(factor)
    return image, pts


def load_single_sample(
    image_path: str, image_data: Dict[str, Any]
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Load a single sample."""
    transform = ToTensor()

    # Raise error directly if file not found, no complex handling
    image = Image.open(image_path).convert("RGB")
    image = transform(image)

    boxes = torch.tensor(image_data[image_path]["boxes"], dtype=torch.float32)
    labels = torch.tensor(image_data[image_path]["labels"], dtype=torch.int64)
    pixel_spacing = image_data[image_path].get("pixel_spacing", {})
    target = {
        "boxes": boxes,
        "labels": labels,
        "image_id": torch.tensor(image_data[image_path].get("image_id", -1), dtype=torch.int64),
        "pixel_spacing_row": torch.tensor(
            float(pixel_spacing.get("row", 2.0)), dtype=torch.float32
        ),
        "pixel_spacing_col": torch.tensor(
            float(pixel_spacing.get("col", 2.0)), dtype=torch.float32
        ),
    }

    return image, target


class PrecisionCathDataset(torch.utils.data.Dataset):
    """🏥 PrecisionCath Dataset Class"""

    def __init__(
        self,
        dataset_info: Dict[str, Any],
        training: bool = False,
        aug_config: Optional[Dict[str, float]] = None,
    ):
        self.image_data = dataset_info["image_data"]
        self.image_paths = dataset_info["image_paths"]
        self.training = training
        self.aug_config = aug_config or {}
        self.rng = random.Random()

    def __len__(self) -> int:
        return len(self.image_paths)

    def _has_aug(self) -> bool:
        return (
            self.aug_config.get("flip_prob", 0.0) > 0
            or self.aug_config.get("rotation_deg", 0.0) > 0
            or self.aug_config.get("brightness_jitter", 0.0) > 0
        )

    def _load_with_aug(self, image_path: str) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        data = self.image_data[image_path]
        image = Image.open(image_path).convert("RGB")
        w, h = image.size
        image, aug_pts = _apply_augmentations(
            image,
            data["keypoints"],
            self.rng,
            flip_prob=self.aug_config.get("flip_prob", 0.0),
            rotation_deg=self.aug_config.get("rotation_deg", 0.0),
            brightness_jitter=self.aug_config.get("brightness_jitter", 0.0),
        )
        bsz = data["box_size"]
        half_w, half_h = bsz[0] / 2.0, bsz[1] / 2.0
        boxes = [
            [
                max(0.0, x - half_w),
                max(0.0, y - half_h),
                min(float(w), x + half_w),
                min(float(h), y + half_h),
            ]
            for x, y in aug_pts
        ]
        pixel_spacing = data.get("pixel_spacing", {})
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(data["labels"], dtype=torch.int64),
            "image_id": torch.tensor(data.get("image_id", -1), dtype=torch.int64),
            "pixel_spacing_row": torch.tensor(
                float(pixel_spacing.get("row", 2.0)), dtype=torch.float32
            ),
            "pixel_spacing_col": torch.tensor(
                float(pixel_spacing.get("col", 2.0)), dtype=torch.float32
            ),
        }
        return ToTensor()(image), target

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        image_path = self.image_paths[index]
        if self.training and self._has_aug():
            return self._load_with_aug(image_path)
        return load_single_sample(image_path, self.image_data)


def collate_fn(
    batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]],
) -> Tuple[List[torch.Tensor], List[Dict[str, torch.Tensor]]]:
    """Batch collation function."""
    images, targets = tuple(zip(*batch))
    return list(images), list(targets)


# =============================================================================
# 🏗️ Experiment Setup Module
# =============================================================================


def calculate_experiment_id(base_dir: Path) -> int:
    existing_exps = [d for d in base_dir.iterdir() if d.is_dir() and d.name.startswith("exp")]
    if existing_exps:
        exp_ids = []
        for exp_dir in existing_exps:
            try:
                exp_id = int(exp_dir.name.split("_")[1])
                exp_ids.append(exp_id)
            except (IndexError, ValueError):
                continue
        exp_id = max(exp_ids) + 1 if exp_ids else 1
    else:
        exp_id = 1
    return exp_id


def create_experiment_structure(exp_dir: Path) -> List[str]:
    directories = ["logs", "checkpoints", "metrics", "metadata"]
    for dir_name in directories:
        (exp_dir / dir_name).mkdir(parents=True, exist_ok=True)
    return directories


def save_experiment_configs(exp_dir: Path, config: Dict[str, Any]) -> Path:
    config_used_path = exp_dir / "metadata" / "config_used.yaml"
    with open(config_used_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, indent=2)

    return config_used_path


def create_experiment_info(
    exp_id: int, config: Dict[str, Any], directories: List[str]
) -> Dict[str, Any]:
    now = datetime.now(TIMEZONE)
    return {
        "experiment_id": exp_id,
        "experiment_name": config["experiment_name"],
        "start_time_utc8": now.isoformat(),
        "config_snapshot": config.copy(),
        "directory_structure": directories,
    }


def setup_logging(exp_dir: Path) -> None:
    logger.add(
        exp_dir / "logs" / "training.log",
        rotation="50 MB",
        encoding="utf-8",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )


def setup_experiment(config: Dict[str, Any]) -> Tuple[Path, SummaryWriter, int]:
    """🏗️ Setup experiment environment"""
    base_dir = Path("experiments")
    base_dir.mkdir(exist_ok=True)

    exp_id = calculate_experiment_id(base_dir)
    exp_name = f"exp_{exp_id:05d}_{config['experiment_name']}"
    exp_dir = base_dir / exp_name

    directories = create_experiment_structure(exp_dir)
    config_used_path = save_experiment_configs(exp_dir, config)
    exp_info = create_experiment_info(exp_id, config, directories)

    with open(exp_dir / "experiment_info.yaml", "w", encoding="utf-8") as f:
        yaml.dump(exp_info, f, allow_unicode=True, indent=2)

    setup_logging(exp_dir)
    writer = SummaryWriter(log_dir=str(exp_dir))

    logger.info(f"🏗️ Experiment Directory: {exp_dir}")
    logger.info(f"📊 TensorBoard Directory: {exp_dir}")
    logger.info(f"🔢 Experiment ID: exp_{exp_id:03d}")
    logger.info(f"📄 Config File: {config_used_path}")

    return exp_dir, writer, exp_id


# =============================================================================
# 🤖 Model Creation Module
# =============================================================================


def create_model(config: Dict[str, Any], device: torch.device) -> torch.nn.Module:
    """🤖 Create RetinaNet model"""
    model = retinanet_resnet50_fpn_v2(weights=None, num_classes=config["num_classes"])
    pretrained_model = retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1)

    model_dict = model.state_dict()
    pretrained_dict = pretrained_model.state_dict()
    pretrained_dict = {
        k: v for k, v in pretrained_dict.items() if k in model_dict and "head" not in k
    }

    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"🔢 Total Model Parameters: {total_params:,}")
    logger.info("📦 Pretrained weights loaded (excluding classification head)")

    return model


def create_optimizer_and_scheduler(
    model: torch.nn.Module, config: Dict[str, Any]
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.ReduceLROnPlateau]:
    """⚙️ Create optimizer and scheduler"""
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 5e-4)),
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config["lr_factor"],
        patience=config["lr_patience"],
        min_lr=float(config["min_lr"]),
    )

    logger.info("⚙️ Optimizer: AdamW")
    logger.info(
        f"📈 LR: {float(config['learning_rate'])}, Weak Decay: {config.get('weight_decay', 5e-4)}"
    )
    logger.info(f"📊 Scheduler: patience={config['lr_patience']}, factor={config['lr_factor']}")

    return optimizer, scheduler


# =============================================================================
# 📈 TensorBoard Module
# =============================================================================


def setup_tensorboard_comprehensive(
    writer: SummaryWriter,
    config: Dict[str, Any],
    dataset_summary: Optional[Dict[str, int]] = None,
) -> None:
    """Record a concise TensorBoard experiment header."""
    experiment_info = f"""
## PrecisionCath v3.0 - Improved Experiment Log

### 🏥 Medical Application Context
- **Goal**: Port-A Catheter Tip + Carina Bifurcation Dual Target Detection
- **Primary Validation Goal**: Maximize `Both@5mm/5.8mm`

### 🔧 Technical Specifications
- **Model Architecture**: retinanet_resnet50_fpn_v2
- **Optimizer**: AdamW (weight_decay={config.get("weight_decay", 5e-4)})

### 📊 Experiment Configuration
- **Initial LR**: {config["learning_rate"]}
- **Batch Size**: {config["batch_size"]}
- **Epochs**: {config["epochs"]}
- **Split File**: {config.get("dataset_split_file", "N/A")}
- **COCO File**: {config.get("coco_file", "N/A")}
- **Start Time**: {datetime.now(TIMEZONE).strftime("%Y-%m-%d %H:%M:%S %Z")}
"""

    if dataset_summary:
        experiment_info += f"""

### 🗂️ Dataset Summary
- **Train Images**: {dataset_summary.get("train", 0)}
- **Validation Images**: {dataset_summary.get("val", 0)}
- **Test Images**: {dataset_summary.get("test", 0)}
"""

    writer.add_text("Experiment_Info", experiment_info, 0)
    logger.info("✅ TensorBoard experiment documentation recorded")


def update_tensorboard_metrics(
    writer: SummaryWriter,
    metrics: Dict[str, Any],
    avg_train_loss: float,
    avg_val_loss: float,
    current_lr: float,
    epoch: int,
) -> None:
    """📈 Record TensorBoard metrics"""
    logger.info(
        f"Epoch {epoch}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, LR={current_lr:.6f}"
    )
    step = epoch + 1
    writer.add_scalar("Loss/Train", avg_train_loss, step)
    writer.add_scalar("Loss/Validation", avg_val_loss, step)
    writer.add_scalar("Learning_Rate", current_lr, step)

    if metrics:
        writer.add_scalar(
            "ClinicalMM/Both_Accuracy_5mm_5p8mm",
            metrics["both_accuracy_5mm_5p8mm"],
            step,
        )
        writer.add_scalar("ClinicalMM/PortA_Accuracy_5mm", metrics["porta_accuracy_5mm"], step)
        writer.add_scalar(
            "ClinicalMM/Carina_Accuracy_5p8mm",
            metrics["carina_accuracy_5p8mm"],
            step,
        )
        writer.add_scalar(
            "ClinicalMM/PortA_Mean_Error_mm",
            metrics["porta_mean_distance_error_mm"],
            step,
        )
        writer.add_scalar(
            "ClinicalMM/Carina_Mean_Error_mm",
            metrics["carina_mean_distance_error_mm"],
            step,
        )


# =============================================================================
# 🏃‍♂️ Training Flow Module
# =============================================================================


def run_training_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_accumulation_steps: int = 1,
) -> float:
    """🏃‍♂️ Execute single training epoch"""
    model.train()
    epoch_loss = 0

    optimizer.zero_grad(set_to_none=True)
    for batch_index, (images, targets) in enumerate(train_loader):
        images = [img.to(device) for img in images]
        targets_for_model = [
            {"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in targets
        ]

        loss_dict = cast(Dict[str, torch.Tensor], model(images, targets_for_model))
        losses = torch.stack(list(loss_dict.values())).sum()
        (losses / grad_accumulation_steps).backward()

        should_step = (batch_index + 1) % grad_accumulation_steps == 0 or (batch_index + 1) == len(
            train_loader
        )
        if should_step:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        epoch_loss += losses.item()

    return epoch_loss / len(train_loader)


def run_validation_epoch(
    model: torch.nn.Module,
    val_loader: DataLoader[Any],
    device: torch.device,
) -> float:
    """🔬 Execute single validation epoch"""
    model.train()  # RetinaNet needs to stay in train mode during validation to compute loss
    epoch_loss = 0

    with torch.no_grad():
        for images, targets in val_loader:
            images = [img.to(device) for img in images]
            targets_for_model = [
                {"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in targets
            ]
            loss_dict = cast(Dict[str, torch.Tensor], model(images, targets_for_model))
            losses = torch.stack(list(loss_dict.values())).sum()
            epoch_loss += losses.item()

    return epoch_loss / len(val_loader)


def save_model_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    best_score: float,
    config: Dict[str, Any],
    save_path: Path,
    epoch: int | None = None,
) -> None:
    """💾 Save model checkpoint"""
    if not config.get("save", True):
        return

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "best_score": best_score,
        "config": config,
        "save_time_utc8": datetime.now(TIMEZONE).isoformat(),
    }

    if epoch is not None:
        checkpoint.update(
            {
                "epoch": epoch,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            }
        )

    torch.save(checkpoint, save_path)


def manage_model_saving(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    metrics: Dict[str, Any],
    best_score: float,
    config: Dict[str, Any],
    checkpoints_dir: Path,
    epoch: int,
    current_lr: float,
    prev_lr: float,
) -> float:
    """📂 Manage model saving"""
    current_score = float(metrics["selection_score"])
    new_best_score = best_score

    if current_score > best_score:
        new_best_score = current_score
        best_model_path = checkpoints_dir / "best_model.pth"
        save_model_checkpoint(model, optimizer, scheduler, new_best_score, config, best_model_path)
        best_time = datetime.now(TIMEZONE)
        logger.success(
            f"🏆 Best model saved {best_time.strftime('%H:%M:%S')} | "
            f"Both@5mm/5.8mm: {metrics['both_accuracy_5mm_5p8mm']:.3f} | "
            f"Combined mean error: {metrics['combined_mean_error_mm']:.2f}mm"
        )

    if current_lr < prev_lr:
        lr_model_path = checkpoints_dir / f"lr_reduced_epoch_{epoch + 1}.pth"
        save_model_checkpoint(
            model, optimizer, scheduler, new_best_score, config, lr_model_path, epoch + 1
        )
        logger.success(f"📉 LR reduced checkpoint saved: {lr_model_path}")

    return new_best_score


def create_training_report(
    exp_id: int,
    config: Dict[str, Any],
    start_time: datetime,
    end_time: datetime,
    current_lr: float,
    epochs: int,
    clinical_summary: Dict[str, Any],
    final_epoch_metrics: Dict[str, float],
) -> Dict[str, Any]:
    """📋 Create training report"""
    total_duration = end_time - start_time
    return {
        "experiment_info": {
            "id": exp_id,
            "name": config["experiment_name"],
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration": str(total_duration),
        },
        "results": {
            "final_lr": float(current_lr),
            "total_epochs": epochs,
            "clinical_summary": clinical_summary,
            "final_epoch_metrics": final_epoch_metrics,
        },
        "config": config,
    }


# =============================================================================
# 🎯 Main Program
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PrecisionCath experiment")
    parser.add_argument("--config", type=Path, help="YAML overrides for the default training settings")
    return parser.parse_args()


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load optional experiment overrides without changing the research defaults."""
    config = DEFAULT_CONFIG.copy()
    if path is None:
        return config
    with path.open(encoding="utf-8") as f:
        overrides = yaml.safe_load(f)
    if not isinstance(overrides, dict):
        raise ValueError("Training configuration must be a YAML mapping")
    unknown = set(overrides) - set(config)
    if unknown:
        raise ValueError(f"Unknown training configuration keys: {', '.join(sorted(unknown))}")
    config.update(overrides)
    return config


def main():
    """🎯 PrecisionCath v3.0 Main Program - Improved"""
    args = parse_args()
    config = load_config(args.config)

    # Setup experiment environment
    exp_dir, writer, exp_id = setup_experiment(config)
    start_time = datetime.now(TIMEZONE)
    logger.info(f"🚀 Start Time (UTC+8): {start_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    logger.info(f"🏥 PrecisionCath {config['experiment_name']} v3.0-Improved")

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"🔧 Computation Device: {device}")

    # Load dataset
    box_size_cfg = config.get("box_size", [200, 200])
    box_size = (int(box_size_cfg[0]), int(box_size_cfg[1]))
    grad_accumulation_steps = int(config.get("grad_accumulation_steps", 1))
    dataset_info = load_dataset_from_split_json(
        Path(config["dataset_split_file"]),
        Path(config["coco_file"]),
        box_size=box_size,
        image_folder=Path(config.get("image_folder", "data/interim/png_crop")),
        coordinate_space=str(config.get("coordinate_space", "cropped")),
    )
    num_classes = 2
    config["num_classes"] = num_classes

    # Create data loaders
    aug_config = {
        "flip_prob": float(config.get("flip_prob", 0.0)),
        "rotation_deg": float(config.get("rotation_deg", 0.0)),
        "brightness_jitter": float(config.get("brightness_jitter", 0.0)),
    }
    train_dataset = PrecisionCathDataset(
        dataset_info["train"], training=True, aug_config=aug_config
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=True,
    )

    val_dataset = PrecisionCathDataset(dataset_info["val"], training=False)
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
    )

    logger.info(f"📊 Train Batches: {len(train_loader)}, Validation Batches: {len(val_loader)}")

    # Create model, optimizer, scheduler
    model = create_model(config, device)
    optimizer, scheduler = create_optimizer_and_scheduler(model, config)

    # Training settings
    epochs = config["epochs"]
    early_stopping_patience = int(config.get("early_stopping_patience", 0))
    best_score = float("-inf")
    no_improve_count = 0
    actual_epochs = 0
    clinical_summary: Dict[str, Any] = {}
    final_epoch_metrics: Dict[str, float] = {}
    checkpoints_dir = exp_dir / "checkpoints"

    # Setup TensorBoard
    dataset_summary = {
        split_name: len(split_info["image_paths"])
        for split_name, split_info in dataset_info.items()
    }
    setup_tensorboard_comprehensive(writer, config, dataset_summary=dataset_summary)

    # Main training loop
    for epoch in tqdm(range(epochs), desc=f"Exp-{exp_id:03d}", unit="epoch"):
        epoch_start_time = datetime.now(TIMEZONE)

        # Train and validate
        avg_train_loss = run_training_epoch(
            model, train_loader, optimizer, device, grad_accumulation_steps
        )
        avg_val_loss = run_validation_epoch(model, val_loader, device)

        # LR scheduling
        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        if current_lr != prev_lr:
            lr_change_time = datetime.now(TIMEZONE)
            logger.info(
                f"📉 LR adjusted {lr_change_time.strftime('%H:%M:%S')}: {prev_lr:.2e} → {current_lr:.2e}"
            )

        # Model evaluation
        metrics = None
        torch.cuda.empty_cache()
        gc.collect()
        eval_start_time = datetime.now(TIMEZONE)
        logger.info(
            f"🔬 Analysis Started Epoch {epoch + 1} - {eval_start_time.strftime('%H:%M:%S')}"
        )
        metrics = evaluate_model_with_clinical_metrics(model, val_loader, device)
        clinical_summary = update_clinical_summary(clinical_summary, metrics, epoch + 1)
        final_epoch_metrics = build_final_epoch_metrics(metrics)

        update_tensorboard_metrics(
            writer,
            metrics,
            avg_train_loss,
            avg_val_loss,
            current_lr,
            epoch,
        )

        prev_best = best_score
        best_score = manage_model_saving(
            model,
            optimizer,
            scheduler,
            metrics,
            best_score,
            config,
            checkpoints_dir,
            epoch,
            current_lr,
            prev_lr,
        )
        actual_epochs = epoch + 1

        if best_score > prev_best:
            no_improve_count = 0
        else:
            no_improve_count += 1
            if early_stopping_patience and no_improve_count >= early_stopping_patience:
                logger.info(
                    f"⏹ Early stopping at epoch {actual_epochs} "
                    f"({no_improve_count} epochs without improvement)"
                )
                break

        # Log epoch info
        epoch_end_time = datetime.now(TIMEZONE)
        epoch_duration = epoch_end_time - epoch_start_time

        if metrics:
            logger.info(
                f"📊 Epoch {epoch + 1}/{epochs} | {epoch_end_time.strftime('%H:%M:%S')} | "
                f"{epoch_duration.total_seconds():.1f}s - "
                f"Loss: {avg_train_loss:.4f}/{avg_val_loss:.4f} - "
                f"Both@5mm/5.8mm: {metrics['both_accuracy_5mm_5p8mm']:.3f} - "
                f"Port-A@5mm: {metrics['porta_accuracy_5mm']:.3f} - "
                f"Carina@5.8mm: {metrics['carina_accuracy_5p8mm']:.3f} - "
                f"Port-A mean: {metrics['porta_mean_distance_error_mm']:.2f}mm - "
                f"Carina mean: {metrics['carina_mean_distance_error_mm']:.2f}mm - "
                f"LR: {current_lr:.2e}"
            )
        else:
            logger.info(
                f"📊 Epoch {epoch + 1}/{epochs} | {epoch_end_time.strftime('%H:%M:%S')} | "
                f"{epoch_duration.total_seconds():.1f}s - "
                f"Loss: {avg_train_loss:.4f}/{avg_val_loss:.4f} - "
                f"LR: {current_lr:.2e}"
            )

    end_time = datetime.now(TIMEZONE)

    # Save final model
    final_model_path = checkpoints_dir / "final_model.pth"
    save_model_checkpoint(model, optimizer, scheduler, best_score, config, final_model_path)

    # Create training report
    training_report = create_training_report(
        exp_id,
        config,
        start_time,
        end_time,
        current_lr,
        actual_epochs,
        clinical_summary,
        final_epoch_metrics,
    )

    with open(exp_dir / "training_report.yaml", "w", encoding="utf-8") as f:
        yaml.dump(training_report, f, allow_unicode=True, indent=2)

    # Completion info
    total_duration = end_time - start_time
    writer.close()

    logger.success("🎉 PrecisionCath v3.0 Training Complete!")
    logger.success(f"⏰ Completion Time (UTC+8): {end_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    logger.success(f"⌛ Total Duration: {total_duration}")
    logger.success(
        f"🎯 Best Both@5mm/5.8mm: {clinical_summary.get('best_both_accuracy_5mm_5p8mm', 0.0):.3f} "
        f"(epoch {clinical_summary.get('best_both_epoch', 'N/A')})"
    )
    logger.success(
        f"🎯 Best Port-A@5mm: {clinical_summary.get('best_porta_accuracy_5mm', 0.0):.3f}"
    )
    logger.success(
        f"🎯 Best Carina@5.8mm: {clinical_summary.get('best_carina_accuracy_5p8mm', 0.0):.3f}"
    )
    logger.success(
        f"📏 Final Mean Error: Port-A {final_epoch_metrics.get('porta_mean_error_mm', 0.0):.2f}mm | "
        f"Carina {final_epoch_metrics.get('carina_mean_error_mm', 0.0):.2f}mm"
    )
    logger.success(f"📁 Experiment Directory: {exp_dir}")
    logger.success(f"📊 TensorBoard: tensorboard --logdir {exp_dir}")
    logger.success("🚀 Experiment Finished!")


if __name__ == "__main__":
    main()
