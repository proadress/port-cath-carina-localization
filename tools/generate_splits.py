"""Create random and feature-stratified folds using the study's split procedure.

All inputs and generated artifacts are local; image IDs can be sensitive.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler


def make_folds(image_ids, labels, n_splits=10, seed=42):
    """Return study-style random and cluster-stratified train/val/test splits."""
    image_ids = np.asarray(image_ids)
    labels = np.asarray(labels)
    if len(image_ids) != len(labels) or len(set(image_ids)) != len(image_ids):
        raise ValueError("Image IDs must be unique and match cluster labels")
    if set(labels) != {0, 1}:
        raise ValueError("Cluster labels must be 0 and 1")
    result = {}
    methods = {
        "k1": KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(image_ids),
        "k2": StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
            image_ids, labels
        ),
    }
    for method, folds in methods.items():
        for fold, (remaining_idx, test_idx) in enumerate(folds):
            remaining = sorted(int(image_ids[i]) for i in remaining_idx)
            by_id = {int(i): int(label) for i, label in zip(image_ids, labels, strict=True)}
            groups = [remaining] if method == "k1" else [
                [i for i in remaining if by_id[i] == cluster] for cluster in (0, 1)
            ]
            train, val = [], []
            for cluster, group in enumerate(groups):
                random.Random(seed + fold + cluster).shuffle(group)
                count = int(len(group) * 0.75)
                train.extend(group[:count])
                val.extend(group[count:])
            def grouped(ids):
                output = {}
                for image_id in sorted(ids):
                    key = f"Cluster_{by_id[image_id] if method == 'k2' else 0}"
                    output.setdefault(key, []).append(f"{image_id}.png")
                return output
            result[f"{method}_fold{fold + 1:02d}"] = {
                "train": grouped(train), "val": grouped(val),
                "test": grouped(int(image_ids[i]) for i in test_idx),
            }
    return result


def image_features(paths):
    import torch
    from PIL import Image
    from torchvision import models, transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model = torch.nn.Sequential(*list(resnet.children())[:-1]).to(device).eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    features = []
    with torch.no_grad():
        for path in paths:
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            features.append(model(tensor).flatten().cpu().numpy())
    return np.asarray(features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=10)
    args = parser.parse_args()
    coco = json.loads(args.coco.read_text(encoding="utf-8"))
    images = sorted(coco["images"], key=lambda image: image["id"])
    ids = [int(image["id"]) for image in images]
    paths = [args.images / image["file_name"] for image in images]
    if any(path.name != f"{image_id}.png" for image_id, path in zip(ids, paths, strict=True)):
        parser.error("Image filenames must be numeric IDs followed by .png")
    missing = [path for path in paths if not path.is_file()]
    if missing:
        parser.error(f"{len(missing)} images are missing")
    features = image_features(paths)
    labels = KMeans(n_clusters=2, random_state=42, n_init="auto").fit_predict(
        StandardScaler().fit_transform(features)
    )
    folds = make_folds(ids, labels, n_splits=args.folds, seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    existing = [name for name in folds if (args.output / f"{name}.json").exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing split files: {existing}")
    for name, payload in folds.items():
        path = args.output / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
