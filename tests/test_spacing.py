import pytest

from precision_cath.spacing import require_pixel_spacing


def test_spacing_preserves_valid_values():
    assert require_pixel_spacing({"row": 0.5, "col": 0.75}, 1) == {"row": 0.5, "col": 0.75}


@pytest.mark.parametrize("spacing", [None, {}, {"row": 0, "col": 1}, {"row": float("nan"), "col": 1}])
def test_spacing_rejects_invalid_values(spacing):
    with pytest.raises(ValueError, match="pixel spacing"):
        require_pixel_spacing(spacing, 1)


def test_training_rejects_missing_spacing(tmp_path):
    import json

    from precision_cath.train import load_dataset_from_split_json

    split = tmp_path / "split.json"
    coco = tmp_path / "coco.json"
    split.write_text(json.dumps({"train": {"Cluster_0": ["1.png"]}, "val": {}, "test": {}}))
    coco.write_text(json.dumps({"images": [{"id": 1}], "annotations": [
        {"image_id": 1, "keypoints": [1, 1, 2, 2, 2, 2]}
    ]}))
    with pytest.raises(ValueError, match="pixel spacing"):
        load_dataset_from_split_json(split, coco, image_folder=tmp_path)
