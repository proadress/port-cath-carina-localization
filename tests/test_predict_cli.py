import argparse

import pytest

from precision_cath import predict


def test_inference_returns_failure_when_experiment_fails(monkeypatch, tmp_path):
    coco = tmp_path / "annotations.json"
    coco.write_text("{}")
    monkeypatch.setattr(predict, "parse_args", lambda: argparse.Namespace(
        experiment_prefix=None, force=False, coco_path=coco
    ))
    monkeypatch.setattr(predict, "find_experiments", lambda *args, **kwargs: [tmp_path])
    def fail(*args):
        raise ValueError("bad data")
    monkeypatch.setattr(predict, "run_inference", fail)
    with pytest.raises(SystemExit) as exc:
        predict.main()
    assert exc.value.code == 1


def test_load_split_from_saved_config(tmp_path):
    import json

    import yaml

    split = tmp_path / "split.json"
    split.write_text(json.dumps({"test": {"Cluster_0": ["1.png", "2.png"]}}))
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "config_used.yaml").write_text(yaml.safe_dump({"dataset_split_file": str(split)}))
    assert predict.load_split_data(tmp_path) == [1, 2]
