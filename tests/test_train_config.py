import pytest

from precision_cath.train import DEFAULT_CONFIG, load_config


def test_default_gradient_accumulation_matches_study_runs():
    assert load_config()["grad_accumulation_steps"] == 1


def test_training_config_overrides_only_requested_settings(tmp_path):
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("dataset_split_file: data/my_split.json\n", encoding="utf-8")

    config = load_config(config_path)

    assert config["dataset_split_file"] == "data/my_split.json"
    assert config["learning_rate"] == DEFAULT_CONFIG["learning_rate"]
    assert DEFAULT_CONFIG["dataset_split_file"] != config["dataset_split_file"]


def test_training_config_rejects_unknown_keys(tmp_path):
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("learningrate: 0.1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="learningrate"):
        load_config(config_path)
