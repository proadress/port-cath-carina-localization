import pytest

from tools.summarize_predictions import summarize


def test_missing_predictions_count_as_failure():
    def metric(mm):
        return {"error_mm": {"euclidean": mm}}
    payload = {"results": [
        {"metrics": {"PORTA": metric(5), "CARINA": metric(5.8)}},
        {"metrics": {"PORTA": metric(5.1)}},
    ]}
    result = summarize(payload)
    assert result["passed"] == {"porta": 1, "carina": 1, "both": 1}
    assert result["missing_detections"] == {"porta": 0, "carina": 1}
    assert result["pass_rates"]["both"] == 0.5


def test_empty_predictions_are_rejected():
    with pytest.raises(ValueError):
        summarize({"results": []})
