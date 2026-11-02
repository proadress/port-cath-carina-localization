import math

from precision_cath.clinical_mm import aggregate_clinical_metrics


def test_missing_detections_are_not_reported_as_zero_error():
    metrics = aggregate_clinical_metrics({
        "porta_5mm": [0.0], "carina_5p8mm": [0.0], "both_5mm_5p8mm": [0.0],
        "porta_distances_mm": [float("inf")], "carina_distances_mm": [float("inf")],
    })
    assert math.isnan(metrics["porta_mean_distance_error_mm"])
    assert math.isnan(metrics["carina_mean_distance_error_mm"])
    assert metrics["both_accuracy_5mm_5p8mm"] == 0.0
    assert metrics["selection_score"] == 0.0
