import pytest

from tools.compare_folds import compare


def test_manuscript_fold_summary():
    k1 = [0.419, 0.465, 0.465, 0.500, 0.167, 0.381, 0.476, 0.381, 0.524, 0.357]
    k2 = [0.372, 0.395, 0.465, 0.357, 0.429, 0.405, 0.381, 0.452, 0.357, 0.357]
    result = compare(k1, k2)
    assert result["k1_std"] == pytest.approx(0.103, abs=0.001)
    assert result["k2_std"] == pytest.approx(0.040, abs=0.001)
    assert result["permutation_p"] == pytest.approx(0.036, abs=0.001)
