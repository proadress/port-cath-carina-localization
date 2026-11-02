from tools.generate_splits import make_folds


def test_folds_cover_data_once_without_overlap():
    ids = list(range(1, 41))
    labels = [0] * 20 + [1] * 20
    folds = make_folds(ids, labels, n_splits=5, seed=42)
    assert folds == make_folds(ids, labels, n_splits=5, seed=42)
    for method in ("k1", "k2"):
        seen = []
        for number in range(1, 6):
            fold = folds[f"{method}_fold{number:02d}"]
            parts = [{name for names in fold[key].values() for name in names}
                     for key in ("train", "val", "test")]
            assert all(parts[i].isdisjoint(parts[j]) for i in range(3) for j in range(i))
            assert set.union(*parts) == {f"{image_id}.png" for image_id in ids}
            seen.extend(parts[2])
        assert len(seen) == len(set(seen)) == len(ids)
