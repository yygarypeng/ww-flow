import h5py
import numpy as np
import pytest

import load_data


def _dataset(group, name, values):
    group.create_dataset(name, data=np.asarray(values, dtype=np.float32))


def _write_category(file, name, offset, size=3):
    category = file.create_group(name)
    values = offset + np.arange(size, dtype=np.float32)

    for group_name, charge in (("pos_lep", 1.0), ("neg_lep", -1.0)):
        group = category.create_group(group_name)
        _dataset(group, "px", values + charge)
        _dataset(group, "py", np.full(size, charge))
        _dataset(group, "pz", np.zeros(size))
        _dataset(group, "energy", values + 10.0)
        _dataset(group, "pt", values + 1.0)
        _dataset(group, "eta", np.full(size, 0.1 * charge))
        _dataset(group, "phi", np.full(size, 0.2 * charge))

    met = category.create_group("met")
    _dataset(met, "px", values + 0.5)
    _dataset(met, "py", values + 1.5)
    _dataset(met, "pt", values + 2.0)
    _dataset(met, "phi", np.full(size, 0.3))

    jets = category.create_group("jets")
    jet_values = np.tile(values[:, None], (1, 3))
    for field in ("px", "py", "pz", "energy", "btag"):
        _dataset(jets, field, jet_values)
    _dataset(jets, "n_jets", np.full(size, 2.0))
    _dataset(jets, "n_bjets", np.zeros(size))

    for group_name, charge in (("truth_pos_w", 1.0), ("truth_neg_w", -1.0)):
        group = category.create_group(group_name)
        _dataset(group, "px", values + charge)
        _dataset(group, "py", np.full(size, charge))
        _dataset(group, "pz", np.zeros(size))
        _dataset(group, "energy", values + 20.0)
        _dataset(group, "m", np.full(size, 80.0))

    for group_name, charge in (("truth_nu", 1.0), ("truth_antinu", -1.0)):
        group = category.create_group(group_name)
        _dataset(group, "px", values + charge)
        _dataset(group, "py", np.full(size, charge))
        _dataset(group, "pz", np.zeros(size))
        _dataset(group, "energy", values + 5.0)


def test_split_categories_uses_pcres_presplit_names():
    assert load_data.split_categories({}, "train") == ["ggF_train"]
    assert load_data.split_categories({"categories": ["ggF", "VBF"]}, "val") == [
        "ggF_val",
        "VBF_val",
    ]
    assert load_data.split_categories({"train_categories": ["VBF_train"]}, "train") == [
        "VBF_train"
    ]


def test_select_categories_reports_missing_groups():
    with pytest.raises(ValueError, match="Requested HDF5 categories not found"):
        load_data.select_categories(["ggF_train"], ["VBF_train"])


def test_load_presplit_data_preserves_hdf5_splits_and_event_limit(tmp_path):
    path = tmp_path / "events.h5"
    with h5py.File(path, "w") as file:
        _write_category(file, "ggF_train", 10.0)
        _write_category(file, "ggF_val", 20.0)
        _write_category(file, "ggF_test", 30.0)
        _write_category(file, "VBF_train", 40.0)

    splits = load_data.load_presplit_data(
        path,
        {"categories": ["ggF"], "max_events_per_category": 2},
    )
    x_train, y_train, x_val, y_val, x_test, y_test = splits

    assert [array.shape for array in splits] == [
        (2, 23),
        (2, 16),
        (2, 23),
        (2, 16),
        (2, 23),
        (2, 16),
    ]
    np.testing.assert_allclose(x_train[:, 0], [11.0, 12.0])
    np.testing.assert_allclose(x_val[:, 0], [21.0, 22.0])
    np.testing.assert_allclose(x_test[:, 0], [31.0, 32.0])
    assert y_train.shape[0] == y_val.shape[0] == y_test.shape[0] == 2
