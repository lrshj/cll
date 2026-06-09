from pathlib import Path

import numpy as np
import pytest
import torch

from amr_cil.data.dataset import SignalDataset, collate_signal_batch
from amr_cil.data.loader import (
    load_dataset_splits,
    load_signal_arrays,
    validate_label_mapping,
)
from amr_cil.data.types import SignalBatch


def save_arrays(
    directory: Path,
    iq: np.ndarray,
    metadata: np.ndarray,
) -> tuple[Path, Path]:
    iq_path = directory / "x.npy"
    metadata_path = directory / "y.npy"
    np.save(iq_path, iq)
    np.save(metadata_path, metadata)
    return iq_path, metadata_path


def test_load_signal_arrays_returns_structured_arrays_with_normalized_dtypes(tmp_path):
    iq = np.arange(4 * 2 * 8, dtype=np.float64).reshape(4, 2, 8)
    metadata = np.array([[0, -10], [1, -8], [0, 0], [1, 2]], dtype=np.int32)
    iq_path, metadata_path = save_arrays(tmp_path, iq, metadata)

    arrays = load_signal_arrays(iq_path, metadata_path, 0, 1)

    assert arrays.iq.shape == (4, 2, 8)
    assert arrays.iq.dtype == np.float32
    assert arrays.targets.dtype == np.int64
    assert arrays.snrs.dtype == np.float32
    assert arrays.sample_ids.dtype == np.int64
    np.testing.assert_array_equal(arrays.targets, [0, 1, 0, 1])
    np.testing.assert_array_equal(arrays.snrs, [-10, -8, 0, 2])
    np.testing.assert_array_equal(arrays.sample_ids, np.arange(4))


def test_load_signal_arrays_converts_nlc_to_internal_ncl_layout(tmp_path):
    iq = np.arange(3 * 8 * 2, dtype=np.float32).reshape(3, 8, 2)
    iq_path, metadata_path = save_arrays(
        tmp_path,
        iq,
        np.array([[0, -2], [1, 0], [0, 2]]),
    )

    arrays = load_signal_arrays(iq_path, metadata_path, iq_layout="NLC")

    assert arrays.iq.shape == (3, 2, 8)
    np.testing.assert_array_equal(arrays.iq, np.transpose(iq, (0, 2, 1)))


def test_load_dataset_splits_assigns_unique_ids_across_splits(tmp_path):
    train_x_path = tmp_path / "train_x.npy"
    train_y_path = tmp_path / "train_y.npy"
    test_x_path = tmp_path / "test_x.npy"
    test_y_path = tmp_path / "test_y.npy"
    np.save(train_x_path, np.zeros((3, 8, 2), dtype=np.float32))
    np.save(train_y_path, np.array([[-2, 0], [0, 1], [2, 0]]))
    np.save(test_x_path, np.zeros((2, 8, 2), dtype=np.float32))
    np.save(test_y_path, np.array([[4, 1], [6, 0]]))

    train, test = load_dataset_splits(
        train_x_path,
        train_y_path,
        test_x_path,
        test_y_path,
        label_column=1,
        snr_column=0,
        iq_layout="NLC",
    )

    assert train.iq.shape == (3, 2, 8)
    assert test.iq.shape == (2, 2, 8)
    np.testing.assert_array_equal(train.targets, [0, 1, 0])
    np.testing.assert_array_equal(test.targets, [1, 0])
    np.testing.assert_array_equal(train.sample_ids, [0, 1, 2])
    np.testing.assert_array_equal(test.sample_ids, [3, 4])
    assert set(train.sample_ids).isdisjoint(test.sample_ids)


@pytest.mark.parametrize("invalid_layout", ["", "ncl", "NHWC", None])
def test_load_signal_arrays_rejects_unknown_iq_layout(tmp_path, invalid_layout):
    iq_path, metadata_path = save_arrays(
        tmp_path,
        np.zeros((2, 2, 8)),
        np.array([[0, -2], [1, 0]]),
    )

    with pytest.raises(ValueError, match="iq_layout"):
        load_signal_arrays(iq_path, metadata_path, iq_layout=invalid_layout)


def test_load_signal_arrays_rejects_nlc_without_two_channels(tmp_path):
    iq_path, metadata_path = save_arrays(
        tmp_path,
        np.zeros((2, 8, 3)),
        np.array([[0, -2], [1, 0]]),
    )

    with pytest.raises(ValueError, match=r"\(N, L, 2\)"):
        load_signal_arrays(iq_path, metadata_path, iq_layout="NLC")


def test_load_signal_arrays_applies_sample_id_offset(tmp_path):
    iq_path, metadata_path = save_arrays(
        tmp_path,
        np.zeros((3, 2, 8)),
        np.array([[0, -2], [1, 0], [0, 2]]),
    )

    arrays = load_signal_arrays(iq_path, metadata_path, sample_id_offset=10)

    np.testing.assert_array_equal(arrays.sample_ids, [10, 11, 12])


@pytest.mark.parametrize("invalid_offset", [1.5, True, -1, np.iinfo(np.int64).max])
def test_load_signal_arrays_rejects_invalid_or_overflowing_sample_id_offset(
    tmp_path,
    invalid_offset,
):
    iq_path, metadata_path = save_arrays(
        tmp_path,
        np.zeros((2, 2, 8)),
        np.array([[0, -2], [1, 0]]),
    )

    with pytest.raises(ValueError, match="sample_id_offset"):
        load_signal_arrays(iq_path, metadata_path, sample_id_offset=invalid_offset)


def test_load_signal_arrays_rejects_complex_iq(tmp_path):
    iq_path, metadata_path = save_arrays(
        tmp_path,
        np.ones((2, 2, 8), dtype=np.complex64) * (1 + 2j),
        np.array([[0, -2], [1, 0]]),
    )

    with pytest.raises(ValueError, match="complex IQ"):
        load_signal_arrays(iq_path, metadata_path)


@pytest.mark.parametrize(
    ("iq", "metadata", "match"),
    [
        (np.zeros((4, 8)), np.zeros((4, 2)), r"IQ.*\(N, 2, L\)"),
        (np.zeros((4, 3, 8)), np.zeros((4, 2)), r"IQ.*\(N, 2, L\)"),
        (np.zeros((4, 2, 8)), np.zeros((3, 2)), "same number of samples"),
        (np.zeros((4, 2, 8)), np.zeros(4), "metadata.*2-dimensional"),
    ],
)
def test_load_signal_arrays_rejects_invalid_shapes(tmp_path, iq, metadata, match):
    iq_path, metadata_path = save_arrays(tmp_path, iq, metadata)

    with pytest.raises(ValueError, match=match):
        load_signal_arrays(iq_path, metadata_path, label_column=0, snr_column=1)


@pytest.mark.parametrize(("label_column", "snr_column"), [(-1, 1), (0, 2)])
def test_load_signal_arrays_rejects_invalid_metadata_columns(
    tmp_path,
    label_column,
    snr_column,
):
    iq_path, metadata_path = save_arrays(
        tmp_path,
        np.zeros((4, 2, 8)),
        np.zeros((4, 2)),
    )

    with pytest.raises(ValueError, match="column"):
        load_signal_arrays(
            iq_path,
            metadata_path,
            label_column=label_column,
            snr_column=snr_column,
        )


@pytest.mark.parametrize("invalid_label", [np.nan, np.inf, -np.inf, 1e20, -1e20])
def test_load_signal_arrays_rejects_non_finite_or_out_of_int64_range_labels(
    tmp_path,
    invalid_label,
):
    iq_path, metadata_path = save_arrays(
        tmp_path,
        np.zeros((1, 2, 8)),
        np.array([[invalid_label, 0]], dtype=np.float64),
    )

    with pytest.raises(ValueError, match="finite.*int64 range"):
        load_signal_arrays(iq_path, metadata_path)


@pytest.mark.parametrize(
    "invalid_snr",
    [
        np.nan,
        np.inf,
        -np.inf,
        float(np.finfo(np.float32).max) * 2,
        -float(np.finfo(np.float32).max) * 2,
    ],
)
def test_load_signal_arrays_rejects_non_finite_or_out_of_float32_range_snrs(
    tmp_path,
    invalid_snr,
):
    iq_path, metadata_path = save_arrays(
        tmp_path,
        np.zeros((1, 2, 8)),
        np.array([[0, invalid_snr]], dtype=np.float64),
    )

    with pytest.raises(ValueError, match="SNR.*finite.*float32 range"):
        load_signal_arrays(iq_path, metadata_path)


def test_validate_label_mapping_accepts_exact_unique_mapping():
    validate_label_mapping({"BPSK": 0, "QPSK": 1}, {0, 1})


def test_validate_label_mapping_rejects_duplicate_numeric_labels():
    with pytest.raises(ValueError, match="unique"):
        validate_label_mapping({"BPSK": 0, "QPSK": 0}, np.array([0]))


@pytest.mark.parametrize("invalid_label", ["0", 0.5, True])
def test_validate_label_mapping_requires_integer_numeric_labels(invalid_label):
    with pytest.raises(ValueError, match="integer"):
        validate_label_mapping({"BPSK": invalid_label}, np.array([0]))


@pytest.mark.parametrize(
    ("mapping", "observed", "match"),
    [
        ({"BPSK": 0}, np.array([0, 1]), "missing"),
        ({"BPSK": 0, "QPSK": 1}, np.array([0]), "unobserved"),
    ],
)
def test_validate_label_mapping_requires_exact_observed_labels(mapping, observed, match):
    with pytest.raises(ValueError, match=match):
        validate_label_mapping(mapping, observed)


def test_signal_dataset_returns_tensor_dictionary_and_collates_batches(tmp_path):
    iq_path, metadata_path = save_arrays(
        tmp_path,
        np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4),
        np.array([[0, -2], [1, 0], [0, 2]]),
    )
    dataset = SignalDataset(
        load_signal_arrays(iq_path, metadata_path),
        indices=[2, 0],
    )

    sample = dataset[1]
    assert len(dataset) == 2
    assert set(sample) == {"iq", "targets", "snrs", "sample_ids"}
    assert sample["iq"].dtype == torch.float32
    assert sample["targets"].dtype == torch.int64
    assert sample["snrs"].dtype == torch.float32
    assert sample["sample_ids"].dtype == torch.int64
    assert sample["sample_ids"].item() == 0

    batch = collate_signal_batch([dataset[0], dataset[1]])

    assert isinstance(batch, SignalBatch)
    assert batch.iq.shape == (2, 2, 4)
    assert batch.targets.tolist() == [0, 0]
    assert batch.snrs.tolist() == [2.0, -2.0]
    assert batch.sample_ids.tolist() == [2, 0]


@pytest.mark.parametrize("invalid_index", [1.5, True, -1, 3])
def test_signal_dataset_rejects_invalid_indices(tmp_path, invalid_index):
    iq_path, metadata_path = save_arrays(
        tmp_path,
        np.zeros((3, 2, 4), dtype=np.float32),
        np.array([[0, -2], [1, 0], [0, 2]]),
    )
    arrays = load_signal_arrays(iq_path, metadata_path)

    with pytest.raises(ValueError, match="indices"):
        SignalDataset(arrays, indices=[invalid_index])


def test_signal_dataset_accepts_numpy_integer_indices(tmp_path):
    iq_path, metadata_path = save_arrays(
        tmp_path,
        np.zeros((3, 2, 4), dtype=np.float32),
        np.array([[0, -2], [1, 0], [0, 2]]),
    )
    arrays = load_signal_arrays(iq_path, metadata_path)

    dataset = SignalDataset(arrays, indices=[np.int64(2)])

    assert dataset.indices == (2,)
