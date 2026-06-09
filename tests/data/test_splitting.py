import numpy as np
import pytest

from amr_cil.data.splitting import stratified_train_val_split
from amr_cil.utils.errors import DataValidationError


def test_stratified_split_is_deterministic_disjoint_and_complete():
    targets = np.repeat([0, 1], 12)
    snrs = np.tile(np.repeat([-2, 2], 6), 2)

    train_a, val_a = stratified_train_val_split(targets, snrs, 0.25, seed=42)
    train_b, val_b = stratified_train_val_split(targets, snrs, 0.25, seed=42)

    np.testing.assert_array_equal(train_a, train_b)
    np.testing.assert_array_equal(val_a, val_b)
    assert set(train_a).isdisjoint(val_a)
    assert set(train_a) | set(val_a) == set(range(len(targets)))


def test_stratified_split_preserves_each_class_snr_stratum():
    targets = np.repeat([0, 1], 12)
    snrs = np.tile(np.repeat([-2, 2], 6), 2)

    train, val = stratified_train_val_split(targets, snrs, 1 / 3, seed=7)

    for target in [0, 1]:
        for snr in [-2, 2]:
            stratum = set(np.flatnonzero((targets == target) & (snrs == snr)))
            assert len(stratum & set(train)) == 4
            assert len(stratum & set(val)) == 2


def test_stratified_split_changes_with_seed():
    targets = np.repeat([0, 1], 20)
    snrs = np.tile(np.repeat([-2, 2], 10), 2)

    _, val_a = stratified_train_val_split(targets, snrs, 0.2, seed=1)
    _, val_b = stratified_train_val_split(targets, snrs, 0.2, seed=2)

    assert not np.array_equal(val_a, val_b)


def test_stratified_split_rejects_negative_seed_with_data_validation_error():
    with pytest.raises(DataValidationError, match="seed"):
        stratified_train_val_split(
            np.array([0, 0]),
            np.array([0, 0]),
            val_ratio=0.5,
            seed=-1,
        )


@pytest.mark.parametrize("val_ratio", [0, 1, -0.1, 1.1, True, "0.1"])
def test_stratified_split_rejects_invalid_ratio(val_ratio):
    with pytest.raises(ValueError, match="val_ratio"):
        stratified_train_val_split(np.array([0, 0]), np.array([0, 0]), val_ratio, 1)


@pytest.mark.parametrize(
    ("targets", "snrs", "match"),
    [
        (np.array([[0, 0]]), np.array([0, 0]), "one-dimensional"),
        (np.array([0, 0]), np.array([[0, 0]]), "one-dimensional"),
        (np.array([0]), np.array([0, 0]), "same length"),
        (np.array([], dtype=int), np.array([], dtype=float), "non-empty"),
        (np.array([0, 0]), np.array([0, np.nan]), "finite"),
    ],
)
def test_stratified_split_rejects_invalid_arrays(targets, snrs, match):
    with pytest.raises(ValueError, match=match):
        stratified_train_val_split(targets, snrs, 0.5, 1)


def test_stratified_split_rejects_stratum_too_small_for_both_splits():
    with pytest.raises(ValueError, match="at least 2"):
        stratified_train_val_split(
            np.array([0, 0, 1]),
            np.array([-2, -2, 2]),
            0.5,
            seed=1,
        )


def test_stratified_split_rejects_ratio_that_empties_a_stratum():
    with pytest.raises(ValueError, match="empty"):
        stratified_train_val_split(
            np.array([0, 0, 0]),
            np.array([-2, -2, -2]),
            val_ratio=0.1,
            seed=1,
        )
