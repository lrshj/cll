import numpy as np
import pytest

from amr_cil.data.protocol import DataProtocol
from amr_cil.data.types import SignalArrays
from amr_cil.scenarios.class_incremental import ClassIncrementalScenario
from amr_cil.utils.errors import DataValidationError


def make_arrays(sample_id_offset: int = 0) -> SignalArrays:
    targets = np.repeat([0, 1, 2, 3], 6)
    return SignalArrays(
        iq=np.zeros((24, 2, 16), dtype=np.float32),
        targets=targets,
        snrs=np.tile([-6, 0, 6], 8).astype(np.float32),
        sample_ids=np.arange(sample_id_offset, sample_id_offset + 24),
    )


def make_protocol(tasks=(("BPSK", "QPSK"), ("8PSK", "PAM4"))) -> DataProtocol:
    return DataProtocol(
        train_indices=tuple(
            index for index in range(24) if index % 6 < 4
        ),
        val_indices=tuple(
            index for index in range(24) if index % 6 >= 4
        ),
        test_indices=tuple(range(24)),
        train_dataset_size=24,
        test_dataset_size=24,
        class_mapping={"BPSK": 0, "QPSK": 1, "8PSK": 2, "PAM4": 3},
        tasks=tasks,
        dataset_fingerprint="synthetic",
    )


def test_each_experience_trains_only_new_classes_and_evaluates_seen_classes():
    scenario = ClassIncrementalScenario(
        train_arrays=make_arrays(),
        test_arrays=make_arrays(sample_id_offset=24),
        protocol=make_protocol(),
    )

    first, second = tuple(scenario.experiences())

    assert first.task_id == 0
    assert first.new_classes == (0, 1)
    assert first.seen_classes == (0, 1)
    assert set(first.train_dataset.targets()) == {0, 1}
    assert set(second.train_dataset.targets()) == {2, 3}
    assert set(second.val_current_dataset.targets()) == {2, 3}
    assert set(second.val_seen_dataset.targets()) == {0, 1, 2, 3}
    assert set(second.test_current_dataset.targets()) == {2, 3}
    assert set(second.test_seen_dataset.targets()) == {0, 1, 2, 3}


def test_scenario_preserves_protocol_index_order_within_each_view():
    scenario = ClassIncrementalScenario(
        train_arrays=make_arrays(),
        test_arrays=make_arrays(sample_id_offset=24),
        protocol=make_protocol(),
    )

    second = tuple(scenario.experiences())[1]

    assert second.train_dataset.indices == (12, 13, 14, 15, 18, 19, 20, 21)
    assert second.val_current_dataset.indices == (16, 17, 22, 23)


def test_scenario_rejects_array_sizes_that_do_not_match_protocol():
    protocol = make_protocol()

    with pytest.raises(DataValidationError, match="train array size"):
        ClassIncrementalScenario(
            train_arrays=make_arrays(),
            test_arrays=make_arrays(sample_id_offset=24),
            protocol=DataProtocol(
                train_indices=tuple(range(23)),
                val_indices=(),
                test_indices=tuple(range(24)),
                train_dataset_size=23,
                test_dataset_size=24,
                class_mapping=protocol.class_mapping,
                tasks=protocol.tasks,
                dataset_fingerprint=protocol.dataset_fingerprint,
            ),
        )


def test_scenario_rejects_task_without_samples_in_any_required_view():
    train = make_arrays()
    test = make_arrays(sample_id_offset=24)
    train.targets[train.targets == 3] = 2

    with pytest.raises(DataValidationError, match="PAM4.*train"):
        ClassIncrementalScenario(
            train_arrays=train,
            test_arrays=test,
            protocol=make_protocol(),
        )
