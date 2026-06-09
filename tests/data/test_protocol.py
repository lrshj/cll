from pathlib import Path

import pytest

from amr_cil.data.protocol import (
    DataProtocol,
    fingerprint_files,
    load_protocol,
    save_protocol,
)


def make_protocol(fingerprint: str = "abc") -> DataProtocol:
    return DataProtocol(
        train_indices=(0, 1, 2),
        val_indices=(3, 4),
        test_indices=(5, 6),
        class_mapping={"BPSK": 0, "QPSK": 1},
        tasks=(("BPSK",), ("QPSK",)),
        dataset_fingerprint=fingerprint,
    )


def test_protocol_save_load_round_trip(tmp_path):
    path = tmp_path / "nested" / "protocol.json"
    protocol = make_protocol()

    save_protocol(protocol, path)
    loaded = load_protocol(path, expected_fingerprint="abc", dataset_size=7)

    assert loaded == protocol
    assert path.exists()
    assert not list(path.parent.glob("*.tmp"))


def test_load_protocol_rejects_fingerprint_mismatch(tmp_path):
    path = tmp_path / "protocol.json"
    save_protocol(make_protocol("original"), path)

    with pytest.raises(ValueError, match="fingerprint"):
        load_protocol(path, expected_fingerprint="changed")


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("train_indices", (0, 0), "duplicate"),
        ("val_indices", (3, -1), "non-negative"),
        ("test_indices", (5, 7), "out of range"),
        ("val_indices", (2, 3), "overlap"),
    ],
)
def test_protocol_rejects_invalid_indices(field, value, match):
    values = {
        "train_indices": (0, 1, 2),
        "val_indices": (3, 4),
        "test_indices": (5, 6),
    }
    values[field] = value
    protocol = DataProtocol(
        **values,
        class_mapping={"BPSK": 0, "QPSK": 1},
        tasks=(("BPSK",), ("QPSK",)),
        dataset_fingerprint="abc",
    )

    with pytest.raises(ValueError, match=match):
        protocol.validate(dataset_size=7)


def test_protocol_rejects_invalid_mapping_or_tasks():
    duplicate_mapping = DataProtocol(
        train_indices=(0,),
        val_indices=(1,),
        test_indices=(2,),
        class_mapping={"BPSK": 0, "QPSK": 0},
        tasks=(("BPSK",), ("QPSK",)),
        dataset_fingerprint="abc",
    )
    duplicate_task_class = DataProtocol(
        train_indices=(0,),
        val_indices=(1,),
        test_indices=(2,),
        class_mapping={"BPSK": 0, "QPSK": 1},
        tasks=(("BPSK",), ("BPSK",)),
        dataset_fingerprint="abc",
    )

    with pytest.raises(ValueError, match="mapping"):
        duplicate_mapping.validate()
    with pytest.raises(ValueError, match="task"):
        duplicate_task_class.validate()


def test_protocol_allows_tasks_to_select_a_subset_of_dataset_classes():
    protocol = DataProtocol(
        train_indices=(0,),
        val_indices=(1,),
        test_indices=(2,),
        class_mapping={"BPSK": 0, "QPSK": 1, "WBFM": 2},
        tasks=(("BPSK",), ("QPSK",)),
        dataset_fingerprint="abc",
    )

    protocol.validate()


def test_protocol_rejects_task_class_missing_from_mapping():
    protocol = DataProtocol(
        train_indices=(0,),
        val_indices=(1,),
        test_indices=(2,),
        class_mapping={"BPSK": 0},
        tasks=(("BPSK",), ("QPSK",)),
        dataset_fingerprint="abc",
    )

    with pytest.raises(ValueError, match="unknown"):
        protocol.validate()


def test_fingerprint_files_is_stable_across_mapping_order(tmp_path):
    first = tmp_path / "first.npy"
    second = tmp_path / "second.npy"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    fingerprint_a = fingerprint_files({"train": first, "test": second})
    fingerprint_b = fingerprint_files({"test": second, "train": first})

    assert fingerprint_a == fingerprint_b
    assert len(fingerprint_a) == 64


def test_fingerprint_files_changes_when_file_changes(tmp_path):
    path = tmp_path / "data.npy"
    path.write_bytes(b"before")
    before = fingerprint_files({"data": path})

    path.write_bytes(b"after")
    after = fingerprint_files({"data": path})

    assert before != after


def test_fingerprint_files_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        fingerprint_files({"train": Path(tmp_path / "missing.npy")})
