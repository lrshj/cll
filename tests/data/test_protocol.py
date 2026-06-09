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
        test_indices=(0, 1),
        train_dataset_size=5,
        test_dataset_size=2,
        class_mapping={"BPSK": 0, "QPSK": 1},
        tasks=(("BPSK",), ("QPSK",)),
        dataset_fingerprint=fingerprint,
    )


def test_protocol_save_load_round_trip(tmp_path):
    path = tmp_path / "nested" / "protocol.json"
    protocol = make_protocol()

    save_protocol(protocol, path)
    loaded = load_protocol(path, expected_fingerprint="abc")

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
        ("train_indices", (0, 5), "out of range"),
        ("test_indices", (0, 2), "out of range"),
        ("val_indices", (2, 3), "overlap"),
    ],
)
def test_protocol_rejects_invalid_indices(field, value, match):
    values = {
        "train_indices": (0, 1, 2),
        "val_indices": (3, 4),
        "test_indices": (0, 1),
    }
    values[field] = value
    protocol = DataProtocol(
        **values,
        train_dataset_size=5,
        test_dataset_size=2,
        class_mapping={"BPSK": 0, "QPSK": 1},
        tasks=(("BPSK",), ("QPSK",)),
        dataset_fingerprint="abc",
    )

    with pytest.raises(ValueError, match=match):
        protocol.validate()


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("train_indices", (0, 1), "train.*complete"),
        ("test_indices", (0,), "test.*complete"),
    ],
)
def test_protocol_rejects_missing_dataset_indices(field, value, match):
    values = {
        "train_indices": (0, 1, 2),
        "val_indices": (3, 4),
        "test_indices": (0, 1),
    }
    values[field] = value
    protocol = DataProtocol(
        **values,
        train_dataset_size=5,
        test_dataset_size=2,
        class_mapping={"BPSK": 0, "QPSK": 1},
        tasks=(("BPSK",), ("QPSK",)),
        dataset_fingerprint="abc",
    )

    with pytest.raises(ValueError, match=match):
        protocol.validate()


def test_save_protocol_always_rejects_out_of_range_indices(tmp_path):
    protocol = DataProtocol(
        train_indices=(0, 5),
        val_indices=(1,),
        test_indices=(0,),
        train_dataset_size=5,
        test_dataset_size=1,
        class_mapping={"BPSK": 0},
        tasks=(("BPSK",),),
        dataset_fingerprint="abc",
    )

    with pytest.raises(ValueError, match="out of range"):
        save_protocol(protocol, tmp_path / "protocol.json")


def test_load_protocol_always_rejects_out_of_range_indices(tmp_path):
    path = tmp_path / "protocol.json"
    path.write_text(
        """
{
  "train_indices": [0, 5],
  "val_indices": [1],
  "test_indices": [0],
  "train_dataset_size": 5,
  "test_dataset_size": 1,
  "class_mapping": {"BPSK": 0},
  "tasks": [["BPSK"]],
  "dataset_fingerprint": "abc"
}
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="out of range"):
        load_protocol(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("train_dataset_size", -1),
        ("train_dataset_size", True),
        ("test_dataset_size", -1),
        ("test_dataset_size", 1.5),
    ],
)
def test_protocol_rejects_invalid_dataset_sizes(field, value):
    values = {
        "train_dataset_size": 5,
        "test_dataset_size": 2,
    }
    values[field] = value

    protocol = DataProtocol(
        train_indices=(0,),
        val_indices=(1,),
        test_indices=(0,),
        **values,
        class_mapping={"BPSK": 0},
        tasks=(("BPSK",),),
        dataset_fingerprint="abc",
    )

    with pytest.raises(ValueError, match=field):
        protocol.validate()


def test_protocol_rejects_invalid_mapping_or_tasks():
    duplicate_mapping = DataProtocol(
        train_indices=(0,),
        val_indices=(1,),
        test_indices=(0,),
        train_dataset_size=2,
        test_dataset_size=1,
        class_mapping={"BPSK": 0, "QPSK": 0},
        tasks=(("BPSK",), ("QPSK",)),
        dataset_fingerprint="abc",
    )
    duplicate_task_class = DataProtocol(
        train_indices=(0,),
        val_indices=(1,),
        test_indices=(0,),
        train_dataset_size=2,
        test_dataset_size=1,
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
        test_indices=(0,),
        train_dataset_size=2,
        test_dataset_size=1,
        class_mapping={"BPSK": 0, "QPSK": 1, "WBFM": 2},
        tasks=(("BPSK",), ("QPSK",)),
        dataset_fingerprint="abc",
    )

    protocol.validate()


def test_protocol_rejects_task_class_missing_from_mapping():
    protocol = DataProtocol(
        train_indices=(0,),
        val_indices=(1,),
        test_indices=(0,),
        train_dataset_size=2,
        test_dataset_size=1,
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
