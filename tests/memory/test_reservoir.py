import torch

from amr_cil.memory.reservoir import ReplayItem, ReservoirMemory


def make_item(index: int) -> ReplayItem:
    return ReplayItem(
        iq=torch.tensor([float(index)]),
        target=index % 2,
        snr=0.0,
        sample_id=index,
    )


def test_reservoir_respects_capacity_and_round_trips_state():
    memory = ReservoirMemory(capacity=3, seed=42)
    for index in range(10):
        memory.add(make_item(index))

    restored = ReservoirMemory(capacity=3, seed=0)
    restored.load_state_dict(memory.state_dict())

    assert len(memory) == 3
    assert restored.seen == 10
    assert [item.sample_id for item in restored.items] == [
        item.sample_id for item in memory.items
    ]
    assert [item.sample_id for item in restored.sample(2)] == [
        item.sample_id for item in memory.sample(2)
    ]


def test_reservoir_ignores_repeated_sample_ids_across_epochs():
    memory = ReservoirMemory(capacity=10, seed=42)

    assert memory.add(make_item(1)) is True
    assert memory.add(make_item(1)) is False

    assert memory.seen == 1
    assert len(memory) == 1


def test_reservoir_sample_is_bounded_by_available_items():
    memory = ReservoirMemory(capacity=10, seed=42)
    memory.add(make_item(1))

    assert len(memory.sample(100)) == 1
