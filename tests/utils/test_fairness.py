import pytest

from amr_cil.utils.fairness import validate_replay_fairness


def test_er_and_derpp_must_share_capacity():
    with pytest.raises(ValueError, match="same memory capacity"):
        validate_replay_fairness(er_capacity=1000, derpp_capacity=2000)
