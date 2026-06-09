def validate_replay_fairness(er_capacity: int, derpp_capacity: int) -> None:
    if er_capacity != derpp_capacity:
        raise ValueError("ER and DER++ must use the same memory capacity")
