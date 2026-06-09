import pandas as pd


def summarize_runs(runs: list[dict]) -> pd.DataFrame:
    if not runs:
        raise ValueError("runs must not be empty")
    frame = pd.DataFrame(runs)
    required = {"method", "head", "final_accuracy", "forgetting"}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"runs are missing required fields: {sorted(missing)}")
    grouped = (
        frame.groupby(["method", "head"])[["final_accuracy", "forgetting"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    grouped.columns = [
        left if not right else f"{left}_{right}"
        for left, right in grouped.columns.to_flat_index()
    ]
    return grouped
