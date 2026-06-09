from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: str | Path,
    model,
    method_state: dict,
    task_id: int,
    protocol_fingerprint: str,
    **extra_state: Any,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload = {
        "task_id": task_id,
        "protocol_fingerprint": protocol_fingerprint,
        "model": model.state_dict(),
        "method": method_state,
        **extra_state,
    }
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_checkpoint(
    path: str | Path,
    model,
    expected_protocol_fingerprint: str,
) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("protocol_fingerprint") != expected_protocol_fingerprint:
        raise ValueError("checkpoint protocol fingerprint mismatch")
    model.load_state_dict(payload["model"])
    return payload
