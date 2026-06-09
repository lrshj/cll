from collections.abc import Mapping, Sequence

import torch

from amr_cil.data.types import SignalBatch


def to_signal_batch(raw_batch, device: torch.device) -> SignalBatch:
    if isinstance(raw_batch, SignalBatch):
        return raw_batch.to(device)
    if isinstance(raw_batch, Mapping):
        return SignalBatch(
            iq=raw_batch["iq"].to(device),
            targets=raw_batch["targets"].to(device),
            snrs=raw_batch["snrs"].to(device),
            sample_ids=raw_batch["sample_ids"].to(device),
        )
    if isinstance(raw_batch, Sequence) and len(raw_batch) == 4:
        iq, targets, snrs, sample_ids = raw_batch
        return SignalBatch(
            iq=iq.to(device),
            targets=targets.to(device),
            snrs=snrs.to(device),
            sample_ids=sample_ids.to(device),
        )
    raise TypeError("batch must be SignalBatch, mapping, or four-item sequence")


def train_epoch(model, method, loader, optimizer, device) -> dict[str, float]:
    model.train()
    totals: dict[str, float] = {}
    steps = 0
    for raw_batch in loader:
        current = to_signal_batch(raw_batch, device)
        prepared = method.prepare_batch(current, model=model, device=device)
        optimizer.zero_grad(set_to_none=True)
        result = method.compute_loss(prepared, model=model, device=device)
        result.total.backward()
        method.modify_gradients(model=model, optimizer=optimizer)
        optimizer.step()
        method.after_update(prepared, model=model, device=device)
        for name, value in result.components.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach())
        steps += 1
    if steps == 0:
        raise ValueError("training loader must not be empty")
    return {name: total / steps for name, total in totals.items()}
