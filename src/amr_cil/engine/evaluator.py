from collections import defaultdict

import torch

from amr_cil.engine.trainer import to_signal_batch


@torch.no_grad()
def evaluate(model, loader, device) -> dict[str, object]:
    model.eval()
    correct = 0
    total = 0
    snr_correct: dict[float, int] = defaultdict(int)
    snr_total: dict[float, int] = defaultdict(int)
    class_ids = model.active_class_ids()
    for raw_batch in loader:
        batch = to_signal_batch(raw_batch, device)
        positions = model(batch.iq).argmax(dim=1).tolist()
        predicted = torch.tensor(
            [class_ids[position] for position in positions],
            dtype=batch.targets.dtype,
            device=device,
        )
        matches = predicted.eq(batch.targets)
        correct += int(matches.sum())
        total += len(batch.targets)
        for snr, matched in zip(batch.snrs.tolist(), matches.tolist()):
            snr_correct[float(snr)] += int(matched)
            snr_total[float(snr)] += 1
    if total == 0:
        raise ValueError("evaluation loader must not be empty")
    return {
        "accuracy": correct / total,
        "per_snr_accuracy": {
            snr: snr_correct[snr] / snr_total[snr] for snr in sorted(snr_total)
        },
    }
