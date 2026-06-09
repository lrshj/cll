import numpy as np
import pandas as pd
import torch
from pathlib import Path
from time import perf_counter
from torch.utils.data import ConcatDataset
from omegaconf import OmegaConf
from dataclasses import asdict
import platform

from amr_cil.engine.checkpoint import load_checkpoint, save_checkpoint
from amr_cil.engine.evaluator import evaluate
from amr_cil.engine.factories import (
    build_loader,
    build_optimizer,
    build_scheduler,
)
from amr_cil.engine.trainer import train_epoch
from amr_cil.metrics.accuracy import average_incremental_accuracy, final_accuracy
from amr_cil.metrics.forgetting import average_forgetting
from amr_cil.reporting.recorder import RunRecorder


class AccuracyMatrix:
    def __init__(self, num_tasks: int) -> None:
        if not isinstance(num_tasks, int) or isinstance(num_tasks, bool) or num_tasks <= 0:
            raise ValueError("num_tasks must be a positive integer")
        self.values = np.full((num_tasks, num_tasks), np.nan, dtype=np.float64)

    def record(self, train_task: int, test_task: int, accuracy: float) -> None:
        size = len(self.values)
        if not 0 <= train_task < size or not 0 <= test_task < size:
            raise ValueError("task index is outside the accuracy matrix")
        if test_task > train_task:
            raise ValueError("cannot record a future unseen test task")
        if not 0 <= accuracy <= 1:
            raise ValueError("accuracy must be in [0, 1]")
        self.values[train_task, test_task] = accuracy


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def run_cil_experiment(
    cfg,
    experiences,
    model,
    method,
    protocol,
    output_dir: str | Path,
) -> dict:
    experiences = tuple(experiences)
    if not experiences:
        raise ValueError("experiences must not be empty")
    output_dir = Path(output_dir)
    recorder = RunRecorder(output_dir)
    checkpoints = output_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True),
        encoding="utf-8",
    )
    recorder.write_json("protocol.json", asdict(protocol))

    device = resolve_device(cfg.device)
    recorder.write_json(
        "environment.json",
        {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
        },
    )
    model.to(device)
    matrix = AccuracyMatrix(len(experiences))
    task_rows: list[dict] = []
    training_rows: list[dict] = []
    cumulative_train_datasets = []

    for task_id, experience in enumerate(experiences):
        if task_id > 0 and cfg.head.name == "dynamic":
            expansion = model.expand_classes(experience.new_classes)
            method.on_model_expanded(
                expansion=expansion,
                model=model,
                task_id=task_id,
            )

        cumulative_train_datasets.append(experience.train_dataset)
        train_dataset = (
            ConcatDataset(cumulative_train_datasets)
            if method.capabilities.can_access_seen_training_data
            else experience.train_dataset
        )
        train_loader = build_loader(
            train_dataset,
            cfg,
            shuffle=True,
            seed=cfg.seed + task_id,
        )
        current_train_loader = build_loader(
            experience.train_dataset,
            cfg,
            shuffle=False,
            seed=cfg.seed,
        )
        val_current_loader = build_loader(
            experience.val_current_dataset, cfg, False, cfg.seed
        )
        val_seen_loader = build_loader(experience.val_seen_dataset, cfg, False, cfg.seed)
        optimizer = build_optimizer(cfg, model)
        scheduler = build_scheduler(cfg, optimizer)
        method.before_task(
            model=model,
            task_id=task_id,
            new_class_ids=experience.new_classes,
            seen_class_ids=experience.seen_classes,
        )

        best_accuracy = -1.0
        epochs_without_improvement = 0
        best_path = checkpoints / f"task_{task_id + 1:02d}_best.pt"
        started = perf_counter()
        for epoch in range(cfg.training.epochs_per_task):
            losses = train_epoch(model, method, train_loader, optimizer, device)
            val_current = evaluate(model, val_current_loader, device)
            val_seen = evaluate(model, val_seen_loader, device)
            training_rows.append(
                {
                    "task_id": task_id,
                    "epoch": epoch + 1,
                    "val_current_accuracy": val_current["accuracy"],
                    "val_seen_accuracy": val_seen["accuracy"],
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    **losses,
                }
            )
            if val_seen["accuracy"] > best_accuracy:
                best_accuracy = val_seen["accuracy"]
                epochs_without_improvement = 0
                save_checkpoint(
                    best_path,
                    model,
                    method.state_dict(),
                    task_id,
                    protocol.dataset_fingerprint,
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                )
            else:
                epochs_without_improvement += 1
            scheduler.step()
            if (
                cfg.training.early_stopping.enabled
                and epochs_without_improvement >= cfg.training.early_stopping.patience
            ):
                break

        payload = load_checkpoint(
            best_path,
            model,
            expected_protocol_fingerprint=protocol.dataset_fingerprint,
        )
        method.load_state_dict(payload["method"])
        method.after_task(
            model=model,
            current_train_loader=current_train_loader,
            device=device,
            task_id=task_id,
            seen_class_ids=experience.seen_classes,
        )
        training_seconds = perf_counter() - started

        for test_task in range(task_id + 1):
            test_loader = build_loader(
                experiences[test_task].test_current_dataset,
                cfg,
                False,
                cfg.seed,
            )
            result = evaluate(model, test_loader, device)
            matrix.record(task_id, test_task, result["accuracy"])
        current_result = evaluate(
            model,
            build_loader(experience.test_current_dataset, cfg, False, cfg.seed),
            device,
        )
        inference_started = perf_counter()
        seen_result = evaluate(
            model,
            build_loader(experience.test_seen_dataset, cfg, False, cfg.seed),
            device,
        )
        inference_seconds = perf_counter() - inference_started
        old_accuracy = None
        if task_id > 0:
            old_dataset = ConcatDataset(
                [item.test_current_dataset for item in experiences[:task_id]]
            )
            old_accuracy = evaluate(
                model,
                build_loader(old_dataset, cfg, False, cfg.seed),
                device,
            )["accuracy"]
        task_rows.append(
            {
                "task_id": task_id,
                "new_classes": list(experience.new_classes),
                "seen_classes": list(experience.seen_classes),
                "current_accuracy": current_result["accuracy"],
                "old_accuracy": old_accuracy,
                "seen_accuracy": seen_result["accuracy"],
                "per_snr_accuracy": seen_result["per_snr_accuracy"],
                "training_seconds": training_seconds,
                "inference_seconds": inference_seconds,
                "epochs_completed": epoch + 1,
                "best_val_seen_accuracy": best_accuracy,
                "last_losses": losses,
                "forgetting": average_forgetting(
                    matrix.values[: task_id + 1, : task_id + 1]
                ),
                **_memory_metrics(method),
            }
        )
        save_checkpoint(
            checkpoints / f"task_{task_id + 1:02d}_complete.pt",
            model,
            method.state_dict(),
            task_id,
            protocol.dataset_fingerprint,
        )
        _persist_results(recorder, matrix, task_rows, training_rows)

    save_checkpoint(
        checkpoints / "final.pt",
        model,
        method.state_dict(),
        len(experiences) - 1,
        protocol.dataset_fingerprint,
    )
    summary = {
        "method": cfg.method.name,
        "head": cfg.head.name,
        "seed": cfg.seed,
        "num_tasks": len(experiences),
        "average_incremental_accuracy": average_incremental_accuracy(matrix.values),
        "final_accuracy": final_accuracy(matrix.values),
        "forgetting": average_forgetting(matrix.values),
    }
    recorder.write_json("summary.json", summary)
    return summary


def _persist_results(
    recorder,
    matrix: AccuracyMatrix,
    task_rows: list[dict],
    training_rows: list[dict],
) -> None:
    pd.DataFrame(matrix.values).to_csv(
        recorder.output_dir / "accuracy_matrix.csv",
        index=False,
    )
    recorder.write_json("task_metrics.json", {"tasks": task_rows})
    recorder.write_csv("training_log.csv", training_rows)


def _memory_metrics(method) -> dict[str, int]:
    memory = getattr(method, "memory", None)
    if memory is None:
        return {"memory_samples": 0, "memory_bytes": 0}
    total_bytes = 0
    for item in memory.items:
        total_bytes += item.iq.numel() * item.iq.element_size()
        if item.logits is not None:
            total_bytes += item.logits.numel() * item.logits.element_size()
    return {"memory_samples": len(memory), "memory_bytes": total_bytes}
