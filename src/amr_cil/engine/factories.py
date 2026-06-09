import hydra
import torch
from torch.utils.data import DataLoader

from amr_cil.data.dataset import collate_signal_batch
from amr_cil.data.protocol import DataProtocol
from amr_cil.models.cnn1d import CNN1D


def protocol_class_ids(protocol: DataProtocol) -> tuple[int, ...]:
    return tuple(
        protocol.class_mapping[class_name]
        for task in protocol.tasks
        for class_name in task
    )


def build_model(cfg, protocol: DataProtocol, first_task_ids: tuple[int, ...]):
    class_ids = (
        protocol_class_ids(protocol)
        if cfg.head.name == "fixed"
        else tuple(first_task_ids)
    )
    return CNN1D(
        in_channels=cfg.model.in_channels,
        channels=tuple(cfg.model.channels),
        kernel_size=cfg.model.kernel_size,
        feature_dim=cfg.model.feature_dim,
        dropout=cfg.model.dropout,
        class_ids=class_ids,
        head_type=cfg.head.name,
    )


def build_method(cfg):
    return hydra.utils.instantiate(cfg.method.factory)


def build_optimizer(cfg, model):
    if cfg.training.optimizer.name != "adam":
        raise ValueError("the first framework version supports only adam")
    return torch.optim.Adam(
        model.parameters(),
        lr=cfg.training.optimizer.lr,
        weight_decay=cfg.training.optimizer.weight_decay,
    )


def build_scheduler(cfg, optimizer):
    if cfg.training.scheduler.name != "cosine":
        raise ValueError("the first framework version supports only cosine scheduler")
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.training.epochs_per_task,
    )


def build_loader(dataset, cfg, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=shuffle,
        num_workers=cfg.training.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_signal_batch,
        generator=generator,
    )
