"""Training and evaluation helpers for the LeNet-5 / VGG-16 comparison.

Checkpoint selection rule (fixed in advance): the model after the last epoch is kept; the val
split is never used for selection or early stopping.
"""

from __future__ import annotations

import os
import random
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def enable_determinism() -> None:
    """Deterministic (bitwise reproducible on the same machine) cuDNN/cuBLAS kernels.

    Sets ``CUBLAS_WORKSPACE_CONFIG`` if unset; call before the first CUDA op so cuBLAS sees it.
    Any op without a deterministic implementation then raises (warn_only=False).
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Top-1 accuracy (fraction in [0, 1]) of ``logits`` (N x C) against ``targets`` (N)."""
    if logits.shape[0] != targets.shape[0]:
        raise ValueError("logits and targets have different lengths")
    if logits.shape[0] == 0:
        raise ValueError("empty batch")
    return (logits.argmax(dim=1) == targets).float().mean().item()


def majority_class(targets: Iterable[int]) -> int:
    """Most frequent label (ties broken by the smallest label)."""
    counts = Counter(int(t) for t in targets)
    if not counts:
        raise ValueError("no targets")
    best = max(counts.values())
    return min(k for k, v in counts.items() if v == best)


def constant_accuracy(label: int, targets: Sequence[int]) -> float:
    """Accuracy of always predicting ``label``."""
    return sum(int(t) == label for t in targets) / len(targets)


def per_class_accuracy(
    preds: torch.Tensor, targets: torch.Tensor, num_classes: int
) -> list[float]:
    out = []
    for c in range(num_classes):
        m = targets == c
        out.append((preds[m] == c).float().mean().item() if m.any() else float("nan"))
    return out


def train_one_epoch(
    model: nn.Module,
    loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> tuple[float, float]:
    """One pass over ``loader``; returns (mean loss, train accuracy) over seen samples.
    ``scheduler`` (if given) is stepped after every batch."""
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    tot_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        tot_loss += loss.item() * x.shape[0]
        correct += (logits.argmax(1) == y).sum().item()
        n += x.shape[0]
    return tot_loss / n, correct / n


@torch.no_grad()
def predict(
    model: nn.Module, loader: Iterable, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """(predictions, targets) on CPU over the whole ``loader``, model in eval mode."""
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        preds.append(logits.argmax(1).cpu())
        targets.append(y.cpu())
    return torch.cat(preds), torch.cat(targets)
