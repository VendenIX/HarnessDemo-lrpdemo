"""Imagenette-320 datasets and loaders on the official train/val split.

Data: ``data/imagenette2-320/{train,val}/<wnid>/*.JPEG`` (``scripts/download_data.py``).
Root override: environment variable ``LRPDEMO_DATA`` (path to the ``imagenette2-320`` dir).

Classes are ordered by wnid (ImageFolder order), i.e. :data:`lrpdemo.classes.IMAGENETTE_WNIDS`;
label ``i`` maps to ImageNet-1k logit ``IMAGENET_INDICES[i]``.

Two transform families, applied to the same underlying (sorted) image list:

* LeNet (64x64): resize shorter side to 64, center crop 64, normalize with
  :data:`LENET_MEAN` / :data:`LENET_STD`. Training may add random-resized crop + flip.
* VGG (224x224): resize 256, center crop 224, ImageNet mean/std.

LeNet normalization stats: per-channel mean and std of all pixels of the 9469 *train*
images after ``Resize(64) + CenterCrop(64) + ToTensor`` (values in [0, 1]), computed by
:func:`compute_channel_stats` (exact two-pass over the whole train split, float64).
"""

from __future__ import annotations

import os
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from lrpdemo.classes import IMAGENET_INDICES, IMAGENETTE_NAMES, IMAGENETTE_WNIDS

Split = Literal["train", "val"]
Kind = Literal["lenet", "vgg"]

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "imagenette2-320"

NUM_CLASSES = 10
NUM_TRAIN = 9469
NUM_VAL = 3925

LENET_SIZE = 64
VGG_SIZE = 224
VGG_RESIZE = 256

# Computed by compute_channel_stats() on the train split at 64x64 (see module docstring).
LENET_MEAN: tuple[float, float, float] = (0.4667, 0.4589, 0.4303)
LENET_STD: tuple[float, float, float] = (0.2681, 0.2643, 0.2873)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

WNID_TO_IMAGENET_INDEX: dict[str, int] = dict(zip(IMAGENETTE_WNIDS, IMAGENET_INDICES, strict=True))
LABEL_TO_IMAGENET_INDEX: tuple[int, ...] = IMAGENET_INDICES

NUM_FIXED_VAL_IMAGES = 12


def data_dir(root: str | os.PathLike[str] | None = None) -> Path:
    """Directory holding ``train/`` and ``val/`` (argument > ``LRPDEMO_DATA`` > default)."""
    if root is not None:
        return Path(root)
    env = os.environ.get("LRPDEMO_DATA")
    return Path(env) if env else DEFAULT_DATA_DIR


def data_available(root: str | os.PathLike[str] | None = None) -> bool:
    d = data_dir(root)
    return (d / "train").is_dir() and (d / "val").is_dir()


# --------------------------------------------------------------------------- transforms


def lenet_base_transform() -> transforms.Compose:
    """Resize + center crop to 64x64, to tensor in [0, 1] (no normalization)."""
    return transforms.Compose(
        [
            transforms.Resize(LENET_SIZE),
            transforms.CenterCrop(LENET_SIZE),
            transforms.ToTensor(),
        ]
    )


def lenet_transform(train: bool = False, augment: bool = True) -> transforms.Compose:
    """LeNet input transform (3x64x64, normalized with LENET_MEAN/STD).

    ``train and augment``: RandomResizedCrop(64, scale=(0.35, 1)) + horizontal flip.
    Otherwise deterministic: Resize(64) + CenterCrop(64).
    """
    if train and augment:
        geo: list = [
            transforms.RandomResizedCrop(LENET_SIZE, scale=(0.35, 1.0)),
            transforms.RandomHorizontalFlip(),
        ]
    else:
        geo = [transforms.Resize(LENET_SIZE), transforms.CenterCrop(LENET_SIZE)]
    return transforms.Compose(
        [*geo, transforms.ToTensor(), transforms.Normalize(LENET_MEAN, LENET_STD)]
    )


def vgg_transform() -> transforms.Compose:
    """VGG-16 input transform: Resize(256) + CenterCrop(224), ImageNet mean/std (3x224x224)."""
    return transforms.Compose(
        [
            transforms.Resize(VGG_RESIZE),
            transforms.CenterCrop(VGG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def get_transform(kind: Kind, train: bool = False, augment: bool = True) -> transforms.Compose:
    if kind == "lenet":
        return lenet_transform(train=train, augment=augment)
    if kind == "vgg":
        return vgg_transform()
    raise ValueError(f"unknown transform kind {kind!r}")


def denormalize(x: torch.Tensor, kind: Kind) -> torch.Tensor:
    """Undo the normalization of ``kind`` (for display); works on CxHxW or NxCxHxW."""
    mean, std = (LENET_MEAN, LENET_STD) if kind == "lenet" else (IMAGENET_MEAN, IMAGENET_STD)
    shape = (3, 1, 1) if x.dim() == 3 else (1, 3, 1, 1)
    m = torch.tensor(mean, dtype=x.dtype, device=x.device).view(shape)
    s = torch.tensor(std, dtype=x.dtype, device=x.device).view(shape)
    return x * s + m


# --------------------------------------------------------------------------- datasets


def get_dataset(
    split: Split,
    kind: Kind = "lenet",
    train_transform: bool | None = None,
    augment: bool = True,
    root: str | os.PathLike[str] | None = None,
    transform=None,
) -> datasets.ImageFolder:
    """ImageFolder on ``split`` with the ``kind`` transform (or an explicit ``transform``).

    ``train_transform`` defaults to ``split == "train"`` (augmentation only on train).
    Classes are checked against IMAGENETTE_WNIDS.
    """
    d = data_dir(root) / split
    if not d.is_dir():
        raise FileNotFoundError(f"{d} missing: run `python scripts/download_data.py`")
    if transform is None:
        is_train = (split == "train") if train_transform is None else train_transform
        transform = get_transform(kind, train=is_train, augment=augment)
    ds = datasets.ImageFolder(str(d), transform=transform)
    if tuple(ds.classes) != IMAGENETTE_WNIDS:
        raise RuntimeError(f"unexpected classes in {d}: {ds.classes}")
    return ds


# --------------------------------------------------------------------------- loaders


def seed_worker(worker_id: int) -> None:
    """Seed numpy/random in each worker from torch's per-worker seed (generator-derived)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class _PrivateRNGIter:
    """Iterator wrapper for ``num_workers=0``: each batch is fetched under a private
    torch/random/numpy RNG state (seeded once per epoch), then the caller's global state is
    restored. Augmentations are thus reproducible and independent of what else uses the
    global RNG (model init, dropout) between batches."""

    def __init__(self, it, seed: int) -> None:
        self._it = it
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self._torch_state = torch.get_rng_state()
        self._py_state = random.Random(seed).getstate()
        self._np_state = np.random.RandomState(seed % 2**32).get_state()

    def __iter__(self):
        return self

    def __len__(self) -> int:
        return len(self._it)

    def __next__(self):
        saved = (torch.get_rng_state(), random.getstate(), np.random.get_state())
        torch.set_rng_state(self._torch_state)
        random.setstate(self._py_state)
        np.random.set_state(self._np_state)
        try:
            return next(self._it)
        finally:
            self._torch_state = torch.get_rng_state()
            self._py_state = random.getstate()
            self._np_state = np.random.get_state()
            torch.set_rng_state(saved[0])
            random.setstate(saved[1])
            np.random.set_state(saved[2])


class SeededDataLoader(DataLoader):
    """DataLoader whose order *and* random augmentations depend only on its generator.

    With workers, torch derives each worker's seed from ``generator`` (plus
    :func:`seed_worker` for numpy/random). With ``num_workers=0`` the main process is the
    worker: each epoch draws a seed from ``generator`` and fetches batches under a private RNG
    stream (:class:`_PrivateRNGIter`), leaving the global RNG untouched. Successive epochs
    differ; the augmentations of a given seed differ between ``num_workers=0`` and ``>0``.
    """

    def __iter__(self):
        if self.num_workers > 0:
            return super().__iter__()
        it = super().__iter__()
        # torch already drew this per-epoch seed from ``generator`` (the one workers would
        # get): reusing it keeps the order identical to the multi-worker case.
        return _PrivateRNGIter(it, int(it._base_seed))


def make_loader(
    dataset: Dataset,
    batch_size: int = 64,
    shuffle: bool = False,
    seed: int = 0,
    num_workers: int = 4,
    pin_memory: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """Seeded DataLoader: for a fixed ``num_workers``, same ``seed`` -> same order and same
    random augmentations (also with ``num_workers=0``, see :class:`SeededDataLoader`).
    Order alone does not depend on ``num_workers``."""
    g = torch.Generator()
    g.manual_seed(seed)
    return SeededDataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=g,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=False,
    )


def get_loaders(
    kind: Kind = "lenet",
    batch_size: int = 64,
    seed: int = 0,
    num_workers: int = 4,
    augment: bool = True,
    root: str | os.PathLike[str] | None = None,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """(train loader shuffled + augmented, val loader in sorted order), both seeded by
    ``seed`` (same seed and ``num_workers`` -> same order and augmentations)."""
    train = get_dataset("train", kind, augment=augment, root=root)
    val = get_dataset("val", kind, root=root)
    return (
        make_loader(train, batch_size, True, seed, num_workers, pin_memory),
        make_loader(val, batch_size, False, seed, num_workers, pin_memory),
    )


# --------------------------------------------------------------------------- fixed images


def select_fixed_indices(
    targets: Sequence[int], n: int = NUM_FIXED_VAL_IMAGES, num_classes: int = NUM_CLASSES
) -> list[int]:
    """Round-robin over classes on a sorted sample list: rank-0 image of each class, then
    rank-1 image of classes 0, 1, ... until ``n`` indices. Returned in ascending order."""
    per_class: list[list[int]] = [[] for _ in range(num_classes)]
    for i, t in enumerate(targets):
        per_class[t].append(i)
    chosen: list[int] = []
    rank = 0
    while len(chosen) < n:
        added = False
        for c in range(num_classes):
            if rank < len(per_class[c]) and len(chosen) < n:
                chosen.append(per_class[c][rank])
                added = True
        if not added:
            break
        rank += 1
    return sorted(chosen)


def fixed_val_indices(root: str | os.PathLike[str] | None = None) -> list[int]:
    """The 12 fixed validation indices (into the sorted val ImageFolder, same for all kinds)."""
    ds = get_dataset("val", "lenet", root=root)
    return select_fixed_indices(ds.targets)


def fixed_val_images(
    root: str | os.PathLike[str] | None = None,
) -> list[tuple[int, Path, int]]:
    """``(val_index, path, label)`` of the 12 fixed validation images."""
    ds = get_dataset("val", "lenet", root=root)
    return [(i, Path(ds.samples[i][0]), ds.samples[i][1]) for i in select_fixed_indices(ds.targets)]


def fixed_val_subset(kind: Kind, root: str | os.PathLike[str] | None = None) -> Subset:
    """The 12 fixed validation images with the ``kind`` (eval) transform, in index order."""
    ds = get_dataset("val", kind, root=root)
    return Subset(ds, select_fixed_indices(ds.targets))


def class_name(label: int) -> str:
    return IMAGENETTE_NAMES[label]


# --------------------------------------------------------------------------- stats


def compute_channel_stats(
    root: str | os.PathLike[str] | None = None,
    batch_size: int = 256,
    num_workers: int = 4,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Exact per-channel mean/std over all train pixels after lenet_base_transform()."""
    ds = get_dataset("train", root=root, transform=lenet_base_transform())
    loader = make_loader(ds, batch_size=batch_size, num_workers=num_workers)
    s = torch.zeros(3, dtype=torch.float64)
    s2 = torch.zeros(3, dtype=torch.float64)
    n = 0
    for x, _ in loader:
        x = x.double()
        s += x.sum(dim=(0, 2, 3))
        s2 += (x * x).sum(dim=(0, 2, 3))
        n += x.shape[0] * x.shape[2] * x.shape[3]
    mean = s / n
    std = (s2 / n - mean * mean).sqrt()
    return tuple(mean.tolist()), tuple(std.tolist())


if __name__ == "__main__":
    m, sd = compute_channel_stats()
    print("mean", [round(v, 4) for v in m], "std", [round(v, 4) for v in sd])
