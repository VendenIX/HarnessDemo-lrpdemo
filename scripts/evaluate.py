"""Top-1 on the 3925 official val images: LeNet-5 (checkpoint), majority class (from TRAIN
label counts), restricted VGG-16 (224, argmax over the 10 sliced logits, i.e. the
ImageNet logits of the 10 Imagenette classes).

Merges results into the metrics file (default reports/metrics.json). Leak check: most
Imagenette val images come from the ImageNet TRAIN set, on which VGG-16 was trained; top-1 is
also reported on the ImageNet-val-origin subset (filename ``ILSVRC2012_val_*``) and its
complement (``*_imagenet_train_origin``). ``*_top1`` keys stay on the full 3925-image split.

    python scripts/evaluate.py [--checkpoint checkpoints/lenet5.pt] [--skip-vgg]
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import torch

from lrpdemo.classes import IMAGENETTE_NAMES
from lrpdemo.data import NUM_CLASSES, get_dataset, make_loader
from lrpdemo.models import LeNet5, restricted_vgg16
from lrpdemo.train import (
    accuracy,
    constant_accuracy,
    majority_class,
    per_class_accuracy,
    predict,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
N_VAL = 3925
VAL_ORIGIN_PREFIX = "ILSVRC2012_val_"


def _onehot(preds: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Predictions as one-hot logits, so the tested ``accuracy`` can score them."""
    return torch.nn.functional.one_hot(preds, num_classes).float()


def _origin_scores(name: str, preds, targets, val_origin) -> dict[str, float]:
    """Top-1 on the full split and on the ImageNet-val / ImageNet-train origin subsets."""
    logits = _onehot(preds, NUM_CLASSES)
    return {
        f"{name}_top1": accuracy(logits, targets),
        f"{name}_top1_imagenet_val_origin": accuracy(logits[val_origin], targets[val_origin]),
        f"{name}_top1_imagenet_train_origin": accuracy(logits[~val_origin], targets[~val_origin]),
    }


def _named(values: list[float]) -> dict[str, float]:
    return {IMAGENETTE_NAMES[i]: round(v, 4) for i, v in enumerate(values)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "lenet5.pt")
    p.add_argument("--metrics", type=Path, default=ROOT / "reports" / "metrics.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--skip-vgg", action="store_true")
    a = p.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = json.loads(a.metrics.read_text()) if a.metrics.exists() else {}

    # Majority: label counts of the TRAIN split (no image decoding), scored on val.
    train_targets = get_dataset("train", "lenet").targets
    val_ds = get_dataset("val", "lenet")
    assert len(val_ds) == N_VAL, f"expected {N_VAL} val images, got {len(val_ds)}"
    val_origin = torch.tensor(
        [Path(path).name.startswith(VAL_ORIGIN_PREFIX) for path, _ in val_ds.samples]
    )
    maj = majority_class(train_targets)
    m.update(
        n_val=len(val_ds.targets),
        n_imagenet_val_origin=int(val_origin.sum()),
        n_imagenet_train_origin=int((~val_origin).sum()),
        train_class_counts=_named_counts(train_targets),
        val_class_counts=_named_counts(val_ds.targets),
        majority_class=maj,
        majority_class_name=IMAGENETTE_NAMES[maj],
        majority_top1=constant_accuracy(maj, val_ds.targets),
    )
    print(f"majority {IMAGENETTE_NAMES[maj]} top1 {m['majority_top1']:.4f}", flush=True)

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    lenet = LeNet5().to(device)
    lenet.load_state_dict(ck["state_dict"])
    loader = make_loader(val_ds, 256, False, a.seed, a.num_workers, device.type == "cuda")
    preds, t = predict(lenet, loader, device)
    m.update(_origin_scores("lenet5", preds, t, val_origin))
    m["lenet5_per_class"] = _named(per_class_accuracy(preds, t, NUM_CLASSES))
    print(f"lenet5 top1 {m['lenet5_top1']:.4f} "
          f"(val-origin {m['lenet5_top1_imagenet_val_origin']:.4f})", flush=True)

    if not a.skip_vgg:
        vgg_ds = get_dataset("val", "vgg")
        assert vgg_ds.targets == val_ds.targets
        vgg = restricted_vgg16().to(device)
        loader = make_loader(vgg_ds, 64, False, a.seed, a.num_workers, device.type == "cuda")
        preds, t = predict(vgg, loader, device)
        m.update(_origin_scores("vgg16", preds, t, val_origin))
        m["vgg16_per_class"] = _named(per_class_accuracy(preds, t, NUM_CLASSES))
        m["vgg16_eval"] = "IMAGENET1K_V1, Resize256+CenterCrop224, argmax over 10 sliced logits"
        print(f"vgg16 top1 {m['vgg16_top1']:.4f} "
              f"(val-origin {m['vgg16_top1_imagenet_val_origin']:.4f})", flush=True)

    a.metrics.parent.mkdir(parents=True, exist_ok=True)
    a.metrics.write_text(json.dumps(m, indent=2) + "\n")
    print(f"-> {a.metrics}")


def _named_counts(targets: list[int]) -> dict[str, int]:
    c = Counter(targets)
    return {IMAGENETTE_NAMES[i]: c[i] for i in range(NUM_CLASSES)}


if __name__ == "__main__":
    main()
