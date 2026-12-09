"""LRP figure: 12 fixed val images x (image | LeNet-5 relevance | VGG-16 relevance).

zennit EpsilonPlusFlat (VGGCanonizer for VGG-16), relevance w.r.t. the true-class logit.

    python scripts/make_figure.py [--checkpoint checkpoints/lenet5.pt]
        [--out reports/lrp_lenet_vgg16.png]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import torch  # noqa: E402

from lrpdemo.classes import IMAGENETTE_NAMES  # noqa: E402
from lrpdemo.explain import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_FIGURE,
    conservation,
    default_device,
    explain_fixed_images,
    load_lenet,
    load_vgg,
    save_figure,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--out", type=Path, default=DEFAULT_FIGURE)
    a = p.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = default_device()
    res = explain_fixed_images(load_lenet(a.checkpoint, device), load_vgg(device))

    cl, cv = conservation(res.lenet), conservation(res.vgg)
    lp, vp = res.lenet.pred.cpu(), res.vgg.pred.cpu()
    print("val_idx  true               lenet_pred         vgg_pred           "
          "sumR(lenet)    sumR(vgg)")
    for k, i in enumerate(res.val_indices):
        n = IMAGENETTE_NAMES
        print(f"{i:7d}  {n[res.labels[k]]:18s} {n[lp[k]]:18s} {n[vp[k]]:18s} "
              f"{cl['ratio'][k]:14.3f} {cv['ratio'][k]:12.3f}")
    print(f"-> {save_figure(res, a.out)}")


if __name__ == "__main__":
    main()
