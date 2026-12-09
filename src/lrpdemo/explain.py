"""zennit LRP explanations of LeNet-5 and the restricted VGG-16 on the 12 fixed val images.

Method
------
* Composite: ``zennit.composites.EpsilonPlusFlat`` for both models; for VGG-16 it gets
  ``canonizers=[zennit.torchvision.VGGCanonizer()]`` (see :func:`make_composite`).
* Relevance is taken w.r.t. one logit per image: the output gradient fed to the backward pass is
  the one-hot vector of the chosen class (by default the true class), so the explained quantity
  is that logit. With zennit, the modified input gradient *is* the input relevance.
* Heatmap: relevance summed over the 3 input channels, shown with a symmetric diverging map
  (``bwr``) centered on 0 (red: evidence for the class, blue: against).
* Images: :func:`lrpdemo.data.fixed_val_subset` (first val file of each class, plus the second of
  tench and English springer), same files and order for both
  models; LeNet sees 64x64 (Resize64+CenterCrop64), VGG-16 224x224 (Resize256+CenterCrop224).
  The image column shows the un-normalized RGB of the LeNet field of view (whole centered
  square) at :data:`DISPLAY_SIZE`, with a dashed box marking the VGG-16 crop (224/256 of it).

Conservation: LRP redistributes the relevance put on the output. With the one-hot output
gradient (default, ``init="onehot"``) the explained logit gets relevance 1, so the input relevance
sums to about 1; with ``init="logit"`` it gets its own value, so the input relevance sums to about
the logit (relevance is linear in the output relevance: the two differ only by that factor).
Not exact: biases and the epsilon stabilizer absorb part of it (:func:`conservation`).

Hooks are registered only inside the ``with Gradient(...)`` block of :func:`attribute`: after
attribution the model is unchanged (same outputs, no hooks left).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn
from torchvision import transforms
from zennit.attribution import Gradient
from zennit.composites import EpsilonPlusFlat
from zennit.core import Composite
from zennit.torchvision import VGGCanonizer

from lrpdemo.classes import IMAGENETTE_NAMES
from lrpdemo.data import fixed_val_images, fixed_val_subset
from lrpdemo.models import LeNet5, restricted_vgg16

Kind = Literal["lenet", "vgg"]

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "lenet5.pt"
DEFAULT_FIGURE = ROOT / "reports" / "lrp_lenet_vgg16.png"

DISPLAY_SIZE = 224
# VGG crop inside the (Resize256) centered square: 224/256 of its side.
VGG_CROP_FRACTION = 224 / 256
CMAP = "bwr"
COLUMN_TITLES = ("image (dashed: VGG-16 crop)", "LeNet-5 relevance", "VGG-16 relevance")


# --------------------------------------------------------------------------- models


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_lenet(
    checkpoint: str | os.PathLike[str] = DEFAULT_CHECKPOINT, device: torch.device | str = "cpu"
) -> LeNet5:
    """Trained LeNet-5 from the checkpoint (``{"state_dict": ...}``, weights-only load)."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = LeNet5()
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()


def load_vgg(device: torch.device | str = "cpu") -> nn.Module:
    """Pretrained VGG-16 restricted to the 10 classes by a sliced Linear(4096, 10).

    A real layer (not logit indexing) so zennit traverses a plain VGG with ``VGGCanonizer``.
    """
    return restricted_vgg16().to(device).eval()


# --------------------------------------------------------------------------- attribution


def make_composite(kind: Kind) -> EpsilonPlusFlat:
    """EpsilonPlusFlat; for ``kind == "vgg"`` with ``canonizers=[VGGCanonizer()]``."""
    if kind == "lenet":
        return EpsilonPlusFlat()
    if kind == "vgg":
        return EpsilonPlusFlat(canonizers=[VGGCanonizer()])
    raise ValueError(f"unknown model kind {kind!r}")


@dataclass
class Attribution:
    """Result of :func:`attribute` for a batch of N images."""

    logits: torch.Tensor  # N x C, model output (computed with the hooks active)
    target: torch.Tensor  # N, explained class per image
    output_relevance: torch.Tensor  # N, relevance put on the explained logit (1 or the logit)
    relevance: torch.Tensor  # N x 3 x H x W, input relevance
    composite: Composite = field(repr=False)

    @property
    def heatmap(self) -> torch.Tensor:
        """N x H x W: relevance summed over channels."""
        return self.relevance.sum(dim=1)

    @property
    def explained_logit(self) -> torch.Tensor:
        """N: logit of the explained class (the quantity relevance redistributes)."""
        return self.logits.gather(1, self.target.view(-1, 1)).squeeze(1)

    @property
    def pred(self) -> torch.Tensor:
        return self.logits.argmax(dim=1)


def attribute(
    model: nn.Module,
    x: torch.Tensor,
    target: torch.Tensor | int,
    composite: Composite,
    init: Literal["onehot", "logit"] = "onehot",
) -> Attribution:
    """LRP of ``model`` at ``x`` w.r.t. the logit of ``target``.

    ``target`` is one class per image (or a single int for all). Output gradient: one-hot of
    ``target`` (``init="onehot"``), or one-hot times the logit (``init="logit"``, for the
    conservation check). Hooks of ``composite`` exist only during this call.
    """
    if init not in ("onehot", "logit"):
        raise ValueError(f"unknown init {init!r}")
    model.eval()
    device = next(model.parameters()).device
    x = x.to(device)
    if isinstance(target, int):
        target = torch.full((x.shape[0],), target, dtype=torch.long)
    target = torch.as_tensor(target, dtype=torch.long, device=device).view(-1)
    if target.shape[0] != x.shape[0]:
        raise ValueError(f"{target.shape[0]} targets for {x.shape[0]} images")

    def onehot(out: torch.Tensor) -> torch.Tensor:
        r = nn.functional.one_hot(target, out.shape[1]).to(out.dtype)
        return r * out.detach() if init == "logit" else r

    with Gradient(model=model, composite=composite) as attributor:
        logits, relevance = attributor(x, onehot)
    logits = logits.detach()
    picked = logits.gather(1, target.view(-1, 1)).squeeze(1)
    return Attribution(
        logits=logits,
        target=target,
        output_relevance=picked if init == "logit" else torch.ones_like(picked),
        relevance=relevance.detach(),
        composite=composite,
    )


def explain(
    model: nn.Module,
    kind: Kind,
    x: torch.Tensor,
    target: torch.Tensor | int,
    init: Literal["onehot", "logit"] = "onehot",
) -> Attribution:
    """:func:`attribute` with the composite of ``kind`` (:func:`make_composite`)."""
    return attribute(model, x, target, make_composite(kind), init=init)


def conservation(att: Attribution) -> dict[str, np.ndarray]:
    """Per image: sum of input relevance, relevance put on the output, explained logit, and
    ``ratio`` = input sum / output relevance (1 means perfect conservation)."""
    rel_sum = att.relevance.sum(dim=(1, 2, 3)).double().cpu().numpy()
    out = att.output_relevance.double().cpu().numpy()
    logit = att.explained_logit.double().cpu().numpy()
    return {
        "relevance_sum": rel_sum,
        "output_relevance": out,
        "logit": logit,
        "ratio": rel_sum / out,
    }


# --------------------------------------------------------------------------- fixed images


def display_transform(size: int = DISPLAY_SIZE) -> transforms.Compose:
    """Un-normalized RGB of the LeNet field of view (whole centered square) at ``size``."""
    return transforms.Compose(
        [transforms.Resize(size), transforms.CenterCrop(size), transforms.ToTensor()]
    )


def load_fixed_batch(kind: Kind) -> tuple[torch.Tensor, torch.Tensor]:
    """(images N x 3 x H x W normalized for ``kind``, labels N) of the 12 fixed val images."""
    sub = fixed_val_subset(kind)
    xs, ys = zip(*(sub[i] for i in range(len(sub))), strict=True)
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)


def load_display_images(size: int = DISPLAY_SIZE) -> torch.Tensor:
    """N x 3 x size x size un-normalized RGB in [0, 1] of the 12 fixed images."""
    from PIL import Image

    tf = display_transform(size)
    out = []
    for _, path, _ in fixed_val_images():
        with Image.open(path) as im:
            out.append(tf(im.convert("RGB")))
    return torch.stack(out)


@dataclass
class FixedExplanations:
    """Both models explained on the 12 fixed images."""

    val_indices: list[int]
    labels: torch.Tensor  # N
    display: torch.Tensor  # N x 3 x S x S, un-normalized RGB
    lenet: Attribution
    vgg: Attribution
    lenet_input: torch.Tensor = field(repr=False)
    vgg_input: torch.Tensor = field(repr=False)


def explain_fixed_images(
    lenet: nn.Module,
    vgg: nn.Module,
    target: torch.Tensor | None = None,
) -> FixedExplanations:
    """Explain both models on the 12 fixed images, w.r.t. ``target`` (default: true class)."""
    x_l, y = load_fixed_batch("lenet")
    x_v, y_v = load_fixed_batch("vgg")
    if not torch.equal(y, y_v):
        raise RuntimeError("LeNet and VGG fixed subsets disagree on labels")
    t = y if target is None else torch.as_tensor(target, dtype=torch.long)
    return FixedExplanations(
        val_indices=[i for i, _, _ in fixed_val_images()],
        labels=y,
        display=load_display_images(),
        lenet=explain(lenet, "lenet", x_l, t),
        vgg=explain(vgg, "vgg", x_v, t),
        lenet_input=x_l,
        vgg_input=x_v,
    )


# --------------------------------------------------------------------------- plotting


def show_relevance(ax, heatmap: torch.Tensor | np.ndarray, size: int = DISPLAY_SIZE) -> None:
    """Symmetric diverging heatmap centered on 0, drawn at ``size`` x ``size`` (nearest)."""
    h = heatmap.detach().cpu().numpy() if isinstance(heatmap, torch.Tensor) else heatmap
    vmax = float(np.abs(h).max()) or 1.0
    ax.imshow(
        h, cmap=CMAP, vmin=-vmax, vmax=vmax, interpolation="nearest", extent=(0, size, size, 0)
    )
    ax.set_xticks([])
    ax.set_yticks([])


def show_image(ax, rgb: torch.Tensor, vgg_box: bool = True) -> None:
    """Un-normalized RGB (3 x S x S); optional dashed box of the VGG-16 crop."""
    img = rgb.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy()
    ax.imshow(img)
    if vgg_box:
        from matplotlib.patches import Rectangle

        s = img.shape[0]
        side = s * VGG_CROP_FRACTION
        off = (s - side) / 2
        ax.add_patch(
            Rectangle((off - 0.5, off - 0.5), side, side, fill=False, ls="--", lw=1, ec="white")
        )
    ax.set_xticks([])
    ax.set_yticks([])


def row_title(label: int, lenet_pred: int, vgg_pred: int, explained: int | None = None) -> str:
    n = IMAGENETTE_NAMES
    s = f"true: {n[label]} | LeNet-5: {n[lenet_pred]} | VGG-16: {n[vgg_pred]}"
    if explained is not None and explained != label:
        s += f" | explained: {n[explained]}"
    return s


def plot_explanations(res: FixedExplanations, rows: list[int] | None = None, scale: float = 2.6):
    """N x 3 figure: image | LeNet-5 relevance | VGG-16 relevance, one row per image."""
    import matplotlib.pyplot as plt

    rows = list(range(len(res.labels))) if rows is None else rows
    fig, axes = plt.subplots(
        len(rows), 3, figsize=(3 * scale, len(rows) * (scale + 0.35)), squeeze=False
    )
    lp, vp, t = res.lenet.pred.cpu(), res.vgg.pred.cpu(), res.lenet.target.cpu()
    for r, i in enumerate(rows):
        a_img, a_l, a_v = axes[r]
        show_image(a_img, res.display[i])
        show_relevance(a_l, res.lenet.heatmap[i])
        show_relevance(a_v, res.vgg.heatmap[i])
        a_l.set_title(
            row_title(int(res.labels[i]), int(lp[i]), int(vp[i]), int(t[i])), fontsize=8, pad=3
        )
        a_img.set_ylabel(f"val #{res.val_indices[i]}", fontsize=7)
        if r == 0:
            for ax, name in zip(axes[r], COLUMN_TITLES, strict=True):
                ax.text(
                    0.5, 1.2, name, transform=ax.transAxes, ha="center", fontsize=10,
                    weight="bold",
                )
    fig.tight_layout()
    return fig


def save_figure(res: FixedExplanations, path: str | os.PathLike[str] = DEFAULT_FIGURE) -> Path:
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plot_explanations(res)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path
