"""Models of the demo: a LeNet-5-style CNN (3x64x64) and VGG-16 restricted to Imagenette.

Both are built only from layers zennit can traverse (Conv2d, Linear, ReLU, pooling, Flatten).

How zennit sees the restricted VGG-16
-------------------------------------
``restricted_vgg16`` returns a plain torchvision ``VGG`` whose last classifier layer
(``classifier[6]``, ``Linear(4096, 1000)``) is replaced by a ``Linear(4096, 10)`` holding the 10
rows of the original weight matrix and bias at ``IMAGENET_INDICES``. Its logits are therefore
exactly the 10 ImageNet logits of the full model, and the restriction is a real Linear layer:
LRP rules (e.g. Epsilon in ``EpsilonPlusFlat``) apply to it as they would to the full last layer,
and relevance of class ``k`` is identical to relevance of ImageNet class ``IMAGENET_INDICES[k]``
in the full network (the dropped rows do not take part in the backward pass of one output).
``zennit.torchvision.VGGCanonizer`` applies unchanged (VGG-16 has no batch norm, so it is a no-op
merge; ``torch.flatten`` in ``VGG.forward`` carries no parameters and is a pure reshape).
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torchvision.models import VGG, VGG16_Weights, vgg16

from lrpdemo.classes import IMAGENET_INDICES

NUM_CLASSES = len(IMAGENET_INDICES)


class LeNet5(nn.Module):
    """LeNet-5-style CNN for 3x64x64 inputs, 10 outputs.

    conv5x5(3->6) ReLU maxpool2 -> conv5x5(6->16) ReLU maxpool2 -> flatten 16*13*13
    -> fc120 ReLU -> fc84 ReLU -> fc10. Every operation is a module (no functional ops).
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.flatten = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Linear(16 * 13 * 13, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.flatten(self.features(x)))


def restrict_vgg(full: VGG, indices: tuple[int, ...] = IMAGENET_INDICES) -> VGG:
    """Return a copy of ``full`` whose last Linear keeps only the rows at ``indices``."""
    model = copy.deepcopy(full)
    last = model.classifier[-1]
    if not isinstance(last, nn.Linear):
        raise TypeError(f"expected a Linear as last classifier layer, got {type(last)}")
    idx = torch.as_tensor(indices, dtype=torch.long, device=last.weight.device)
    head = nn.Linear(last.in_features, len(indices), bias=last.bias is not None)
    head = head.to(device=last.weight.device, dtype=last.weight.dtype)
    with torch.no_grad():
        head.weight.copy_(last.weight[idx])
        if last.bias is not None:
            head.bias.copy_(last.bias[idx])
    model.classifier[-1] = head
    return model.eval()


def full_vgg16() -> VGG:
    """Pretrained torchvision VGG-16 (IMAGENET1K_V1), eval mode, 1000 logits."""
    return vgg16(weights=VGG16_Weights.IMAGENET1K_V1).eval()


def restricted_vgg16(indices: tuple[int, ...] = IMAGENET_INDICES) -> VGG:
    """Pretrained VGG-16 whose output is the 10 Imagenette ImageNet logits (eval mode)."""
    return restrict_vgg(full_vgg16(), indices)
