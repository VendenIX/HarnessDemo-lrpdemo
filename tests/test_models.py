"""Tests of the LeNet-5 model and of the VGG-16 restricted to the 10 Imagenette classes."""

import os
from pathlib import Path

import pytest
import torch
from torch import nn
from torchvision.models import VGG16_Weights
from zennit.attribution import Gradient
from zennit.composites import EpsilonPlusFlat
from zennit.torchvision import VGGCanonizer

from lrpdemo.classes import IMAGENET_INDICES, IMAGENETTE_NAMES, IMAGENETTE_WNIDS
from lrpdemo.models import LeNet5, full_vgg16, restrict_vgg

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# conv1 3*6*25+6, conv2 6*16*25+16, fc1 2704*120+120, fc2 120*84+84, fc3 84*10+10
LENET_PARAMS = 456 + 2416 + 324600 + 10164 + 850  # 338486

# Literal wnid -> ImageNet-1k index pairs (parachute is n03888257 -> 701, not n03888605,
# which is "parallel bars" -> 702: check wnids against the extracted folder names).
PINNED_WNID_TO_INDEX = (
    ("n01440764", 0),  # tench
    ("n02102040", 217),  # English springer
    ("n02979186", 482),  # cassette player
    ("n03000684", 491),  # chain saw
    ("n03028079", 497),  # church
    ("n03394916", 566),  # French horn
    ("n03417042", 569),  # garbage truck
    ("n03425413", 571),  # gas pump
    ("n03445777", 574),  # golf ball
    ("n03888257", 701),  # parachute
)


def _imagenette_dir() -> Path:
    """Same resolution as lrpdemo.data.data_dir: LRPDEMO_DATA, else <repo>/data/imagenette2-320."""
    env = os.environ.get("LRPDEMO_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "data" / "imagenette2-320"


def test_classes_consistent_with_imagenet_categories():
    cats = VGG16_Weights.IMAGENET1K_V1.meta["categories"]
    assert len(IMAGENETTE_WNIDS) == len(IMAGENETTE_NAMES) == len(IMAGENET_INDICES) == 10
    assert list(IMAGENETTE_WNIDS) == sorted(IMAGENETTE_WNIDS)
    assert [cats[i] for i in IMAGENET_INDICES] == list(IMAGENETTE_NAMES)


def test_wnids_match_val_folders():
    val = _imagenette_dir() / "val"
    if not val.is_dir():
        pytest.skip(f"Imagenette val split not found at {val}")
    folders = sorted(p.name for p in val.iterdir() if p.is_dir())
    assert list(IMAGENETTE_WNIDS) == folders


def test_wnid_to_imagenet_index_pinned():
    pairs = tuple(zip(IMAGENETTE_WNIDS, IMAGENET_INDICES, strict=True))
    assert pairs == PINNED_WNID_TO_INDEX


def test_lenet_output_shape():
    model = LeNet5().eval()
    out = model(torch.randn(4, 3, 64, 64))
    assert out.shape == (4, 10)


def test_lenet_parameter_count():
    n = sum(p.numel() for p in LeNet5().parameters())
    assert n == LENET_PARAMS == 338486


def test_lenet_only_lrp_friendly_modules():
    allowed = (nn.Conv2d, nn.Linear, nn.ReLU, nn.MaxPool2d, nn.Flatten, nn.Sequential, LeNet5)
    for m in LeNet5().modules():
        assert isinstance(m, allowed), type(m)


def test_lenet_lrp_epsilon_plus_flat():
    torch.manual_seed(0)
    model = LeNet5().eval()
    x = torch.randn(2, 3, 64, 64)
    with Gradient(model=model, composite=EpsilonPlusFlat()) as attributor:
        out, rel = attributor(x, torch.eye(10)[[3, 7]])
    assert out.shape == (2, 10)
    assert rel.shape == x.shape
    assert torch.isfinite(rel).all() and rel.abs().sum() > 0


@pytest.fixture(scope="module")
def vggs():
    full = full_vgg16().to(DEVICE)
    restricted = restrict_vgg(full)
    return full, restricted


def test_vgg_restricted_matches_full_logits(vggs):
    full, restricted = vggs
    assert not restricted.training
    assert isinstance(restricted.classifier[-1], nn.Linear)
    assert restricted.classifier[-1].out_features == 10
    torch.manual_seed(0)
    x = torch.randn(2, 3, 224, 224, device=DEVICE)
    with torch.no_grad():
        ref = full(x)[:, list(IMAGENET_INDICES)]
        out = restricted(x)
    assert out.shape == (2, 10)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    # the full model is left untouched and shares no storage with the restricted one
    assert full.classifier[-1].out_features == 1000
    with torch.no_grad():
        assert full(x).shape == (2, 1000)
    full_ptrs = {p.data_ptr() for p in full.parameters()}
    assert not full_ptrs & {p.data_ptr() for p in restricted.parameters()}


def test_vgg_lrp_epsilon_plus_flat(vggs):
    _, restricted = vggs
    torch.manual_seed(0)
    x = torch.randn(1, 3, 224, 224, device=DEVICE)
    composite = EpsilonPlusFlat(canonizers=[VGGCanonizer()])
    with Gradient(model=restricted, composite=composite) as attributor:
        out, rel = attributor(x, torch.eye(10, device=DEVICE)[[4]])
    assert out.shape == (1, 10)
    assert rel.shape == x.shape
    assert torch.isfinite(rel).all() and rel.abs().sum() > 0
    # hooks removed: plain forward still matches
    with torch.no_grad():
        torch.testing.assert_close(restricted(x), out.detach(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("k", [0, 4, 9])
def test_vgg_restricted_relevance_equals_full(vggs, k):
    full, restricted = vggs
    torch.manual_seed(1)
    x = torch.randn(1, 3, 224, 224, device=DEVICE)
    rels = []
    for model, n_out, idx in ((restricted, 10, k), (full, 1000, IMAGENET_INDICES[k])):
        composite = EpsilonPlusFlat(canonizers=[VGGCanonizer()])
        with Gradient(model=model, composite=composite) as attributor:
            _, rel = attributor(x, torch.eye(n_out, device=DEVICE)[[idx]])
        rels.append(rel.detach())
    rel_r, rel_f = rels
    scale = rel_f.abs().max()
    assert scale > 0
    # GPU float32 noise reached 2.8e-5 * max|R| over 45 runs; a wrong ImageNet index gives
    # 0.6-1.1 * max|R|. 1e-3 leaves margin on both sides.
    assert (rel_r - rel_f).abs().max() <= 1e-3 * scale
