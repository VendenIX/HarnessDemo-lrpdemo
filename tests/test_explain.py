"""Tests of lrpdemo.explain: zennit EpsilonPlusFlat LRP of LeNet-5 and the restricted VGG-16.

Unit tests use randomly initialized models of the real architectures (no data, no download);
the figure test needs the data and the checkpoint and is skipped without them.
"""

from pathlib import Path

import pytest
import torch
from torch import nn
from torchvision.models import vgg16
from zennit.composites import EpsilonPlusFlat
from zennit.torchvision import VGGCanonizer

from lrpdemo import explain as ex
from lrpdemo.data import data_available
from lrpdemo.models import LeNet5, restrict_vgg

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def lenet() -> nn.Module:
    torch.manual_seed(0)
    return LeNet5().to(DEVICE).eval()


@pytest.fixture(scope="module")
def vgg() -> nn.Module:
    torch.manual_seed(0)
    return restrict_vgg(vgg16(weights=None)).to(DEVICE).eval()


def _hooks(model: nn.Module) -> int:
    return sum(
        len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
        + len(getattr(m, "_backward_pre_hooks", {}))
        for m in model.modules()
    )


CASES = [("lenet", 64), ("vgg", 224)]


@pytest.mark.parametrize(("kind", "size"), CASES)
def test_relevance_shape_and_composite(kind, size, lenet, vgg):
    model = lenet if kind == "lenet" else vgg
    x = torch.randn(3, 3, size, size)
    att = ex.explain(model, kind, x, torch.tensor([0, 4, 9]))
    assert att.relevance.shape == (3, 3, size, size)
    assert att.heatmap.shape == (3, size, size)
    assert att.logits.shape == (3, 10)
    assert torch.isfinite(att.relevance).all()
    assert att.relevance.abs().sum() > 0
    assert type(att.composite) is EpsilonPlusFlat
    canon = [type(c) for c in att.composite.canonizers]
    assert canon == ([VGGCanonizer] if kind == "vgg" else [])


def test_make_composite():
    assert type(ex.make_composite("lenet")) is EpsilonPlusFlat
    c = ex.make_composite("vgg")
    assert type(c) is EpsilonPlusFlat
    assert len(c.canonizers) == 1 and isinstance(c.canonizers[0], VGGCanonizer)
    with pytest.raises(ValueError):
        ex.make_composite("resnet")


@pytest.mark.parametrize(("kind", "size"), CASES)
def test_hooks_removed_and_output_unchanged(kind, size, lenet, vgg):
    model = lenet if kind == "lenet" else vgg
    x = torch.randn(2, 3, size, size, device=DEVICE)
    params = {k: v.clone() for k, v in model.state_dict().items()}
    n_hooks = _hooks(model)
    with torch.no_grad():
        before = model(x)
    att = ex.explain(model, kind, x, 3)
    with torch.no_grad():
        after = model(x)
    assert _hooks(model) == n_hooks == 0
    assert torch.equal(before, after)
    torch.testing.assert_close(att.logits, before)  # forward under hooks is the plain forward
    for k, v in model.state_dict().items():
        assert torch.equal(v, params[k]), k


@pytest.mark.parametrize(("kind", "size"), CASES)
def test_one_hot_target_and_logit_init(kind, size, lenet, vgg):
    """Relevance depends on the target class and is linear in the output relevance."""
    model = lenet if kind == "lenet" else vgg
    x = torch.randn(2, 3, size, size)
    a = ex.explain(model, kind, x, torch.tensor([1, 2]))
    b = ex.explain(model, kind, x, torch.tensor([5, 2]))
    assert not torch.allclose(a.relevance[0], b.relevance[0])
    torch.testing.assert_close(a.relevance[1], b.relevance[1])
    c = ex.explain(model, kind, x, torch.tensor([1, 2]), init="logit")
    torch.testing.assert_close(c.output_relevance, a.explained_logit)
    torch.testing.assert_close(
        c.relevance, a.relevance * a.explained_logit.view(-1, 1, 1, 1), rtol=1e-4, atol=1e-6
    )
    torch.testing.assert_close(a.output_relevance, torch.ones(2, device=a.logits.device))


def test_conservation_without_biases():
    """With zero biases, EpsilonPlusFlat on LeNet conserves relevance (up to epsilon)."""
    torch.manual_seed(1)
    model = LeNet5().to(DEVICE).eval()
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                m.bias.zero_()
    x = torch.rand(4, 3, 64, 64)
    att = ex.explain(model, "lenet", x, 0, init="logit")
    cons = ex.conservation(att)
    assert abs(cons["ratio"] - 1).max() < 1e-3, cons


CHECKPOINT = Path(ex.DEFAULT_CHECKPOINT)


@pytest.mark.skipif(
    not (data_available() and CHECKPOINT.exists()), reason="needs Imagenette and checkpoint"
)
def test_fixed_images_figure(tmp_path, vgg):
    import matplotlib

    matplotlib.use("Agg")
    res = ex.explain_fixed_images(ex.load_lenet(CHECKPOINT, DEVICE), vgg)
    assert res.val_indices == [0, 1, 387, 388, 782, 1139, 1525, 1934, 2328, 2717, 3136, 3535]
    assert res.lenet.relevance.shape == (12, 3, 64, 64)
    assert res.vgg.relevance.shape == (12, 3, 224, 224)
    assert res.display.shape == (12, 3, ex.DISPLAY_SIZE, ex.DISPLAY_SIZE)
    assert torch.equal(res.lenet.target.cpu(), res.labels)
    fig = ex.plot_explanations(res)
    axes = fig.axes
    assert len(axes) == 36
    titles = [a.get_title() for a in axes[1::3]]
    assert all(t.startswith("true: ") and "LeNet-5: " in t and "VGG-16: " in t for t in titles)
    path = tmp_path / "fig.png"
    fig.savefig(path)
    assert path.stat().st_size > 0
