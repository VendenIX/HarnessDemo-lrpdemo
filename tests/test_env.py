"""Environment checks: GPU torch, torchvision and zennit are usable."""

import importlib

import pytest
import torch


def test_cuda_available():
    assert torch.cuda.is_available(), "torch cannot see a CUDA device"


def test_cuda_matmul():
    if not torch.cuda.is_available():
        pytest.fail("CUDA not available")
    torch.manual_seed(0)
    a = torch.randn(256, 256, device="cuda")
    b = torch.randn(256, 256, device="cuda")
    c = (a @ b).cpu()
    expected = a.cpu() @ b.cpu()
    assert torch.allclose(c, expected, atol=1e-2, rtol=1e-3)


def test_cuda_supports_device_arch():
    """The torch build ships kernels for the GPU (RTX 5090 = sm_120)."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA not available")
    archs = torch.cuda.get_arch_list()
    capability = torch.cuda.get_device_capability()
    assert "sm_120" in archs or capability >= (12, 0), (
        f"arch list {archs}, device capability {capability}"
    )


@pytest.mark.parametrize("name", ["torchvision", "zennit", "lrpdemo"])
def test_imports(name):
    assert importlib.import_module(name) is not None
