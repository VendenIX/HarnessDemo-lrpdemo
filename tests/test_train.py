import torch
from torch.utils.data import DataLoader, TensorDataset

from lrpdemo.models import LeNet5
from lrpdemo.train import (
    accuracy,
    constant_accuracy,
    majority_class,
    per_class_accuracy,
    predict,
    set_seed,
    train_one_epoch,
)


def test_accuracy():
    logits = torch.tensor([[2.0, 1.0], [0.0, 3.0], [5.0, 0.0], [0.0, 1.0]])
    assert accuracy(logits, torch.tensor([0, 1, 1, 1])) == 0.75


def test_majority_and_constant():
    t = [2, 2, 1, 1, 0]
    assert majority_class(t) == 1  # tie 1/2 -> smallest
    assert constant_accuracy(1, t) == 0.4
    p = per_class_accuracy(torch.tensor([0, 1, 1]), torch.tensor([0, 1, 0]), 3)
    assert p[0] == 0.5 and p[1] == 1.0 and p[2] != p[2]


def test_tiny_training_step_reduces_loss():
    set_seed(0)
    x = torch.randn(32, 3, 64, 64)
    y = torch.randint(0, 10, (32,))
    loader = DataLoader(TensorDataset(x, y), batch_size=32)
    model = LeNet5()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = torch.nn.functional.cross_entropy(model(x), y).item()
    for _ in range(20):
        loss, acc = train_one_epoch(model, loader, opt, "cpu")
    after = torch.nn.functional.cross_entropy(model(x), y).item()
    assert after < before
    assert 0.0 <= acc <= 1.0
    preds, targets = predict(model, loader, "cpu")
    assert preds.shape == targets.shape == (32,)


def test_scheduler_stepped_once_per_batch():
    set_seed(0)
    x = torch.randn(40, 3, 64, 64)
    y = torch.randint(0, 10, (40,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8)  # 5 batches
    model = LeNet5()
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 0.5**step)
    train_one_epoch(model, loader, opt, "cpu", sched)
    assert sched.last_epoch == 5
    assert opt.param_groups[0]["lr"] == 0.5**5
    train_one_epoch(model, loader, opt, "cpu")  # no scheduler: lr unchanged
    assert opt.param_groups[0]["lr"] == 0.5**5
