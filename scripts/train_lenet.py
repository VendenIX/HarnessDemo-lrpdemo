"""Train LeNet-5 (3x64x64) on Imagenette-320 train; seed 0; keep the last epoch.

Writes the checkpoint (default checkpoints/lenet5.pt) and merges the training record (seed,
epochs, train_seconds, per-epoch loss/train accuracy) into the metrics file (default
reports/metrics.json). The val split is not touched here (evaluation: scripts/evaluate.py).

    python scripts/train_lenet.py                      # full run
    python scripts/train_lenet.py --epochs 1 --max-batches 5 --metrics /tmp/m.json --out /tmp/c.pt
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from datetime import datetime
from pathlib import Path

# Must be set before CUDA/cuBLAS initialisation for deterministic cuBLAS (see enable_determinism).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from lrpdemo.data import get_loaders  # noqa: E402
from lrpdemo.models import LeNet5  # noqa: E402
from lrpdemo.train import enable_determinism, set_seed, train_one_epoch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--max-batches", type=int, default=None, help="smoke runs only")
    p.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "lenet5.pt")
    p.add_argument("--metrics", type=Path, default=ROOT / "reports" / "metrics.json")
    a = p.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    enable_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"start {started} device={device}", flush=True)

    set_seed(a.seed)
    train_loader, _ = get_loaders(
        "lenet", batch_size=a.batch_size, seed=a.seed, num_workers=a.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = LeNet5().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = a.epochs * (a.max_batches or len(train_loader))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    history = []
    t0 = time.perf_counter()
    for epoch in range(1, a.epochs + 1):
        loader = train_loader
        if a.max_batches:
            loader = itertools.islice(train_loader, a.max_batches)
        loss, acc = train_one_epoch(model, loader, opt, device, sched)
        el = time.perf_counter() - t0
        history.append({"epoch": epoch, "loss": loss, "train_acc": acc, "elapsed_s": el})
        print(f"epoch {epoch:3d} loss {loss:.4f} train_acc {acc:.4f} t {el:7.1f}s", flush=True)
    train_seconds = time.perf_counter() - t0

    args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "epochs": a.epochs, "seed": a.seed, "args": args},
        a.out,
    )
    m = json.loads(a.metrics.read_text()) if a.metrics.exists() else {}
    m.update(
        seed=a.seed, epochs=a.epochs, train_seconds=round(train_seconds, 2),
        train_started=started, batch_size=a.batch_size, lr=a.lr,
        weight_decay=a.weight_decay, optimizer="Adam+cosine(per step)",
        checkpoint_rule="last epoch", final_train_loss=history[-1]["loss"],
        final_train_acc=history[-1]["train_acc"], train_history=history,
        device=str(device), deterministic=True,
    )
    a.metrics.parent.mkdir(parents=True, exist_ok=True)
    a.metrics.write_text(json.dumps(m, indent=2, default=str) + "\n")
    print(f"done train_seconds={train_seconds:.1f} -> {a.out}, {a.metrics}", flush=True)


if __name__ == "__main__":
    main()
