# lrpdemo

Train a LeNet-5-style CNN (64x64 RGB) on Imagenette-320, compare it to a majority baseline and
a pretrained VGG-16 restricted to the 10 classes, and explain both with zennit LRP on the same
12 validation images.

## Environment

GPU: RTX 5090 (sm_120). The env uses the plain PyPI torch wheels, built for CUDA 13.2
(they include sm_120); no extra index is used. This requires an NVIDIA driver that supports
CUDA 13.2 (tested with 595.99.02). On an older driver, the fallback is the cu128 index with
torch<=2.11, which is not set up here.

Pinned versions (`environment.yml`): Python 3.11, torch 2.15.0 (+cu132), torchvision 0.29.2,
zennit 1.0.0, numpy 2.4.6, matplotlib 3.11.2, pytest 9.2.0, ruff 0.17.6.

```bash
conda env create -f environment.yml     # creates env lrpdemo, installs the package editable
conda activate lrpdemo
ruff check src tests
pytest -q tests/test_env.py
```

## Layout

- `src/lrpdemo/`: package
- `tests/`: pytest tests
- `data/`, `checkpoints/`, `outputs/`: local only, gitignored (Imagenette and VGG-16 weights
  are downloaded locally and never committed)

## Licensing

zennit (LGPL-3.0) is used as an unmodified pip dependency. No LICENSE file in this repository
(the licence is still to be chosen).
