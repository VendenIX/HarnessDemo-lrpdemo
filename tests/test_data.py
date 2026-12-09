"""Imagenette-320 data module. Tests needing the data skip if data/ is absent."""

import importlib.util
import io
import tarfile
from collections import Counter
from pathlib import Path

import pytest
import torch

from lrpdemo import data as D
from lrpdemo.classes import IMAGENETTE_WNIDS

# Known Imagenette wnids and their ImageNet-1k indices (Imagenette README / ILSVRC2012 order).
EXPECTED_WNID_TO_INDEX = {
    "n01440764": 0,  # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}

TEST_WORKERS = 2  # loader workers in tests: keep >= 4 cores free for the owner

needs_data = pytest.mark.skipif(
    not D.data_available(), reason="Imagenette not downloaded (scripts/download_data.py)"
)


# ------------------------------------------------------------------ no data needed


def test_wnid_to_imagenet_index_map():
    assert len(D.WNID_TO_IMAGENET_INDEX) == 10
    assert D.WNID_TO_IMAGENET_INDEX == EXPECTED_WNID_TO_INDEX
    assert list(IMAGENETTE_WNIDS) == sorted(IMAGENETTE_WNIDS)  # ImageFolder order
    assert list(D.LABEL_TO_IMAGENET_INDEX) == [
        EXPECTED_WNID_TO_INDEX[w] for w in sorted(EXPECTED_WNID_TO_INDEX)
    ]


def test_select_fixed_indices_round_robin():
    targets = [c for c in range(10) for _ in range(5)]  # 5 images per class, sorted
    idx = D.select_fixed_indices(targets)
    assert len(idx) == 12 and idx == sorted(idx) and len(set(idx)) == 12
    counts = Counter(targets[i] for i in idx)
    assert set(counts) == set(range(10))
    assert counts[0] == 2 and counts[1] == 2
    assert idx == [0, 1, 5, 6, 10, 15, 20, 25, 30, 35, 40, 45]
    assert D.select_fixed_indices(targets) == idx


def test_transform_shapes_on_synthetic_image():
    from PIL import Image

    img = Image.new("RGB", (320, 240), (120, 60, 200))
    assert D.lenet_transform(train=False)(img).shape == (3, 64, 64)
    assert D.lenet_transform(train=True)(img).shape == (3, 64, 64)
    assert D.vgg_transform()(img).shape == (3, 224, 224)
    x = D.vgg_transform()(img)
    rec = D.denormalize(x, "vgg")
    assert torch.allclose(rec[:, 0, 0], torch.tensor([120, 60, 200]) / 255.0, atol=1e-2)


def _download_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
    spec = importlib.util.spec_from_file_location("download_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_download_script_cleans_up_on_failure(tmp_path):
    dl = _download_script()
    archive = tmp_path / dl.ARCHIVE_NAME
    url = "http://127.0.0.1:9/never-used"  # archive present: no download attempted
    # Corrupt archive, checksum skipped: extraction fails, archive and temp dir removed.
    archive.write_bytes(b"not a tarball")
    assert dl.main(["--root", str(tmp_path), "--url", url, "--no-verify"]) == 1
    assert not archive.exists()
    assert not (tmp_path / (dl.DATASET_DIR + ".extracting")).exists()
    # Valid tar without the expected top-level dir: same cleanup.
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("other/file.txt")
        info.size = 2
        tar.addfile(info, io.BytesIO(b"hi"))
    archive.write_bytes(buf.getvalue())
    assert dl.main(["--root", str(tmp_path), "--url", url, "--no-verify"]) == 1
    assert not archive.exists() and not (tmp_path / dl.DATASET_DIR).exists()
    assert not (tmp_path / (dl.DATASET_DIR + ".extracting")).exists()
    # Wrong size/sha256: rejected before extraction and removed.
    archive.write_bytes(buf.getvalue())
    assert dl.main(["--root", str(tmp_path), "--url", url]) == 1
    assert not archive.exists()


# ------------------------------------------------------------------ data needed


@needs_data
def test_classes_and_split_sizes():
    train = D.get_dataset("train", "lenet")
    val = D.get_dataset("val", "lenet")
    assert len(train.classes) == 10
    assert train.classes == val.classes == list(EXPECTED_WNID_TO_INDEX)
    assert len(train) == D.NUM_TRAIN == 9469
    assert len(val) == D.NUM_VAL == 3925


@needs_data
def test_tensor_shapes():
    for split in ("train", "val"):
        x, y = D.get_dataset(split, "lenet")[0]
        assert x.shape == (3, 64, 64) and x.dtype == torch.float32 and 0 <= y < 10
        x, y = D.get_dataset(split, "vgg")[0]
        assert x.shape == (3, 224, 224) and x.dtype == torch.float32


@needs_data
def test_loader_batch_shapes():
    tr, va = D.get_loaders("lenet", batch_size=8, num_workers=TEST_WORKERS)
    x, y = next(iter(tr))
    assert x.shape == (8, 3, 64, 64) and y.shape == (8,)
    tr, va = D.get_loaders("vgg", batch_size=4, num_workers=TEST_WORKERS)
    x, y = next(iter(va))
    assert x.shape == (4, 3, 224, 224)


def _first_batches(seed, n=2, num_workers=TEST_WORKERS, augment=True):
    ds = D.get_dataset("train", "lenet", augment=augment)
    loader = D.make_loader(ds, batch_size=16, shuffle=True, seed=seed, num_workers=num_workers)
    it = iter(loader)
    return [next(it) for _ in range(n)]


def _labels(batches):
    return torch.cat([y for _, y in batches])


@needs_data
@pytest.mark.parametrize("num_workers", [0, TEST_WORKERS])
def test_loader_deterministic_with_seed(num_workers):
    a = _first_batches(seed=123, num_workers=num_workers)
    torch.rand(1000)  # global RNG use between runs must not change augmentations
    b = _first_batches(seed=123, num_workers=num_workers)
    for (xa, ya), (xb, yb) in zip(a, b, strict=True):
        assert torch.equal(ya, yb)
        assert torch.equal(xa, xb)  # same order and same random augmentations


@needs_data
def test_loader_order_depends_on_seed_only():
    # Different seed -> different sample order (labels, not augmented pixels).
    ref = _labels(_first_batches(seed=123, augment=False))
    assert not torch.equal(ref, _labels(_first_batches(seed=124, augment=False)))
    # Same seed -> same order whatever the number of workers.
    assert torch.equal(ref, _labels(_first_batches(seed=123, num_workers=0, augment=False)))


@needs_data
def test_loader_num_workers_0_leaves_global_rng_untouched():
    torch.manual_seed(7)
    expected = torch.rand(5)
    torch.manual_seed(7)
    _first_batches(seed=123, num_workers=0)
    assert torch.equal(torch.rand(5), expected)


def test_seeded_loader_num_workers_0_synthetic():
    # No data needed: a dataset whose items are pure global-RNG draws (like augmentations).
    class RandDS(torch.utils.data.Dataset):
        def __len__(self):
            return 32

        def __getitem__(self, i):
            return torch.rand(3), i

    def run(seed):
        loader = D.make_loader(RandDS(), batch_size=8, shuffle=True, seed=seed, num_workers=0)
        return [b for b in loader]

    a, b, c = run(5), run(5), run(6)
    for (xa, ia), (xb, ib) in zip(a, b, strict=True):
        assert torch.equal(ia, ib) and torch.equal(xa, xb)
    assert not torch.equal(torch.cat([i for _, i in a]), torch.cat([i for _, i in c]))
    # Two epochs of the same loader differ.
    loader = D.make_loader(RandDS(), batch_size=8, shuffle=True, seed=5, num_workers=0)
    e1, e2 = list(loader), list(loader)
    assert not torch.equal(torch.cat([x for x, _ in e1]), torch.cat([x for x, _ in e2]))


@needs_data
def test_fixed_val_images_stable():
    imgs = D.fixed_val_images()
    assert len(imgs) == 12
    assert D.fixed_val_images() == imgs
    idx = [i for i, _, _ in imgs]
    assert idx == D.fixed_val_indices() == sorted(idx)
    assert idx == [0, 1, 387, 388, 782, 1139, 1525, 1934, 2328, 2717, 3136, 3535]
    labels = [y for _, _, y in imgs]
    assert set(labels) == set(range(10))
    assert Counter(labels)[0] == 2 and Counter(labels)[1] == 2
    # Pinned: first two sorted files of class 0/1, first sorted file of the others.
    val = D.get_dataset("val", "lenet")
    for i, path, y in imgs:
        assert val.samples[i] == (str(path), y)
        class_files = sorted(p for p, t in val.samples if t == y)
        assert str(path) in class_files[:2]
        assert path.parent.name == list(EXPECTED_WNID_TO_INDEX)[y]


@needs_data
def test_fixed_val_subsets_same_images_for_both_models():
    lenet = D.fixed_val_subset("lenet")
    vgg = D.fixed_val_subset("vgg")
    assert list(lenet.indices) == list(vgg.indices) == D.fixed_val_indices()
    assert [lenet.dataset.samples[i] for i in lenet.indices] == [
        vgg.dataset.samples[i] for i in vgg.indices
    ]
    x0, y0 = lenet[0]
    x1, y1 = vgg[0]
    assert x0.shape == (3, 64, 64) and x1.shape == (3, 224, 224) and y0 == y1
    # Eval transform is deterministic.
    assert torch.equal(lenet[3][0], lenet[3][0])
