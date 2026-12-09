"""Download and extract Imagenette-320 into data/ (idempotent).

Usage: python scripts/download_data.py [--root data]

Skips the download if the archive is already present and the extraction if
data/imagenette2-320/{train,val} already exist. The archive is treated as untrusted:
extraction uses tarfile's "data" filter (no absolute paths, no links escaping the
target, no device files).

Integrity: the archive's size and sha256 are pinned (ARCHIVE_SIZE / ARCHIVE_SHA256, taken from
the archive downloaded on 2026-12-09 whose extraction gives the expected 9469/3925 images).
A mismatching archive, or a failed extraction, is deleted together with the partial
extraction directory, so a rerun downloads again. ``--no-verify`` skips the check.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
ARCHIVE_NAME = "imagenette2-320.tgz"
DATASET_DIR = "imagenette2-320"
ARCHIVE_SIZE = 341_663_724
ARCHIVE_SHA256 = "569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c"
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "data"


def is_extracted(root: Path) -> bool:
    ds = root / DATASET_DIR
    return (ds / "train").is_dir() and (ds / "val").is_dir()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(archive: Path) -> None:
    """Raise ValueError if ``archive`` does not match the pinned size and sha256."""
    size = archive.stat().st_size
    if size != ARCHIVE_SIZE:
        raise ValueError(f"{archive}: size {size} != expected {ARCHIVE_SIZE}")
    digest = sha256(archive)
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"{archive}: sha256 {digest} != expected {ARCHIVE_SHA256}")


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url} -> {dest}")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:  # noqa: S310
        shutil.copyfileobj(resp, f, length=1 << 20)
    tmp.rename(dest)


def extract(archive: Path, root: Path) -> None:
    print(f"extracting {archive} -> {root}")
    tmp_dir = root / (DATASET_DIR + ".extracting")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    try:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(tmp_dir, filter="data")
        extracted = tmp_dir / DATASET_DIR
        if not extracted.is_dir():
            raise RuntimeError(f"archive does not contain a top-level {DATASET_DIR}/ directory")
        target = root / DATASET_DIR
        if target.exists():
            shutil.rmtree(target)
        extracted.rename(target)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def discard(archive: Path, why: BaseException) -> None:
    print(f"error: {why}; removing {archive} so that a rerun downloads it again", file=sys.stderr)
    archive.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--url", default=URL)
    parser.add_argument(
        "--no-verify", action="store_true", help="skip the pinned size/sha256 check"
    )
    args = parser.parse_args(argv)

    root: Path = args.root
    root.mkdir(parents=True, exist_ok=True)
    if is_extracted(root):
        print(f"{root / DATASET_DIR} already present, nothing to do")
        return 0
    archive = root / ARCHIVE_NAME
    if not archive.is_file():
        download(args.url, archive)
    else:
        print(f"{archive} already present, skipping download")
    try:
        if not args.no_verify:
            verify(archive)
        extract(archive, root)
    except (ValueError, RuntimeError, OSError, tarfile.TarError) as e:
        discard(archive, e)
        return 1
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
