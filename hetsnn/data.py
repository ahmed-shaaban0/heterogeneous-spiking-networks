"""Spiking Heidelberg Digits (Cramer et al., 2020): spoken digits 0-9 in English and German,
converted to spikes on 700 channels by a model of the inner ear."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

URL = "https://zenkelab.org/datasets"
N_CHANNELS, N_CLASSES = 700, 20
DT_S, STEPS = 0.010, 100  # 10 ms bins, 1 s window


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        h5, z = root / f"shd_{split}.h5", root / f"shd_{split}.h5.zip"
        if h5.exists():
            continue
        if not z.exists():
            urllib.request.urlretrieve(f"{URL}/{z.name}", z)
        with zipfile.ZipFile(z) as f, f.open(h5.name) as src, open(h5, "wb") as dst:
            shutil.copyfileobj(src, dst)


def bin_spikes(times: np.ndarray, units: np.ndarray, steps: int = STEPS, dt: float = DT_S) -> np.ndarray:
    """Dense [steps, channels] spike counts. Spikes after the window are dropped."""
    out = np.zeros((steps, N_CHANNELS), dtype=np.uint8)
    t = (np.asarray(times, dtype=np.float64) / dt).astype(int)
    keep = t < steps
    np.add.at(out, (t[keep], np.asarray(units, dtype=int)[keep]), 1)
    return out


def load(root: Path, split: str, cache: bool = True):
    """Returns (X uint8 [N, T, C], y [N], speaker [N])."""
    path = root / f"shd_{split}_{STEPS}.npz"
    if cache and path.exists():
        z = np.load(path)
        return torch.from_numpy(z["x"]), torch.from_numpy(z["y"]), torch.from_numpy(z["speaker"])
    import h5py

    with h5py.File(root / f"shd_{split}.h5", "r") as f:
        x = np.stack([bin_spikes(t, u) for t, u in zip(f["spikes"]["times"], f["spikes"]["units"])])
        y = np.asarray(f["labels"], dtype=np.int64)
        speaker = np.asarray(f["extra"]["speaker"], dtype=np.int64)
    if cache:
        np.savez_compressed(path, x=x, y=y, speaker=speaker)
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(speaker)


def split_validation(y: torch.Tensor, fraction: float = 0.1, seed: int = 0):
    """Random held-out part of the training set, used for every choice made before touching the test set."""
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    n = int(len(y) * fraction)
    return perm[n:], perm[:n]
