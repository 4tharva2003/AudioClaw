from __future__ import annotations

import csv
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class SampleRef:
    index: int
    fold: int
    label: int
    path: str


def _esc50_zip_url() -> str:
    return "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"


def ensure_esc50(root: Path) -> None:
    """Download and extract ESC-50 into root (expects audio/ + meta/esc50.csv)."""
    root = Path(root)
    audio_dir = root / "audio"
    meta = root / "meta" / "esc50.csv"
    marker = root / ".dataset_ready"
    if audio_dir.is_dir() and meta.is_file() and marker.is_file():
        return
    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / "_esc50_master.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(_esc50_zip_url(), zip_path)
    extract_root = root / "_extract"
    extract_root.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_root)
    inner = next(extract_root.iterdir())
    # Move audio/ and meta/ up
    for name in ("audio", "meta"):
        src = inner / name
        dst = root / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(src), str(dst))
    shutil.rmtree(extract_root)
    zip_path.unlink(missing_ok=True)
    marker.write_text("ok\n", encoding="utf-8")


def build_esc50_index(root: Path) -> List[SampleRef]:
    root = Path(root)
    meta_path = root / "meta" / "esc50.csv"
    rows: List[SampleRef] = []
    with meta_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            fold = int(row["fold"])
            target = int(row["target"])
            fname = row["filename"]
            rows.append(SampleRef(index=i, fold=fold, label=target, path=str((root / "audio" / fname).resolve())))
    return rows


def load_waveform(path: str, target_sr: int) -> Tuple[np.ndarray, int]:
    """Returns float32 mono waveform in [-1,1] at target_sr."""
    w, sr = sf.read(path, dtype="float32", always_2d=False)
    if w.ndim > 1:
        w = w.mean(axis=-1)
    if sr != target_sr:
        import librosa

        w = librosa.resample(w, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    w = np.clip(w.astype(np.float32), -1.0, 1.0)
    return w, sr


def split_indices(refs: Sequence[SampleRef], policy: str) -> Tuple[List[int], List[int], List[int]]:
    if policy != "fold1_test_fold2_val_fold345_train":
        raise ValueError(policy)
    test = [r.index for r in refs if r.fold == 1]
    val = [r.index for r in refs if r.fold == 2]
    train = [r.index for r in refs if r.fold in (3, 4, 5)]
    return train, val, test


def write_splits_json(out: Path, refs: Sequence[SampleRef], policy: str) -> Dict[str, List[int]]:
    train, val, test = split_indices(refs, policy)
    payload = {
        "policy": policy,
        "train": train,
        "val": val,
        "test": test,
        "meta": [{"index": r.index, "fold": r.fold, "label": r.label, "path": r.path} for r in refs],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"train": train, "val": val, "test": test}
