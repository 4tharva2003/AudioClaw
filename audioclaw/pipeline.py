from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from audioclaw.corruptions_impl import apply_named
from audioclaw.determinism import derive_example_seed, set_global_seed
from audioclaw.esc50_data import ensure_esc50, load_waveform
from audioclaw.features import waveform_to_logmel, waveform_to_mfcc
from audioclaw.metrics_core import (
    accuracy_from_probs,
    brier_multiclass,
    ece_top_class,
    fit_temperature,
    macro_f1_from_probs,
    nll_multiclass,
)
from audioclaw.models_cnn import MelSmallCNN


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_corruption_cfg(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _meta_map(splits: dict) -> Dict[int, dict]:
    return {int(m["index"]): m for m in splits["meta"]}


def get_waveform_label(meta_map: Dict[int, dict], idx: int, target_sr: int) -> Tuple[np.ndarray, int, int]:
    row = meta_map[idx]
    w, sr = load_waveform(row["path"], target_sr)
    return w, sr, int(row["label"])


@dataclass
class TrainArtifacts:
    lr_model: Optional[LogisticRegression]
    cnn: Optional[torch.nn.Module]
    temp_lr: float
    temp_cnn: float
    num_classes: int


def train_all(
    config: dict,
    data_root: Path,
    splits: Dict[str, List[int]],
    out_dir: Path,
    device: torch.device,
) -> TrainArtifacts:
    set_global_seed(int(config["run_seed"]))
    ensure_esc50(Path(data_root))
    target_sr = int(config["sample_rate_hz"])
    feats = config.get("features", {})

    smap = {int(m["index"]): m for m in splits["meta"]}
    train_idx = splits["train"]
    val_idx = splits["val"]

    models_out = out_dir
    models_out.mkdir(parents=True, exist_ok=True)

    lr_model: Optional[LogisticRegression] = None
    cnn: Optional[torch.nn.Module] = None
    temp_lr, temp_cnn = 1.0, 1.0
    num_classes = 50

    if "lr_mfcc" in config.get("models", []):
        Xtr, ytr = [], []
        Xva, yva = [], []
        for i in tqdm(train_idx, desc="LR-MFCC features (train)"):
            w, _sr, y = get_waveform_label(smap, i, target_sr)
            m = waveform_to_mfcc(
                w,
                target_sr,
                n_mfcc=int(feats.get("n_mfcc", 40)),
                n_fft=int(feats.get("n_fft", 400)),
                hop_length=int(feats.get("hop_length", 160)),
                win_length=int(feats.get("win_length", 400)),
            )
            Xtr.append(m)
            ytr.append(y)
        for i in tqdm(val_idx, desc="LR-MFCC features (val)"):
            w, _sr, y = get_waveform_label(smap, i, target_sr)
            m = waveform_to_mfcc(
                w,
                target_sr,
                n_mfcc=int(feats.get("n_mfcc", 40)),
                n_fft=int(feats.get("n_fft", 400)),
                hop_length=int(feats.get("hop_length", 160)),
                win_length=int(feats.get("win_length", 400)),
            )
            Xva.append(m)
            yva.append(y)
        Xtr, ytr = np.stack(Xtr), np.array(ytr)
        Xva, yva = np.stack(Xva), np.array(yva)
        lr_model = LogisticRegression(max_iter=8000, multi_class="multinomial", solver="lbfgs")
        lr_model.fit(Xtr, ytr)
        logits_va = lr_model.decision_function(Xva)
        if config.get("calibration", {}).get("temperature_fit", True):
            temp_lr = fit_temperature(logits_va.astype(np.float64), yva)
        with (models_out / "esc50_lr_mfcc.pkl").open("wb") as f:
            pickle.dump({"model": lr_model, "temp": temp_lr, "target_sr": target_sr, "feats": feats}, f)

    if "cnn_melsmall" in config.get("models", []):
        n_mels = int(feats.get("n_mels", 64))
        n_fft = int(feats.get("n_fft", 400))
        hop = int(feats.get("hop_length", 160))
        win = int(feats.get("win_length", 400))
        epochs = int(config.get("train", {}).get("epochs_cnn", 8))
        bs = int(config.get("train", {}).get("batch_size", 32))
        lr = float(config.get("train", {}).get("lr", 1e-3))

        def load_mel(idx_list: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
            xs, ys = [], []
            for i in idx_list:
                w, _sr, y = get_waveform_label(smap, i, target_sr)
                mel = waveform_to_logmel(w, target_sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop, win_length=win)
                xs.append(torch.from_numpy(mel))
                ys.append(y)
            return torch.stack(xs), torch.tensor(ys, dtype=torch.long)

        net = MelSmallCNN(num_classes=num_classes, n_mels=n_mels).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=lr)

        for _epoch in range(epochs):
            net.train()
            order = np.random.permutation(len(train_idx))
            for start in range(0, len(order), bs):
                batch_idx = [train_idx[i] for i in order[start : start + bs]]
                xb, yb = load_mel(batch_idx)
                xb, yb = xb.to(device), yb.to(device)
                logits = net(xb)
                loss = F.cross_entropy(logits, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()

        net.eval()
        with torch.no_grad():
            xv, yv = load_mel(val_idx)
            xv = xv.to(device)
            logits_va = net(xv).cpu().numpy()
        if config.get("calibration", {}).get("temperature_fit", True):
            temp_cnn = fit_temperature(logits_va, yv.numpy())
        torch.save(
            {"state": net.state_dict(), "temp": temp_cnn, "n_mels": n_mels, "n_fft": n_fft, "hop": hop, "win": win},
            models_out / "esc50_cnn_melsmall.pt",
        )
        cnn = net

    return TrainArtifacts(
        lr_model=lr_model, cnn=cnn, temp_lr=temp_lr, temp_cnn=temp_cnn, num_classes=num_classes
    )


def _predict_lr(
    smap: Dict[int, dict],
    idx: int,
    target_sr: int,
    feats: dict,
    pack: dict,
    corrupt: Optional[Tuple[str, int, dict]] = None,
    run_seed: int = 0,
) -> np.ndarray:
    model: LogisticRegression = pack["model"]
    temp = float(pack["temp"])
    w, _sr, _ = get_waveform_label(smap, idx, target_sr)
    if corrupt is not None:
        name, sev, row = corrupt
        file_id = str(idx)
        seed = derive_example_seed(run_seed, file_id, name, sev)
        rng = np.random.default_rng(seed)
        w = apply_named(name, w, target_sr, sev - 1, row, rng)
    m = waveform_to_mfcc(
        w,
        target_sr,
        n_mfcc=int(feats.get("n_mfcc", 40)),
        n_fft=int(feats.get("n_fft", 400)),
        hop_length=int(feats.get("hop_length", 160)),
        win_length=int(feats.get("win_length", 400)),
    )[None, :]
    logits = model.decision_function(m) / temp
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _predict_cnn(
    smap: Dict[int, dict],
    idx: int,
    target_sr: int,
    feats: dict,
    ckpt: dict,
    device: torch.device,
    corrupt: Optional[Tuple[str, int, dict]] = None,
    run_seed: int = 0,
) -> np.ndarray:
    net = MelSmallCNN(num_classes=50, n_mels=int(ckpt["n_mels"])).to(device)
    net.load_state_dict(ckpt["state"])
    net.eval()
    temp = float(ckpt["temp"])
    w, _sr, _ = get_waveform_label(smap, idx, target_sr)
    if corrupt is not None:
        name, sev, row = corrupt
        file_id = str(idx)
        seed = derive_example_seed(run_seed, file_id, name, sev)
        rng = np.random.default_rng(seed)
        w = apply_named(name, w, target_sr, sev - 1, row, rng)
    mel = waveform_to_logmel(
        w,
        target_sr,
        n_mels=int(ckpt["n_mels"]),
        n_fft=int(ckpt["n_fft"]),
        hop_length=int(ckpt["hop"]),
        win_length=int(ckpt["win"]),
    )
    mel_t = torch.from_numpy(mel).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = net(mel_t).cpu().numpy() / temp
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def evaluate_split(
    config_path: Path,
    data_root: Path,
    splits_path: Path,
    models_dir: Path,
    mode: str,
    corruption_cfg_path: Path,
    out_dir: Path,
    device: torch.device,
    model_choice: str = "auto",
    artifact_tag: str | None = None,
) -> None:
    """Evaluate one model. model_choice: auto (prefer CNN if trained), lr_mfcc, cnn_melsmall.
    artifact_tag e.g. 'lr_mfcc' writes results_clean_lr_mfcc.json (sidecar); None writes primary names."""
    cfg = load_yaml(config_path)
    set_global_seed(int(cfg["run_seed"]))
    cor = load_corruption_cfg(corruption_cfg_path)
    run_seed = int(cor["global"]["run_seed"])
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    smap = _meta_map(splits)
    test_idx = splits["test"]
    ensure_esc50(Path(data_root))
    target_sr = int(cfg["sample_rate_hz"])
    feats = cfg.get("features", {})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lr_pack = None
    if (models_dir / "esc50_lr_mfcc.pkl").exists():
        lr_pack = pickle.loads((models_dir / "esc50_lr_mfcc.pkl").read_bytes())
    cnn_ckpt = None
    if (models_dir / "esc50_cnn_melsmall.pt").exists():
        cnn_ckpt = torch.load(models_dir / "esc50_cnn_melsmall.pt", map_location="cpu")

    if lr_pack is None and cnn_ckpt is None:
        raise FileNotFoundError("No trained model found in " + str(models_dir))

    use_cnn: bool
    if model_choice == "lr_mfcc":
        if lr_pack is None:
            raise FileNotFoundError("LR-MFCC checkpoint not found")
        use_cnn = False
    elif model_choice == "cnn_melsmall":
        if cnn_ckpt is None:
            raise FileNotFoundError("CNN checkpoint not found")
        use_cnn = True
    else:
        # auto: prefer CNN when available (stronger baseline for robustness reporting)
        use_cnn = cnn_ckpt is not None
        if not use_cnn and lr_pack is None:
            raise FileNotFoundError("No trained model found in " + str(models_dir))

    if use_cnn:
        name = "cnn_melsmall"

        def predict_fn(i: int, corr: Optional[Tuple[str, int, dict]]) -> np.ndarray:
            assert cnn_ckpt is not None
            return _predict_cnn(smap, i, target_sr, feats, cnn_ckpt, device, corr, run_seed=run_seed)

        temp = float(cnn_ckpt["temp"])
    else:
        name = "lr_mfcc"

        def predict_fn(i: int, corr: Optional[Tuple[str, int, dict]]) -> np.ndarray:
            assert lr_pack is not None
            return _predict_lr(smap, i, target_sr, feats, lr_pack, corr, run_seed=run_seed)

        temp = float(lr_pack["temp"])

    probs_list: List[np.ndarray] = []
    ys: List[int] = []
    for i in tqdm(test_idx, desc=f"eval {name} clean"):
        _, _, y = get_waveform_label(smap, i, target_sr)
        ys.append(y)
        probs_list.append(predict_fn(i, None))
    probs = np.vstack(probs_list)
    y_true = np.array(ys)
    metrics = {
        "accuracy": accuracy_from_probs(probs, y_true),
        "macro_f1": macro_f1_from_probs(probs, y_true),
        "nll": nll_multiclass(probs, y_true),
        "brier": brier_multiclass(probs, y_true),
        "ece": ece_top_class(probs, y_true),
    }
    ts = datetime.now(timezone.utc).isoformat()
    clean_payload = {
        "dataset": "esc50",
        "model": name,
        "split_policy": splits.get("policy", ""),
        "metrics": metrics,
        "n_examples": int(len(y_true)),
        "seed": int(cfg["run_seed"]),
        "timestamp_utc": ts,
    }
    primary = artifact_tag is None
    clean_fname = "results_clean.json" if primary else f"results_clean_{artifact_tag}.json"
    (out_dir / clean_fname).write_text(json.dumps(clean_payload, indent=2), encoding="utf-8")
    if primary:
        cal = {"n_bins": 15, "ece_top_class": metrics["ece"], "temperature": temp}
        (out_dir / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
        per_class = {"note": "top-class ECE in metrics; multiclass Brier/NLL reported", "n_classes": int(probs.shape[1])}
        (out_dir / "per_class.json").write_text(json.dumps(per_class, indent=2), encoding="utf-8")

    if mode != "corruptions":
        return

    grid: List[dict] = []
    for row in cor["corruptions"]:
        cname = row["name"]
        for sev in row["severities"]:
            probs_c: List[np.ndarray] = []
            ys_c: List[int] = []
            for i in tqdm(test_idx, desc=f"{name} {cname} sev{sev}"):
                _, _, y = get_waveform_label(smap, i, target_sr)
                ys_c.append(y)
                probs_c.append(predict_fn(i, (cname, sev, row)))
            p = np.vstack(probs_c)
            yt = np.array(ys_c)
            m = {
                "accuracy": accuracy_from_probs(p, yt),
                "macro_f1": macro_f1_from_probs(p, yt),
                "nll": nll_multiclass(p, yt),
                "brier": brier_multiclass(p, yt),
                "ece": ece_top_class(p, yt),
            }
            grid.append(
                {
                    "corruption_name": cname,
                    "severity": int(sev),
                    "n_examples": int(len(yt)),
                    "metrics": m,
                }
            )
    rc = {"dataset": "esc50", "model": name, "corruption_grid": grid}
    corr_fname = "results_corruptions.json" if primary else f"results_corruptions_{artifact_tag}.json"
    (out_dir / corr_fname).write_text(json.dumps(rc, indent=2), encoding="utf-8")
