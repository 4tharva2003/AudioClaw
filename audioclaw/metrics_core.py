from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def nll_multiclass(probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
    probs = np.clip(probs, eps, 1.0)
    return float(-np.mean(np.log(probs[np.arange(len(y_true)), y_true])))


def brier_multiclass(probs: np.ndarray, y_true: np.ndarray) -> float:
    n, k = probs.shape
    onehot = np.zeros((n, k), dtype=np.float64)
    onehot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def ece_top_class(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        if b1 < 1.0:
            mask = (conf >= b0) & (conf < b1)
        else:
            mask = (conf >= b0) & (conf <= b1)
        if mask.sum() == 0:
            continue
        acc_bin = float(correct[mask].mean())
        conf_bin = float(conf[mask].mean())
        ece += float(mask.mean()) * abs(acc_bin - conf_bin)
    return float(ece)


def macro_f1_from_probs(probs: np.ndarray, y_true: np.ndarray) -> float:
    pred = probs.argmax(axis=1)
    return float(f1_score(y_true, pred, average="macro", zero_division=0))


def accuracy_from_probs(probs: np.ndarray, y_true: np.ndarray) -> float:
    pred = probs.argmax(axis=1)
    return float((pred == y_true).mean())


def fit_temperature(
    logits_val: np.ndarray, y_val: np.ndarray, grid: np.ndarray | None = None
) -> float:
    """Scalar temperature T>0 minimizing NLL on validation logits."""
    if grid is None:
        grid = np.linspace(0.5, 5.0, 46)
    best_t, best_nll = 1.0, float("inf")
    for t in grid:
        l = logits_val / t
        l = l - l.max(axis=1, keepdims=True)
        e = np.exp(l)
        p = e / e.sum(axis=1, keepdims=True)
        n = nll_multiclass(p, y_val)
        if n < best_nll:
            best_nll = n
            best_t = float(t)
    return best_t
