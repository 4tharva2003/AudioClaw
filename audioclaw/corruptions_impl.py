from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy import signal

Waveform = np.ndarray


def _rms(x: Waveform) -> np.ndarray:
    return np.sqrt(np.mean(x**2) + 1e-12)


def apply_gaussian_snr(waveform: Waveform, sr: int, snr_db: float, rng: np.random.Generator) -> Waveform:
    x = waveform.astype(np.float64).copy()
    rms_x = float(_rms(x))
    n = rng.standard_normal(x.shape).astype(np.float64)
    n = n / (_rms(n) + 1e-12)
    scale = rms_x / (10.0 ** (snr_db / 20.0))
    y = np.clip(x + scale * n, -1.0, 1.0)
    return y.astype(np.float32)


def apply_lowpass(waveform: Waveform, sr: int, cutoff_hz: float) -> Waveform:
    x = waveform.astype(np.float64)
    nyq = sr / 2.0
    wn = min(cutoff_hz / nyq, 0.99)
    b, a = signal.butter(6, wn, btype="low")
    y = signal.lfilter(b, a, x)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def apply_clipping(waveform: Waveform, sr: int, abs_threshold: float) -> Waveform:
    return np.clip(waveform.astype(np.float32), -abs_threshold, abs_threshold)


def _resample_np(x: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    import librosa

    return librosa.resample(x.astype(np.float64), orig_sr=sr, target_sr=target_sr).astype(np.float32)


def apply_resample_roundtrip(waveform: Waveform, sr: int, sr_low: int) -> Waveform:
    x_low = _resample_np(waveform, sr, sr_low)
    x_back = _resample_np(x_low, sr_low, sr)
    if x_back.shape[-1] != waveform.shape[-1]:
        t = waveform.shape[-1]
        if x_back.shape[-1] > t:
            x_back = x_back[:t]
        else:
            x_back = np.pad(x_back, (0, t - x_back.shape[-1]))
    return np.clip(x_back, -1.0, 1.0).astype(np.float32)


def apply_gain_db(waveform: Waveform, sr: int, gain_db: float) -> Waveform:
    g = 10.0 ** (gain_db / 20.0)
    return np.clip(waveform.astype(np.float32) * g, -1.0, 1.0).astype(np.float32)


def apply_speed_resample(waveform: Waveform, sr: int, speed: float) -> Waveform:
    new_sr = int(round(sr * speed))
    x_sp = _resample_np(waveform, sr, new_sr)
    x_back = _resample_np(x_sp, new_sr, sr)
    t = waveform.shape[-1]
    if x_back.shape[-1] >= t:
        x_back = x_back[:t]
    else:
        x_back = np.pad(x_back, (0, t - x_back.shape[-1]))
    return np.clip(x_back, -1.0, 1.0).astype(np.float32)


def apply_mulaw(waveform: Waveform, sr: int, mu: float) -> Waveform:
    x = np.clip(waveform.astype(np.float64), -1.0, 1.0)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    yq = np.round((y + 1.0) / 2.0 * 255.0).astype(np.int32)
    yq = np.clip(yq, 0, 255)
    y2 = yq.astype(np.float64) / 255.0 * 2.0 - 1.0
    z = np.sign(y2) * (1.0 / mu) * (np.power(1.0 + mu, np.abs(y2)) - 1.0)
    return np.clip(z, -1.0, 1.0).astype(np.float32)


def apply_silence_edge(waveform: Waveform, sr: int, pad_frac: float) -> Waveform:
    t = waveform.shape[-1]
    pad = int(round(t * pad_frac))
    if pad <= 0 or 2 * pad >= t:
        return waveform.astype(np.float32)
    out = np.zeros_like(waveform, dtype=np.float32)
    out[pad : t - pad] = waveform[pad : t - pad]
    return np.clip(out, -1.0, 1.0)


def apply_named(
    name: str,
    waveform: Waveform,
    sr: int,
    severity_idx: int,
    params: Dict[str, Any],
    rng: np.random.Generator,
) -> Waveform:
    if name == "gaussian_snr":
        snr = float(params["snr_db"][severity_idx])
        return apply_gaussian_snr(waveform, sr, snr, rng)
    if name == "lowpass":
        co = float(params["cutoff_hz"][severity_idx])
        return apply_lowpass(waveform, sr, co)
    if name == "clipping":
        th = float(params["abs_threshold"][severity_idx])
        return apply_clipping(waveform, sr, th)
    if name == "resample_roundtrip":
        slo = int(params["sr_low"][severity_idx])
        return apply_resample_roundtrip(waveform, sr, slo)
    if name == "gain_db":
        gdb = float(params["gain_db"][severity_idx])
        return apply_gain_db(waveform, sr, gdb)
    if name == "speed_resample":
        sp = float(params["speed"][severity_idx])
        return apply_speed_resample(waveform, sr, sp)
    if name == "mulaw":
        mu = float(params["mu"][severity_idx])
        return apply_mulaw(waveform, sr, mu)
    if name == "silence_edge":
        pf = float(params["pad_frac"][severity_idx])
        return apply_silence_edge(waveform, sr, pf)
    raise ValueError(f"Unknown corruption: {name}")
