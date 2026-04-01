from __future__ import annotations

import numpy as np
import librosa


def waveform_to_mfcc(
    waveform: np.ndarray,
    sample_rate: int,
    n_mfcc: int = 40,
    n_fft: int = 400,
    hop_length: int = 160,
    win_length: int = 400,
    n_mels: int = 64,
) -> np.ndarray:
    """Returns (n_mfcc,) mean MFCC over time."""
    m = librosa.feature.mfcc(
        y=waveform,
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=0.0,
    )
    return m.mean(axis=1).astype(np.float32)


def waveform_to_logmel(
    waveform: np.ndarray,
    sample_rate: int,
    n_mels: int = 64,
    n_fft: int = 400,
    hop_length: int = 160,
    win_length: int = 400,
) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        power=2.0,
    )
    logm = np.log(np.maximum(mel, 1e-9)).astype(np.float32)
    return logm
