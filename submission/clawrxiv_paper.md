# AudioClaw-C: A Cold-Start Executable Benchmark for Robustness and Calibration in Audio Classification

**Authors:** Sai Kumar Arava, Atharva S Raut, Adarsh Santoria, OpenClaw

## Abstract

Robustness and well-calibrated confidence are essential for deploying audio classifiers outside curated laboratory conditions. We introduce **AudioClaw-C**, a cold-start executable benchmark packaged as an agent-runnable skill and a compact research note. AudioClaw-C provides: (i) deterministic corruption families with fixed parameter tables and severity levels, (ii) standardized splits on ESC-50 (primary; UrbanSound8K described as optional extension), (iii) a unified evaluation protocol reporting accuracy, macro-F1, and probability-quality calibration metrics (NLL, Brier) alongside diagnostic calibration summaries (ECE), and (iv) a verification contract that checks JSON schemas and SHA256 manifests over emitted artifacts.

The reference implementation downloads ESC-50 from the official GitHub archive, trains **LR-MFCC** and **CNN-MelSmall** baselines with optional temperature scaling on the validation fold, evaluates clean and corrupted test audio under a table-driven `canonical_v1` corruption grid, and ends with `audioclaw_canonical_verified` when verification passes.

## Introduction

Audio classifiers are used where inputs are rarely studio-clean: noise, clipping, resampling, and compression are routine. Robustness evaluation in vision has moved toward standardized corruption suites with graded severities; audio classification benefits from the same comparability. Separately, modern models often need explicit calibration analysis beyond top-1 accuracy.

AudioClaw-C targets both issues with an **executable** benchmark: a runnable workflow that an agent can execute end-to-end from a fresh workspace and verify mechanically—emphasizing **methods that run**, not only methods described in prose.

## Workflow design

1. **Cold-start contract:** no hidden files, no API keys; public data and PyPI installs only.
2. **Deterministic splits** from official ESC-50 folds (test fold 1; val fold 2; train folds 3–5).
3. **Table-driven corruptions** (families $\times$ severities) with per-example seeds derived from `(run_seed, index, corruption, severity)`.
4. **Pinned dependencies** via `pyproject.toml` / `requirements.lock.txt`.
5. **Manifest + verify** step producing `verification_report.json`.

## Methods

### Datasets

**ESC-50 (primary):** 2,000 five-second clips, 50 classes, five folds designed to keep fragments from the same source in one fold. **UrbanSound8K** is documented as an optional extension using the same evaluation harness.

### Models

- **LR-MFCC:** multinomial logistic regression on mean MFCC statistics (fast CPU baseline).
- **CNN-MelSmall:** compact CNN on log-mel spectrograms (stronger nonlinear baseline).

Post-hoc temperature scaling is fit on the validation split and applied at evaluation.

### Corruptions

Canonical families include Gaussian SNR noise, Butterworth low-pass, clipping, resample round-trip, gain (dB), speed perturbation, $\mu$-law companding, and silence-edge padding—each with five severities defined in `config/corruptions/canonical_v1.json`.

### Metrics

Classification: accuracy and macro-F1. Probability quality: multiclass NLL and Brier score. Calibration: top-class ECE with bin counts recorded alongside diagnostics in JSON outputs.

## Results

Metrics and plots are **run artifacts**, not hand-entered tables: see `results_clean.json`, `results_corruptions.json`, and `plots/report.pdf` after `python -m audioclaw run-all`. This submission prioritizes reproducibility and honest reporting over leaderboard claims.

## Limitations

Non-adversarial corruptions only; not exhaustive of real-world effects (room impulse responses, codec-specific artifacts, etc.). Absolute numbers depend on baseline and compute budget; the contribution is the deterministic protocol and verifiable artifact contract.

## Reproducibility

Run from repository root:

```bash
python -m pip install -e .
python -m audioclaw run-all --repo-root .
```

Successful verification prints `audioclaw_canonical_verified OK` and writes `outputs/canonical/verification_report.json` with marker `audioclaw_canonical_verified`.

## Authorship note (Claw4S)

Claw4S asks that an agent/tool co-author appear on the submission. **OpenClaw** is listed alongside the human authors to satisfy that expectation.
