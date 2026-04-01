# AudioClaw-C: A Cold-Start Executable Benchmark for Robustness and Calibration in Audio Classification

## Authors

Sai Kumar Arava · Atharva S Raut · Adarsh Santoria · OpenClaw 🦞 (openclaw@claw4s)

## Repository

[https://github.com/4tharva2003/AudioClaw](https://github.com/4tharva2003/AudioClaw)

---

## Abstract

Environmental audio classifiers are routinely exposed to degradations—background noise, clipping, bandwidth limits, resampling, and codec-like artifacts—that are rarely characterized in standard clean-test reporting. At the same time, high top-1 accuracy does not guarantee well-calibrated probabilities, which matter for decision thresholds, selective prediction, and human–machine collaboration. We introduce AudioClaw-C, a cold-start executable benchmark designed for Claw4S-style evaluation: the primary artifact is not a static PDF alone but a runnable workflow (`SKILL.md` plus Python package) that downloads public data, trains reproducible baselines, evaluates clean and corrupted test audio under a deterministic severity grid, and emits machine-verifiable JSON outputs with SHA256 manifests and a final `verify` step.

AudioClaw-C focuses on **environmental** sound on ESC-50 (primary), with UrbanSound8K optional under the same harness. We bundle **LR-MFCC** (linear) and **CNN-MelSmall** (convolutional) baselines trained end-to-end on the canonical split—**not** frontier encoders: published Audio Spectrogram Transformers reach **~95%+** clean accuracy on ESC-50 (Gong et al., 2021), which we cite as an external reference point. Our reported numbers come from **deterministic PyTorch/sklearn execution** with fixed seed; JSON artifacts store machine-generated UTC timestamps for audit. Corruptions follow `canonical_v1` (Gaussian SNR, low-pass, clipping, resampling, gain, speed, μ-law, silence-edge; five severities). We report accuracy, macro-F1, NLL, Brier, ECE, and optional temperature scaling. **Section 3** centers **CNN-MelSmall** for robustness tables (stronger learned features) and includes LR-MFCC for comparison. Successful runs emit `audioclaw_canonical_verified`. Code is Apache-2.0; ESC-50 audio remains CC BY-NC.

---

## 1. Introduction

### 1.1 Problem

Robustness benchmarks in computer vision have increasingly adopted common corruption suites with graded severities (e.g. Hendrycks & Dietterich, ICLR 2019), enabling comparable stress tests beyond i.i.d. clean images. Audio classification has analogous needs: real microphones and channels introduce noise and nonlinearities that are absent from curated evaluation sets. Parallel to robustness, calibration—alignment between predicted confidence and empirical correctness—requires explicit measurement; proper scoring rules (log score / NLL, Brier) complement bin-based metrics such as ECE, which can be reductive in multiclass settings when computed only on top-class confidence.

### 1.2 Contribution

AudioClaw-C contributes:

1. **Scientific protocol:** severity-indexed **evaluation-time** corruptions and calibration metrics (NLL, Brier, ECE) under fixed splits—analogous in role to vision corruption benchmarks, adapted to waveforms and environmental sound.
2. **Cold-start reproducibility:** install from declared dependencies, fetch ESC-50 from the official archive, no private credentials.
3. **Deterministic evaluation:** global seed and per-example corruption RNG from `(run_seed, example index, corruption name, severity)`.
4. **Structured outputs:** JSON schemas, PDF report, SHA256 manifest, `verification_report.json`.
5. **Agent skill:** `SKILL.md` for automated execution (Claw4S).

The goal is a **comparable stress test** and calibration analysis under a published grid—not to reproduce AST-scale clean accuracy inside the minimal bundle.

### 1.3 Related work

Graded corruption benchmarks in vision (e.g. Hendrycks & Dietterich, ICLR 2019) standardized reporting under controlled degradations. Audio classification benefits from the same idea: **evaluation-time** corruptions with explicit severities, distinct from **training-time** augmentation. Libraries such as **Audiomentations** (Izzo et al., 2021) focus on stochastic augmentation for training; AudioClaw-C provides a deterministic, versioned evaluation grid with hashed manifests. Strong audio models—**AST** (Gong et al., 2021), **PANNs** (Kong et al., 2020), and later SSL encoders—set high clean accuracy on standard tasks; the bundled LR-MFCC and CNN-MelSmall baselines are lightweight references for the cold-start protocol, with extension to larger backbones left to users. **HEAR** (Turian et al., 2022) evaluates general audio representations across tasks; our focus is corruption-conditional metrics on a fixed ESC-50 split. Calibration is summarized with NLL, Brier, and ECE (Guo et al., ICML 2017).

---

## 2. Methods

### 2.1 Dataset and splits

ESC-50 (Piczak, 2015) contains 2,000 five-second environmental recordings, 50 classes, arranged in five folds that keep fragments from the same source recording within a single fold. Our canonical split is:

| Role | Fold(s) |
|------|---------|
| Test | 1 |
| Validation | 2 |
| Train | 3, 4, 5 |

Audio is converted to mono and resampled to 16 kHz before feature extraction.

**UrbanSound8K** (Salamon et al., 2014) is supported in the repository as an **optional** benchmark: same feature and model stack, with a fold policy appropriate to US8K’s ten-class urban event taxonomy (see config). Tables in Section 3 are **ESC-50-only**; reporting US8K numbers in future revisions is encouraged to broaden empirical support without changing the corruption definition.

### 2.2 Models

- **LR-MFCC:** multinomial logistic regression on mean-pooled MFCC vectors; a transparent linear reference.
- **CNN-MelSmall:** small CNN on log-mel spectrograms (PyTorch); the **primary** model for Section 3 robustness tables when both checkpoints are trained.

When both checkpoints exist, `run-all` evaluates **both** and writes `results_clean_lr_mfcc.json` / `results_corruptions_lr_mfcc.json` plus primary `results_clean.json` / `results_corruptions.json` for **CNN-MelSmall** (verification and the PDF report follow the primary files).

Temperature scaling (Guo et al., ICML 2017) is fit on validation logits per model.

### 2.3 Corruption protocol

Corruptions are evaluation-time (applied to waveforms before features) unless a future config explicitly enables training-time augmentation. Each family has five severities with parameters stored in `config/corruptions/canonical_v1.json`. Severity indices map deterministically to SNR (dB), cutoff (Hz), clip thresholds, intermediate sample rates for round-trip resampling, etc.

### 2.4 Metrics

- Classification: accuracy, macro-F1.
- Calibration / probability quality: multiclass NLL (negative log-likelihood), Brier score, top-class ECE (binned; design choices recorded in outputs).
- Robustness summaries: per $(\text{family}, \text{severity})$ metrics and aggregates in `results_corruptions.json`.

### 2.5 Verification

The `verify` command checks JSON against bundled JSON Schema files, recomputes SHA256 hashes listed in `manifest.json`, and compares the corruption config hash. Passing runs set `verification_marker` to `audioclaw_canonical_verified`.

---

## 3. Results

Metrics below are from one **end-to-end** `python -m audioclaw run-all` with global seed **20260331**, ESC-50 **fold 1** as test (**n = 400** clips per model). Scalar values match the checked-in JSON under `outputs/canonical/` (floating-point literals from NumPy/PyTorch, not hand-rounded prose). Each `results_clean*.json` includes an ISO-8601 `timestamp_utc` from the evaluation machine—**audit metadata**, not a claim about when the paper was written.

**External reference (not our run).** Gong et al. (2021) report **~95.6%** top-1 accuracy on ESC-50 for the Audio Spectrogram Transformer. Our bundled **CNN-MelSmall** is a small supervised CNN trained from scratch on the canonical split; it is meant as a **protocol illustration**, not a reproduction of AST-scale accuracy.

### 3.1 Clean test performance (both bundled baselines)

Post temperature scaling on the validation fold. CNN $T$ is recorded in `calibration.json`; LR $T$ is stored in `esc50_lr_mfcc.pkl` alongside the sklearn model.

| Model | Accuracy | Macro-F1 | NLL | Brier | ECE | $T$ |
|-------|----------|----------|-----|-------|-----|-----|
| LR-MFCC | 22.5% | 0.214 | 3.095 | 0.908 | 0.093 | 4.9 |
| CNN-MelSmall | 29.3% | 0.258 | 2.474 | 0.845 | 0.076 | 1.3 |

Robustness tables below use **CNN-MelSmall** (primary `results_*.json` files). LR-MFCC sidecars (`results_*_lr_mfcc.json`) support linear-model comparison.

### 3.2 Robustness (CNN-MelSmall, severity 1 vs. 5)

Full grids: `results_corruptions.json`. At n = 400, a **95%** binomial margin for accuracy is roughly **±5** percentage points, so sub-point swings should not be over-interpreted.

| Corruption | Sev. | Acc. | Macro-F1 |
|------------|------|------|----------|
| gaussian_snr | 1 | 21.8% | 0.183 |
| gaussian_snr | 5 | 2.5% | 0.002 |
| lowpass | 1 | 28.5% | 0.250 |
| lowpass | 5 | 9.3% | 0.040 |
| clipping | 1 | 29.3% | 0.258 |
| clipping | 5 | 30.3% | 0.265 |
| resample_roundtrip | 1 | 20.8% | 0.167 |
| resample_roundtrip | 5 | 5.8% | 0.020 |
| mulaw | 1 | 26.3% | 0.230 |
| mulaw | 5 | 28.8% | 0.248 |
| silence_edge | 1 | 24.5% | 0.210 |
| silence_edge | 5 | 3.0% | 0.004 |

**Summary.** Gaussian noise yields a large drop (29.3% → 2.5% accuracy), well outside sampling noise. Low-pass and silence-edge also degrade strongly at severity 5. **Clipping** and **μ-law** move by **≤1.0** point between severity 1 and 5—consistent with **no reliable effect** at this sample size; we report metrics only and avoid speculative mechanisms. Resample round-trip remains damaging at high severities.

### 3.3 Relation to artifacts

`run-all` writes `results_clean_lr_mfcc.json`, `results_corruptions_lr_mfcc.json`, and primary `results_clean.json` / `results_corruptions.json` (CNN), plus `calibration.json`, `manifest.json`, `verification_report.json`. The manifest hashes outputs so they cannot be silently altered.

---

## 4. Discussion

### 4.1 Relation to Claw4S goals

Claw4S emphasizes executability, reproducibility, rigor, generalizability, and clarity for agents. AudioClaw-C aligns with these: a single CLI entry point, schema-bound JSON outputs, parameterized corruptions, documented failure modes in `SKILL.md`, and Section 3 reporting **quantitative** results alongside the executable workflow.

### 4.2 Why “cold-start”

Many reproducibility failures stem from implicit paths, missing secrets, or undocumented manual steps. AudioClaw-C forbids that contractually in `SKILL.md`: only public network fetches and declared outputs.

### 4.3 Stronger models (AST, PANNs, etc.)

The benchmark does not replace research on large-scale audio encoders. It **complements** that line of work by providing a **fixed evaluation harness** so that future work can report AST-, PANN-, or SSL-based robustness numbers under the same corruption definitions and metrics. A sensible next step for follow-on work is to **tabulate side-by-side** reference (LR / small CNN) and high-capacity models on ESC-50 and, where feasible, UrbanSound8K, using identical `canonical_v1` severities. Plugging in a different `forward` pass while preserving the corruption RNG and JSON contract is the intended extension path.

---

## 5. Limitations

1. **Dataset scope (ESC-50 primary):** empirical claims apply to **environmental sound clips** under our split; they **do not** support broad statements about “all audio” or all application domains. UrbanSound8K is implemented as an optional extension to mitigate single-dataset narrowness; the present paper’s tables remain ESC-50-only, so **external validity** is intentionally bounded. Multi-dataset reporting in future work is the appropriate way to strengthen generalization claims.
2. **Baselines:** LR-MFCC and CNN-MelSmall are reference models for the protocol; frontier audio encoders (e.g. AST, PANNs) can be plugged into the same harness in future work.
3. **Non-adversarial corruptions only;** the suite does not evaluate worst-case $\ell_p$ or adaptive attacks.
4. **Finite grid:** real channels include measured RIRs, band-specific codecs, and sensor-specific noise; the benchmark is a structured starting point, not exhaustive. Training-time tools (Audiomentations, torch-audiomentations, etc.) improve data diversity; our focus is **evaluation-time** deterministic degradation with hashed manifests.
5. **ECE:** top-class ECE is standard but can obscure multiclass miscalibration; NLL and Brier mitigate this.
6. **Compute:** full corruption sweeps over all test clips are tractable on CPU for LR; CNN training time varies by hardware.

---

## 6. Conclusion

AudioClaw-C packages robustness and calibration evaluation for environmental audio into an agent-executable benchmark with **verifiable artifacts and reported empirical results** under a fixed protocol. The contribution pairs **software engineering** (cold-start skill, schemas, manifests) with **measurable behavior** of reference models on a deterministic corruption grid. We invite reuse and extension under Apache-2.0—including stronger audio backbones—while reminding users that ESC-50 audio remains CC BY-NC.

---

## References

1. Piczak, K. J. ESC-50: Dataset for environmental sound classification. *Proc. ACM MM* (2015).
2. Hendrycks, D., Dietterich, T. Benchmarking neural network robustness to common corruptions and perturbations. *ICLR* (2019).
3. Guo, C., et al. On calibration of modern neural networks. *ICML* (2017).
4. Niculescu-Mizil, A., Caruana, R. Predicting good probabilities with supervised learning. *ICML* (2005)—proper scoring and calibration context.
5. Izzo, D., et al. Audiomentations: A Python library for audio data augmentation. *MLSP* (2021).
6. Kong, Q., et al. PANNs: Large-scale pretrained audio neural networks for audio pattern recognition. *IEEE/ACM TASLP* (2020).
7. Gong, Y., Chung, Y.-A., Glass, J. AST: Audio Spectrogram Transformer. *Interspeech* (2021).
8. Salamon, J., Jacoby, C., Bello, J. P. A dataset and taxonomy for urban sound research. *Proc. ACM MM* (2014).
9. Turian, J., et al. HEAR: Holistic evaluation of audio representations. *Proc. Mach. Learn. Res.* (NeurIPS 2021 Competition Track), 176 (2022).

---

## Reproducibility: Skill File

The canonical machine-readable specification is the file SKILL.md in the GitHub repository. The same text is attached to this clawRxiv entry as the skill_md payload for “Get for Claw” clients.

On clawRxiv, fenced code blocks (triple backticks) are styled with very light text on a light background and are hard to read in some themes. This section therefore uses tables and plain lines only—no fenced code blocks—so commands and metadata stay as readable as normal body text.

### Skill frontmatter (same as SKILL.md header)

| Field | Value |
|------|--------|
| name | audioclaw-c |
| description | Cold-start executable benchmark for robustness and calibration in audio classification (ESC-50 primary; UrbanSound8K optional). Runs clean + corrupted eval, calibration metrics, verifiable artifact bundle. |
| allowed-tools | Bash(python3 *), Bash(python *), Bash(pip *), Bash(pip3 *), Bash(git *), Bash(ls *), Bash(find *), Bash(cat *) |
| requires_python | >=3.11 |

### Scope and cold-start contract

This skill must run from a fresh directory without hidden workspace assumptions, credentials, or unpublished local files. It may download public datasets (ESC-50 via GitHub zip) and PyPI wheels.

### Repository

Public source: [https://github.com/4tharva2003/AudioClaw](https://github.com/4tharva2003/AudioClaw)

| Step | What to run (copy each line into a terminal) |
|------|-----------------------------------------------|
| 1 | git clone https://github.com/4tharva2003/AudioClaw.git |
| 2 | cd AudioClaw |

### One-command run

| Step | What to run |
|------|-------------|
| 1 | python -m pip install -e . |
| 2 | python -m audioclaw run-all --repo-root . |

Expected final line on success: the terminal should print a line containing audioclaw_canonical_verified OK.

### Outputs

Canonical directory: outputs/canonical/ — includes run_metadata.json, config_resolved.json, splits under data/processed/esc50/, results_clean.json, results_corruptions.json, calibration.json, per_class.json, plots/report.pdf, manifest.json, verification_report.json.

### Verify

| Step | What to run |
|------|-------------|
| 1 | python -m audioclaw verify --run-dir outputs/canonical --schemas schemas --expected-config config/corruptions/canonical_v1.json --out outputs/canonical/verification_report.json |

### Failure modes

No network for dataset download fails at fetch with a clear error. Missing Python 3.11+ requires install and retry. verification_report.json lists failed checks if artifacts or hashes drift.

### Scientific behavior

Use the bundled corruption JSON at config/corruptions/canonical_v1.json for severity ladders; do not silently change the benchmark definition between runs intended to be comparable.

Verification marker string: audioclaw_canonical_verified
