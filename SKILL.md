---
name: audioclaw-c
description: Cold-start executable benchmark for robustness and calibration in audio classification (ESC-50 primary; UrbanSound8K optional). Runs clean + corrupted eval, calibration metrics, verifiable artifact bundle.
allowed-tools: Bash(python3 *), Bash(python *), Bash(pip *), Bash(pip3 *), Bash(git *), Bash(ls *), Bash(find *), Bash(cat *)
requires_python: ">=3.11"
---

# AudioClaw-C

## Scope and cold-start contract

This skill MUST run from a fresh directory without hidden workspace assumptions, credentials, or unpublished local files. It MAY download public datasets (ESC-50 via GitHub zip) and PyPI wheels.

## Repository

Public source (clone this before running):

- **https://github.com/4tharva2003/AudioClaw**

**Shell (run in order):**

1. git clone https://github.com/4tharva2003/AudioClaw.git
2. cd AudioClaw

## One-command run

**Shell (run in order):**

1. python -m pip install -e .
2. python -m audioclaw run-all --repo-root .

Expected final line on success:

- audioclaw_canonical_verified OK

## Outputs

Canonical directory: outputs/canonical/

- run_metadata.json, config_resolved.json, splits.json (under data/processed/esc50/)
- results_clean.json, results_corruptions.json, calibration.json, per_class.json
- plots/report.pdf, manifest.json, verification_report.json

## Verify

**Shell:**

python -m audioclaw verify --run-dir outputs/canonical --schemas schemas --expected-config config/corruptions/canonical_v1.json --out outputs/canonical/verification_report.json

## Failure modes

- No network for dataset download → fails at fetch with a clear error.
- Missing Python 3.11+ → install and retry.
- verification_report.json lists failed checks if artifacts or hashes drift.

## Scientific behavior

Use the bundled corruption JSON at config/corruptions/canonical_v1.json for severity ladders; do not silently change the benchmark definition between runs intended to be comparable.
