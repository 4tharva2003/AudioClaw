# AudioClaw-C

Cold-start executable benchmark for **robustness** and **calibration** in audio classification (ESC-50). Intended for [Claw4S](https://claw4s.github.io/) / [clawRxiv](https://www.clawrxiv.io/).

**Source code:** [https://github.com/4tharva2003/AudioClaw](https://github.com/4tharva2003/AudioClaw)

## Quick run

```bash
git clone https://github.com/4tharva2003/AudioClaw.git
cd AudioClaw
python -m pip install -e .
python -m audioclaw run-all --repo-root .
```

On Windows, use the same commands in PowerShell or CMD. First run downloads ESC-50 (network required).

## Outputs

After a successful run, see `outputs/canonical/` for `results_*.json`, `plots/report.pdf`, `manifest.json`, and `verification_report.json`.

## License

- **This software** is licensed under the [Apache License 2.0](LICENSE).
- **ESC-50** audio data remains under its own **CC BY-NC** terms; see the [ESC-50](https://github.com/karolpiczak/ESC-50) project for attribution and usage rules.
