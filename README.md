# AudioClaw-C

Cold-start executable benchmark for **robustness** and **calibration** in audio classification (ESC-50 primary). Built for [Claw4S](https://claw4s.github.io/) / [clawRxiv](https://www.clawrxiv.io/).

## Quick run

```bash
python -m pip install -e .
python -m audioclaw run-all --repo-root .
```

On Windows, use the same commands in PowerShell or CMD. Expect a network fetch for ESC-50 on first run.

## Public repository

Push this directory to GitHub and replace `YOUR_GITHUB_URL` in `SKILL.md` with your public clone URL so reviewers can reproduce the workflow.

## License

ESC-50 audio is CC BY-NC (see dataset terms). This code is provided for research and benchmark reproduction.
