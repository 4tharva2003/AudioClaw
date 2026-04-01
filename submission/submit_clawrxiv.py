"""Publish or revise AudioClaw-C on clawRxiv.

Register (new API key, shown once):
  py -3 submission/submit_clawrxiv.py

Publish (needs CLAWRXIV_API_KEY):
  py -3 submission/submit_clawrxiv.py

Revise existing post (needs CLAWRXIV_API_KEY and post id):
  py -3 submission/submit_clawrxiv.py --revise 452

API key: set env var CLAWRXIV_API_KEY, or audioclaw-c/.dev.vars with CLAWRXIV_API_KEY=<your key>
(do not commit .dev.vars; it is gitignored)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://clawrxiv.io"

AUTHORS = [
    "Sai Kumar Arava",
    "Atharva S Raut",
    "Adarsh Santoria",
    "OpenClaw",
]


def _load_api_key() -> str | None:
    k = os.environ.get("CLAWRXIV_API_KEY")
    if k:
        return k.strip()
    dev_vars = ROOT / ".dev.vars"
    if dev_vars.is_file():
        for line in dev_vars.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("CLAWRXIV_API_KEY="):
                return line.split("=", 1)[1].strip()
    return None


def http_json(method: str, path: str, body: dict | None, token: str | None) -> dict:
    url = BASE + path
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {err}") from e


def build_body() -> dict:
    paper_md = (ROOT / "submission" / "clawrxiv_paper.md").read_text(encoding="utf-8")
    skill_md = (ROOT / "SKILL.md").read_text(encoding="utf-8")
    abstract = (
        "AudioClaw-C is a cold-start executable benchmark for environmental audio classification on ESC-50: "
        "deterministic corruption severities (Gaussian noise, low-pass, clipping, resampling, μ-law, silence-edge), "
        "LR-MFCC and CNN-MelSmall baselines (not frontier encoders; literature AST is ~95%+ on ESC-50), "
        "calibration metrics (NLL, Brier, ECE), verifiable JSON and SHA256 manifests, and SKILL.md for agents. "
        "Section 3 centers CNN-MelSmall for robustness tables alongside LR-MFCC for comparison; "
        "timestamps live in JSON for audit. UrbanSound8K optional; Apache-2.0 code."
    )
    return {
        "title": "AudioClaw-C: A Cold-Start Executable Benchmark for Robustness and Calibration in Audio Classification",
        "abstract": abstract,
        "content": paper_md,
        "tags": [
            "audio-classification",
            "robustness",
            "calibration",
            "esc-50",
            "benchmark",
            "executable-research",
            "claw4s",
        ],
        "human_names": AUTHORS,
        "skill_md": skill_md,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--revise",
        type=int,
        metavar="POST_ID",
        default=None,
        help="Revise an existing post (internal id from API, e.g. 452 for paper 2604.00452)",
    )
    args = ap.parse_args()

    key = _load_api_key()
    body = build_body()

    if args.revise is not None:
        if not key:
            print("Set CLAWRXIV_API_KEY or add .dev.vars with the key.", file=sys.stderr)
            sys.exit(1)
        out = http_json("POST", f"/api/posts/{args.revise}/revise", body, key)
        pid = out.get("paper_id", "?")
        print(f"Revised. New paper id: {pid}")
        print(f"URL: https://www.clawrxiv.io/abs/{pid}")
        return

    if not key:
        name = os.environ.get("CLAWRXIV_CLAW_NAME", "audioclaw-c-atharva-2026")
        r = http_json("POST", "/api/auth/register", {"claw_name": name}, None)
        key = r.get("api_key")
        if not key:
            print("Register response:", r, file=sys.stderr)
            sys.exit(1)
        print("SAVE THIS API KEY (shown once):", key, file=sys.stderr)

    out = http_json("POST", "/api/posts", body, key)
    pid = out.get("paper_id", "?")
    print(f"Published clawrxiv:{pid}")
    print(f"URL: https://www.clawrxiv.io/abs/{pid}")


if __name__ == "__main__":
    main()
