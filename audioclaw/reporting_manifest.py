from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import jsonschema
import matplotlib.pyplot as plt
import numpy as np

from audioclaw.hashing import sha256_bytes, sha256_file


def build_report(run_dir: Path, out_pdf: Path) -> None:
    run_dir = Path(run_dir)
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    clean_path = run_dir / "results_clean.json"
    corr_path = run_dir / "results_corruptions.json"
    clean = json.loads(clean_path.read_text(encoding="utf-8")) if clean_path.exists() else {}
    corr = json.loads(corr_path.read_text(encoding="utf-8")) if corr_path.exists() else {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    m = clean.get("metrics", {})
    axes[0, 0].bar(["acc", "macro_f1", "ece"], [m.get("accuracy", 0), m.get("macro_f1", 0), m.get("ece", 0)])
    axes[0, 0].set_title("Clean metrics")
    grid = corr.get("corruption_grid", [])
    if grid:
        names = [f"{g['corruption_name']}\nS{g['severity']}" for g in grid[:12]]
        accs = [g["metrics"]["accuracy"] for g in grid[:12]]
        axes[0, 1].barh(names, accs)
        axes[0, 1].set_title("Accuracy (subset of corruption grid)")
    else:
        axes[0, 1].text(0.1, 0.5, "No corruption results")
    axes[1, 0].axis("off")
    axes[1, 0].text(0, 0.8, json.dumps(m, indent=2)[:1200], fontsize=8, family="monospace")
    axes[1, 1].axis("off")
    fig.suptitle("AudioClaw-C report")
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


def build_manifest(run_dir: Path, out_path: Path, extra_config_path: Path | None = None) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    out_path = Path(out_path)
    artifacts: List[Dict[str, Any]] = []
    for p in sorted(run_dir.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        if p.suffix.lower() in {".json", ".pdf", ".png"}:
            rel = str(p.relative_to(run_dir)).replace("\\", "/")
            data = p.read_bytes()
            artifacts.append({"path": rel, "bytes": len(data), "sha256": sha256_bytes(data)})
    cfg_hash = ""
    if extra_config_path and Path(extra_config_path).exists():
        cfg_hash = sha256_file(Path(extra_config_path))
    payload = {"artifacts": artifacts, "config_sha256": cfg_hash}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def verify_run(
    run_dir: Path,
    schemas_dir: Path,
    expected_config_path: Path,
    out_path: Path,
) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    schemas_dir = Path(schemas_dir)
    failed: List[str] = []
    for name, fname in [
        ("results_clean", "results_clean.schema.json"),
        ("results_corruptions", "results_corruptions.schema.json"),
        ("calibration", "calibration.schema.json"),
    ]:
        p = run_dir / (name + ".json")
        if not p.exists():
            if name == "results_corruptions":
                continue
            failed.append(f"missing:{p.name}")
            continue
        schema = json.loads((schemas_dir / fname).read_text(encoding="utf-8"))
        try:
            jsonschema.validate(instance=json.loads(p.read_text(encoding="utf-8")), schema=schema)
        except jsonschema.ValidationError as e:
            failed.append(f"{p.name}:{e.message}")

    man_path = run_dir / "manifest.json"
    if man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        schema = json.loads((schemas_dir / "manifest.schema.json").read_text(encoding="utf-8"))
        try:
            jsonschema.validate(instance=man, schema=schema)
        except jsonschema.ValidationError as e:
            failed.append(f"manifest:{e.message}")
        cfg_sha = sha256_file(expected_config_path)
        if man.get("config_sha256") and man["config_sha256"] != cfg_sha:
            failed.append("config_sha256_mismatch")
        for art in man.get("artifacts", []):
            rel = art["path"]
            fp = run_dir / rel
            if not fp.exists():
                failed.append(f"missing artifact:{rel}")
                continue
            if sha256_file(fp) != art["sha256"]:
                failed.append(f"hash mismatch:{rel}")
    else:
        failed.append("missing:manifest.json")

    passed = len(failed) == 0
    marker = "audioclaw_canonical_verified" if passed else "audioclaw_canonical_failed"
    rep = {"passed": passed, "failed_checks": failed, "verification_marker": marker}
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
