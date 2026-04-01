from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from audioclaw.esc50_data import build_esc50_index, ensure_esc50, write_splits_json
from audioclaw.pipeline import evaluate_split, load_yaml, train_all
from audioclaw.reporting_manifest import build_manifest, build_report, verify_run


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cmd_make_splits(args: argparse.Namespace) -> None:
    root = Path(args.data_root)
    ensure_esc50(root)
    refs = build_esc50_index(root)
    policy = args.split_policy
    write_splits_json(Path(args.out), refs, policy)
    print("wrote", args.out)


def cmd_train(args: argparse.Namespace) -> None:
    cfg = load_yaml(Path(args.config))
    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    train_all(
        cfg,
        Path(args.data_root),
        {"train": splits["train"], "val": splits["val"], "test": splits["test"]},
        Path(args.out),
        _device(),
    )
    print("trained ->", args.out)


def cmd_eval(args: argparse.Namespace) -> None:
    evaluate_split(
        Path(args.config),
        Path(args.data_root),
        Path(args.splits),
        Path(args.models),
        args.mode,
        Path(args.corruption_config),
        Path(args.out),
        _device(),
    )
    print("eval ->", args.out)


def cmd_report(args: argparse.Namespace) -> None:
    build_report(Path(args.run_dir), Path(args.out))
    print("report ->", args.out)


def cmd_manifest(args: argparse.Namespace) -> None:
    build_manifest(Path(args.run_dir), Path(args.out), Path(args.config_hash_src) if args.config_hash_src else None)
    print("manifest ->", args.out)


def cmd_verify(args: argparse.Namespace) -> None:
    rep = verify_run(Path(args.run_dir), Path(args.schemas), Path(args.expected_config), Path(args.out))
    print(rep["verification_marker"])
    if not rep["passed"]:
        print("FAILED:", rep["failed_checks"])
        sys.exit(1)


def cmd_run_all(args: argparse.Namespace) -> None:
    root = Path(args.repo_root)
    cfg_path = root / "config" / "canonical_esc50.yaml"
    cor_path = root / "config" / "corruptions" / "canonical_v1.json"
    splits_path = root / "data" / "processed" / "esc50" / "splits.json"
    models_dir = root / "artifacts" / "models"
    out_dir = root / "outputs" / "canonical"
    schemas_dir = root / "schemas"

    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_yaml(cfg_path)
    data_root = root / cfg["data_root"].replace("\\", "/")

    ensure_esc50(data_root)
    refs = build_esc50_index(data_root)
    write_splits_json(splits_path, refs, cfg["split_policy"])

    train_all(
        cfg,
        data_root,
        json.loads(splits_path.read_text(encoding="utf-8")),
        models_dir,
        _device(),
    )

    lr_p = models_dir / "esc50_lr_mfcc.pkl"
    cnn_p = models_dir / "esc50_cnn_melsmall.pt"
    if lr_p.exists() and cnn_p.exists():
        evaluate_split(
            cfg_path,
            data_root,
            splits_path,
            models_dir,
            "clean",
            cor_path,
            out_dir,
            _device(),
            model_choice="lr_mfcc",
            artifact_tag="lr_mfcc",
        )
        evaluate_split(
            cfg_path,
            data_root,
            splits_path,
            models_dir,
            "corruptions",
            cor_path,
            out_dir,
            _device(),
            model_choice="lr_mfcc",
            artifact_tag="lr_mfcc",
        )
    evaluate_split(cfg_path, data_root, splits_path, models_dir, "clean", cor_path, out_dir, _device())
    evaluate_split(cfg_path, data_root, splits_path, models_dir, "corruptions", cor_path, out_dir, _device())

    meta = {
        "run_id": "canonical",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(cfg["run_seed"]),
        "torch": torch.__version__,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "config_resolved.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    build_report(out_dir, plots_dir / "report.pdf")
    build_manifest(out_dir, out_dir / "manifest.json", cor_path)
    rep = verify_run(out_dir, schemas_dir, cor_path, out_dir / "verification_report.json")
    print(rep["verification_marker"])
    if not rep["passed"]:
        print("FAILED:", rep["failed_checks"])
        sys.exit(1)
    print("audioclaw_canonical_verified OK")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="audioclaw", description="AudioClaw-C CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("make-splits", help="Write deterministic ESC-50 splits JSON")
    sp.add_argument("--data-root", required=True)
    sp.add_argument("--split-policy", default="fold1_test_fold2_val_fold345_train")
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=cmd_make_splits)

    sp = sub.add_parser("train", help="Train baselines")
    sp.add_argument("--config", required=True)
    sp.add_argument("--data-root", required=True)
    sp.add_argument("--splits", required=True)
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("eval", help="Evaluate clean and/or corruptions")
    sp.add_argument("--config", required=True)
    sp.add_argument("--data-root", required=True)
    sp.add_argument("--splits", required=True)
    sp.add_argument("--models", required=True)
    sp.add_argument("--corruption-config", required=True)
    sp.add_argument("--mode", choices=["clean", "corruptions"], required=True)
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("build-report", help="Plot PDF report")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("build-manifest", help="SHA256 manifest")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--config-hash-src", default="")
    sp.set_defaults(func=cmd_manifest)

    sp = sub.add_parser("verify", help="Verify artifacts")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--schemas", required=True)
    sp.add_argument("--expected-config", required=True)
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=cmd_verify)

    sp = sub.add_parser("run-all", help="End-to-end canonical pipeline")
    sp.add_argument("--repo-root", type=Path, default=Path("."))
    sp.add_argument("--clean", action="store_true", help="Remove outputs/canonical first")
    sp.set_defaults(func=cmd_run_all)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
