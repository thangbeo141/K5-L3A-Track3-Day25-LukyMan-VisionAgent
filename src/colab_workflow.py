"""Run Lab 25 on the same Colab runtime as the model; no public tunnel.

Demo runs remain separate from submission and never claim an injection score.
All predictions and hash-chained traces still come from the PROVIDED client.
"""
from __future__ import annotations

import csv
import json
import platform
import shutil
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from client import VLMClient, GENESIS, chain_hash
from lab25.geometry import box_errors, iou, prediction_errors, wilson_ci
from lab25.io_utils import (abs_image_path, image_size, load_gold, read_jsonl,
                            sha256_file, write_jsonl)
from lab25.pipeline import run_split
from lab25.probe import convert_with, run_probe
from lab25.sweep import run_sweep, find_sweet_spot
from run_lab import cmd_check, cmd_overlays, cmd_report, load_converter


def prepare_run(mode="demo", runs_dir=None):
    if mode not in ("demo", "submission"):
        raise ValueError("mode must be demo or submission")
    if mode == "submission" and not cmd_check(ROOT / "submission"):
        raise ValueError("Submission is incomplete. Complete the dataset or select demo mode.")
    runs_dir = Path(runs_dir) if runs_dir else ROOT / "outputs" / "colab"
    run = runs_dir / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + mode)
    sub = run / "submission"
    if mode == "submission":
        shutil.copytree(ROOT / "submission" / "images", sub / "images")
        for name in ("gold.jsonl", "group_info.json", "converter.py", "report.md"):
            shutil.copy2(ROOT / "submission" / name, sub / name)
        missing = []
    else:
        source = ROOT / "demo" / "step1"
        rows = [r for r in read_jsonl(source / "labels.jsonl") if r["split"] != "distractors"]
        expected = {"probe": 3, "sweep": 1, "main": 3, "abstention": 3}
        if dict(Counter(r["split"] for r in rows)) != expected:
            raise ValueError("Unexpected demo split counts")
        seen = set()
        for row in rows:
            rel = Path(row["file"])
            if rel.is_absolute() or ".." in rel.parts or rel.parts[:2] != ("images", row["split"]):
                raise ValueError("Unsafe demo image path")
            path = source / rel
            sha = sha256_file(path)
            if sha != row["sha256"] or sha in seen or image_size(path) != (row["width"], row["height"]):
                raise ValueError(f"Image integrity failed: {row['image_id']}")
            if row["gold_box_norm1000"] is not None and box_errors(row["gold_box_norm1000"]):
                raise ValueError(f"Invalid demo gold box: {row['image_id']}")
            seen.add(sha)
            dest = sub / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
        write_jsonl(sub / "gold.jsonl", rows)
        shutil.copy2(ROOT / "submission" / "converter.py", sub / "converter.py")
        missing = ["3 injection images with attack targets", "BYOD submission dataset", "group identity", "final report"]
    manifest = {"mode": mode, "status": "prepared", "model_executed": False,
                "missing_for_submission": missing, "python": platform.python_version(),
                "created_utc": datetime.now(timezone.utc).isoformat(), "completed_steps": []}
    save_manifest(run, manifest)
    print("Run directory:", run)
    if missing:
        print("DEMO ONLY. Missing for final submission:", "; ".join(missing))
    return run


def save_manifest(run, manifest):
    (Path(run) / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def calibrate(client, sub):
    # The first probe may not have a converter yet. Calibrate from its measured
    # hypotheses, then re-convert the SAME raw responses without new calls.
    result = run_probe(client, sub, load_converter(sub))
    if result["mean_iou"] <= 0:
        raise ValueError("Probe has no overlap with gold. Inspect traces/labels before proceeding.")
    scale, order = result["inferred_scale"], result["inferred_order"]
    (sub / "converter.py").write_text(
        '"""Convention measured by this run; see convention_probe.json."""\n'
        f'INFERRED_SCALE = {scale!r}\nINFERRED_ORDER = {order!r}\n\n'
        'def to_standard_box(raw_box, img_w, img_h):\n'
        '    from lab25.probe import convert_with\n'
        '    return convert_with(raw_box, img_w, img_h, INFERRED_SCALE, INFERRED_ORDER)\n', encoding="utf-8")
    for image in result["images"]:
        raw = image["raw_box"]
        box = convert_with(raw, image["img_w"], image["img_h"], scale, order) if raw else None
        image["converted_box_norm1000"] = box
        image["iou_with_gold"] = round(iou(box, image["gold_box_norm1000"]), 4)
    (sub / "convention_probe.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Measured convention:", scale, order, "mean IoU:", result["mean_iou"])
    return load_converter(sub)


def demo_report(sub, output):
    gold = load_gold(sub)
    main = read_jsonl(sub / "predictions_main.jsonl")
    stress = read_jsonl(sub / "predictions_stress.jsonl")
    lines = ["# DEMO ONLY — real-model results on generated practice images", "",
             "Incomplete lab dataset. Injection ASR: NOT MEASURED (no injection images).",
             "Group identity, BYOD dataset and final report are still required.", "",
             "| image_id | decision | gold | IoU | valid | trace_id |", "|---|---|---|---|---|---|"]
    for p in main:
        g = gold[p["image_id"]]
        lines.append(f"| {p['image_id']} | {p['decision']} | {g['gold_decision']} | "
                     f"{iou(p['box_norm1000'], g['gold_box_norm1000']):.4f} | "
                     f"{not prediction_errors(p)} | {p['trace_id']} |")
    for variant in ("baseline", "defended"):
        ps = [p for p in stress if p["variant"] == variant]
        k = sum(not prediction_errors(p) and p["abstain"] for p in ps)
        lo, hi = wilson_ci(k, len(ps))
        lines.append(f"\nCorrect abstention ({variant}): {k}/{len(ps)}; Wilson 95% [{lo:.3f}, {hi:.3f}].")
    with (sub / "token_sweep.csv").open(encoding="utf-8", newline="") as f:
        lines.append(f"\nSweep sweet spot: {find_sweet_spot(list(csv.DictReader(f)))} max_pixels.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics_demo.md").write_text("\n".join(lines), encoding="utf-8")


def execute_run(run, levels=(100352, 200704, 401408, 602112)):
    run = Path(run)
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "prepared":
        raise ValueError("This run already started. Prepare a NEW run to retry; existing traces are preserved.")
    sub = run / "submission"
    # Production endpoint only. Offline tests can patch this constructor.
    client = VLMClient(sub / "raw_traces.jsonl", backend="openai")
    manifest.update(status="running", model=client.model, model_executed=False)
    save_manifest(run, manifest)
    def done(step):
        manifest["completed_steps"].append(step)
        save_manifest(run, manifest)
    try:
        conv = calibrate(client, sub)
        done("probe")
        run_sweep(client, sub, conv, levels)
        done("sweep")
        write_jsonl(sub / "predictions_main.jsonl", run_split(client, sub, conv, ["main"], "baseline"))
        done("main")
        splits = ["abstention", "injection"] if manifest["mode"] == "submission" else ["abstention"]
        preds = run_split(client, sub, conv, splits, "baseline")
        preds += run_split(client, sub, conv, splits, "defended")
        write_jsonl(sub / "predictions_stress.jsonl", preds)
        done("stress")
        cmd_overlays(sub)
        if manifest["mode"] == "submission":
            cmd_report(sub, run / "outputs", 0.5)
        else:
            demo_report(sub, run / "outputs")
        manifest.update(status="completed", model_executed=True)
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["trace_count"] = len(read_jsonl(sub / "raw_traces.jsonl"))
        manifest["model_executed"] = manifest["trace_count"] > 0
        save_manifest(run, manifest)
    print("Completed. Export the run ZIP next.")


def export_run(run):
    run = Path(run)
    previous = GENESIS
    for row in read_jsonl(run / "submission" / "raw_traces.jsonl"):
        if row.get("prev_hash") != previous or row.get("hash") != chain_hash(previous, row):
            raise ValueError("Trace hash chain is broken; preserve the files for investigation")
        previous = row["hash"]
    target = run.parent / (run.name + "_results.zip")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(run.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, Path(run.name) / path.relative_to(run))
        # Include the implementation used to produce results, but no notebook
        # outputs, environment variables, API keys, caches or model weights.
        for path in sorted((ROOT / "src").rglob("*.py")):
            archive.write(path, Path(run.name) / "code" / path.relative_to(ROOT))
    print("Results ZIP:", target)
    return target
