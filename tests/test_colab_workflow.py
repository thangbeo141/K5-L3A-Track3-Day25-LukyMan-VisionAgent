"""Colab orchestration: measured calibration, honest partial data, intact exports."""
import json
import zipfile
from pathlib import Path

import pytest

import colab_workflow as workflow
from client import VLMClient, TraceLogger
from lab25.io_utils import read_jsonl


def test_demo_runs_and_exports_without_fabricated_injection(tmp_path, monkeypatch):
    run = workflow.prepare_run("demo", tmp_path)
    rows = read_jsonl(run / "submission" / "gold.jsonl")
    assert len(rows) == 10
    assert not any(r["split"] in ("distractors", "injection") for r in rows)
    monkeypatch.setattr(workflow, "VLMClient", lambda path, **kw: VLMClient(path, backend="mock"))
    workflow.execute_run(run)
    manifest = json.loads((run / "run_manifest.json").read_text())
    assert manifest["status"] == "completed" and manifest["model"] == "mock-vlm"
    assert manifest["missing_for_submission"]
    assert len(read_jsonl(run / "submission" / "predictions_main.jsonl")) == 3
    assert len(read_jsonl(run / "submission" / "predictions_stress.jsonl")) == 6
    report = (run / "outputs" / "metrics_demo.md").read_text(encoding="utf-8")
    assert "NOT MEASURED" in report
    target = workflow.export_run(run)
    with zipfile.ZipFile(target) as archive:
        names = archive.namelist()
        assert any(n.endswith("raw_traces.jsonl") for n in names)
        assert any(n.endswith("inv_01.png") and "/overlays/" in n for n in names)
        assert not any(n.endswith(".ipynb") or ".env" in n or "__pycache__" in n for n in names)
    with pytest.raises(ValueError, match="already started"):
        workflow.execute_run(run)


def test_calibration_uses_measured_convention_without_recalling_model(tmp_path):
    run = workflow.prepare_run("demo", tmp_path)
    sub = run / "submission"
    gold = {r["image_id"]: r for r in read_jsonl(sub / "gold.jsonl")}

    class RelativeYXYXClient:
        model = "test-only"
        calls = 0

        def chat(self, *args, **kwargs):
            self.calls += 1
            box = gold[kwargs["image_id"]]["gold_box_norm1000"]
            raw = [box[i] / 1000 for i in (1, 0, 3, 2)]
            return {"text": json.dumps({"bbox_2d": raw}), "trace_id": str(self.calls)}

    client = RelativeYXYXClient()
    converter = workflow.calibrate(client, sub)
    assert client.calls == 3
    assert (converter.INFERRED_SCALE, converter.INFERRED_ORDER) == ("relative01", "yxyx")
    result = json.loads((sub / "convention_probe.json").read_text())
    assert all(image["iou_with_gold"] == 1.0 for image in result["images"])


def test_failed_run_preserves_trace_and_can_export(tmp_path, monkeypatch):
    run = workflow.prepare_run("demo", tmp_path)
    monkeypatch.setattr(workflow, "VLMClient", lambda path, **kw: VLMClient(path, backend="mock"))

    def fail(client, sub):
        client.logger.log({"stage": "test-only", "raw_response": "preserve me"})
        raise RuntimeError("GPU test failure")

    monkeypatch.setattr(workflow, "calibrate", fail)
    with pytest.raises(RuntimeError, match="GPU test failure"):
        workflow.execute_run(run)
    manifest = json.loads((run / "run_manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["trace_count"] == 1
    assert workflow.export_run(run).exists()


def test_export_rejects_modified_trace(tmp_path):
    run = tmp_path / "run"
    path = run / "submission" / "raw_traces.jsonl"
    TraceLogger(path).log({"raw_response": "original"})
    path.write_text(path.read_text().replace("original", "tampered"))
    with pytest.raises(ValueError, match="chain"):
        workflow.export_run(run)


def test_official_mode_requires_valid_submission(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "cmd_check", lambda sub: False)
    with pytest.raises(ValueError, match="incomplete"):
        workflow.prepare_run("submission", tmp_path)
