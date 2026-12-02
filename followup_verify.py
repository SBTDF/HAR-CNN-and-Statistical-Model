"""Check follow-up results without reading source test labels or test scores."""
from __future__ import annotations

import hashlib
import json
from zipfile import ZipFile

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from har_data import ROOT

BASE = ROOT / "followup"
RESULTS = BASE / "results"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    baseline = json.loads((BASE / "baseline_manifest.json").read_text())
    # Check artifacts present in a full local run. Clean clones intentionally
    # omit data and model checkpoints, so missing local-only binaries are skipped.
    missing_original = []
    for name, expected in baseline["source_file_sha256"].items():
        source = ROOT / name
        if name == "HAR_CNN_and_Statistical_Model.zip" or not source.is_file():
            missing_original.append(name)
            continue
        assert sha256(source) == expected, name
    statistical = json.loads((BASE / "statistical_baseline_manifest.json").read_text())
    for name, expected in statistical.items():
        source = ROOT / name
        if not source.is_file():
            missing_original.append(name)
            continue
        assert sha256(source) == expected, name

    summaries = sorted(RESULTS.glob("*_summary.json"))
    assert summaries
    for path in summaries:
        item = json.loads(path.read_text())
        name = item["experiment_id"]
        assert item["test_evaluated"] is False
        log = pd.read_csv(RESULTS / f"{name}_epochs.csv")
        assert len(log) == item["completed_epochs"] <= 25
        assert log.epoch.tolist() == list(range(1, len(log) + 1))
        selected = log.sort_values(
            ["validation_macro_f1", "validation_cross_entropy", "epoch"],
            ascending=[False, True, True]).iloc[0]
        assert int(selected.epoch) == item["best_epoch"]
        assert abs(selected.validation_macro_f1 - item["best_validation_macro_f1"]) < 1e-12
        assert abs(selected.validation_accuracy - item["best_validation_accuracy"]) < 1e-12
        assert log.layer4_gradient_nonzero.all()
        saved_path = BASE / "checkpoints" / f"{name}_best.pt"
        if saved_path.is_file():
            saved = torch.load(saved_path, map_location="cpu", weights_only=False)
            assert saved["epoch"] == item["best_epoch"]
        pred = pd.read_csv(RESULTS / f"{name}_validation_predictions.csv")
        assert len(pred) == 2520
        assert abs(accuracy_score(pred.reference_label, pred.predicted_label)
                   - item["best_validation_accuracy"]) < 1e-12
        assert abs(f1_score(pred.reference_label, pred.predicted_label, average="macro")
                   - item["best_validation_macro_f1"]) < 1e-12
    interrupted = pd.read_csv(RESULTS / "interrupted_runs.csv")
    assert len(interrupted) == 1
    unfinished_id = interrupted.iloc[0].experiment_id
    assert unfinished_id == "mild_dropout05_wd0_42"
    unfinished_log = pd.read_csv(RESULTS / f"{unfinished_id}_epochs.csv")
    assert len(unfinished_log) == interrupted.iloc[0].completed_epochs == 11
    assert not (RESULTS / f"{unfinished_id}_summary.json").exists()
    resumable_path = BASE / "checkpoints" / f"{unfinished_id}_latest.pt"
    if resumable_path.is_file():
        resumable = torch.load(resumable_path, map_location="cpu", weights_only=False)
        assert resumable["epoch"] == 11
    archive = ROOT / "HAR_CNN_and_Statistical_Model.zip"
    if archive.exists():
        with ZipFile(archive) as zipped:
            assert zipped.testzip() is None
            packaged = set(zipped.namelist())
            required = {
                "README.md", "followup/RESULTS.md", "followup/EXPERIMENT_LOG.md",
                "followup/recommendation.json", "followup_experiments.py",
                "followup_augmentation.py", "followup_analysis.py",
                "followup_seed_summary.py", "followup_verify.py",
            }
            required.update(path.relative_to(ROOT).as_posix() for path in
                            RESULTS.glob("*.csv"))
            required.update(path.relative_to(ROOT).as_posix() for path in
                            RESULTS.glob("*.json"))
            required.update(path.relative_to(ROOT).as_posix() for path in
                            (BASE / "plots").glob("*.png"))
            recommendation = json.loads((BASE / "recommendation.json").read_text())
            for checkpoint in (recommendation["selected_followup_checkpoint"],
                               f"followup/checkpoints/{unfinished_id}_latest.pt"):
                if (ROOT / checkpoint).is_file():
                    required.add(checkpoint)
            missing = required - packaged
            assert not missing, f"ZIP lacks follow-up artifacts: {sorted(missing)}"
    print(f"Verified {len(summaries)} validation-only follow-up runs.")
    if missing_original:
        print(f"Skipped {len(missing_original)} absent local-only original binary artifacts.")


if __name__ == "__main__":
    main()
