"""Record hashes of the original experiment before follow-up training."""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from har_data import ROOT


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    directory = ROOT / "followup"
    directory.mkdir(exist_ok=True)
    destination = directory / "baseline_manifest.json"
    if destination.exists():
        raise FileExistsError("The original baseline manifest is immutable")
    paths = ["results/split_indices.csv", "results/cnn_epoch_logs.csv",
             "results/cnn_configuration_results.csv",
             "checkpoints/warmup.pt", "checkpoints/cnn_grid_2_best.pt",
             "checkpoints/final_cnn.pt", "annotation/test_manual_labels.csv",
             "HAR_CNN_and_Statistical_Model.zip"]
    frame = pd.read_csv(ROOT / "results/cnn_configuration_results.csv")
    selected = frame.loc[frame.experiment_id.eq("cnn_grid_2")].iloc[0]
    record = {
        "baseline_validation_n": 2520,
        "baseline_validation_accuracy": float(selected.best_validation_accuracy),
        "baseline_validation_macro_f1": float(selected.best_validation_macro_f1),
        "baseline_best_epoch": int(selected.best_epoch),
        "baseline_head_lr": float(selected.head_lr),
        "baseline_backbone_lr": float(selected.backbone_lr),
        "baseline_weight_decay": float(selected.weight_decay),
        "source_file_sha256": {name: sha256(ROOT / name) for name in paths},
        "test_policy": "No test images, annotations, or scores used during follow-up tuning. Hash recorded for preservation only.",
    }
    destination.write_text(json.dumps(record, indent=2))
    print(destination)


if __name__ == "__main__":
    main()
