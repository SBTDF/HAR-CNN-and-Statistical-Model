"""Independent consistency checks on saved split, scores, and CNN tensors."""
import hashlib
import json
from zipfile import ZipFile

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from har_data import ROOT


results = ROOT / "results"
split = pd.read_csv(results / "split_indices.csv")
assert split["index"].tolist() == list(range(12600))
assert split.groupby("group_id").partition.nunique().max() == 1
assert split.partition.value_counts().to_dict() == {"fit": 10080, "validation": 2520}
assert split.groupby(["class_name", "partition"]).size().unstack().eq([672, 168]).all().all()
protocol = json.loads((results / "data_protocol.json").read_text())
assert hashlib.sha256((ROOT / "annotation/test_manual_labels.csv").read_bytes()).hexdigest() == protocol[
    "established_test_labels_sha256"]
test = pd.read_csv(ROOT / "annotation/test_manual_labels.csv")
assert test.test_index.tolist() == list(range(5400))

warm = torch.load(ROOT / "checkpoints/warmup.pt", map_location="cpu", weights_only=False)["model"]
log = pd.read_csv(results / "cnn_epoch_logs.csv")
for i in range(4):
    tag = f"cnn_grid_{i}"
    epochs = log.loc[log.experiment_id.eq(tag) & log.stage.eq("layer4_finetune"),
                     "stage_epoch"]
    assert len(epochs) == 15 and set(epochs) == set(range(1, 16))
    checkpoint_path = ROOT / "checkpoints" / f"{tag}_best.pt"
    if not checkpoint_path.exists():
        continue
    fine_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    fine = fine_checkpoint["model"]
    assert not torch.equal(warm["layer4.0.conv1.weight"], fine["layer4.0.conv1.weight"])
    assert not torch.equal(warm["fc.weight"], fine["fc.weight"])
    assert torch.equal(warm["layer3.0.conv1.weight"], fine["layer3.0.conv1.weight"])
    assert torch.equal(warm["layer4.0.bn1.running_mean"], fine["layer4.0.bn1.running_mean"])
    verification = json.loads((results / f"{tag}_verification.json").read_text())
    assert all(value for key, value in verification.items() if key not in {
        "experiment_id", "trainable_parameters"})
    prediction_path = results / f"{tag}_validation_predictions.csv"
    if prediction_path.exists():
        cnn = pd.read_csv(prediction_path)
        row = log.loc[log.experiment_id.eq(tag) &
                      log.stage_epoch.eq(fine_checkpoint["epoch"])].iloc[0]
        assert abs(accuracy_score(cnn.reference_label, cnn.predicted_label) - row.validation_accuracy) < 1e-12
        assert abs(f1_score(cnn.reference_label, cnn.predicted_label, average="macro")
                   - row.validation_macro_f1) < 1e-12

svm_path = results / "svm_results.json"
if svm_path.exists():
    svm = json.loads(svm_path.read_text())
    pred = pd.read_csv(results / "hog_linear_svm_test_full_predictions.csv")
    assert pred.test_index.tolist() == list(range(5400))
    assert abs(accuracy_score(pred.reference_label, pred.predicted_label)
               - svm["test_full"]["accuracy"]) < 1e-12

cnn_result = json.loads((results / "cnn_final_results.json").read_text())
final_state = torch.load(ROOT / "checkpoints/final_cnn.pt", map_location="cpu",
                         weights_only=False)["model"]
assert not torch.equal(warm["layer4.0.conv1.weight"],
                       final_state["layer4.0.conv1.weight"])
cnn_pred = pd.read_csv(results / "cnn_test_full_predictions.csv")
assert cnn_pred.test_index.tolist() == list(range(5400))
assert abs(accuracy_score(cnn_pred.reference_label, cnn_pred.predicted_label)
           - cnn_result["test_full"]["accuracy"]) < 1e-12
screened = pd.read_csv(results / "cnn_test_overlap_excluded_predictions.csv")
assert len(screened) == 5269
assert abs(f1_score(screened.reference_label, screened.predicted_label, average="macro")
           - cnn_result["test_overlap_excluded"]["macro_f1"]) < 1e-12

archive_path = ROOT / "HAR_CNN_and_Statistical_Model.zip"
if archive_path.exists():
    with ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        assert "TRAINING_RESULTS.md" in archive.namelist()
        assert "IMPLEMENTATION_EXPLANATION.md" in archive.namelist()
        assert "checkpoints/final_cnn.pt" in archive.namelist()
        assert not any(name.endswith((".parquet", ".npy")) for name in archive.namelist())
        assert all(not name.endswith(".pt") or name == "checkpoints/final_cnn.pt"
                   for name in archive.namelist())

print("Verified split, label-file hash, CNN tensor updates, validation scores, and available test/ZIP artifacts.")
