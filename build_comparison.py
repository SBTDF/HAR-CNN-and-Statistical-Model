"""Make one comparison CSV from saved predictions and measured final fits."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from har_data import ROOT


def main():
    results = ROOT / "results"
    svm = json.loads((results / "svm_results.json").read_text())
    cnn = json.loads((results / "cnn_final_results.json").read_text())
    split = pd.read_csv(results / "split_indices.csv").sort_values("index")
    y = split.label.to_numpy(dtype=int)
    pipeline = joblib.load(ROOT / "checkpoints/final_svm.joblib")
    x = np.load(results / "train_hog_features.npy", mmap_mode="r")
    train_prediction = pipeline.predict(x)
    svm_train = {"n": len(y), "accuracy": accuracy_score(y, train_prediction),
                 "macro_f1": f1_score(y, train_prediction, average="macro", zero_division=0)}
    (results / "svm_final_train_results.json").write_text(json.dumps(svm_train, indent=2))

    selected_id = cnn["config"]["experiment_id"]
    validation = pd.read_csv(results / "cnn_validation_checkpoint_results.csv")
    selected_val = validation.loc[validation.experiment_id.eq(selected_id)].iloc[0]
    warm_val = validation.loc[validation.experiment_id.eq("cnn_warmup")].iloc[0]
    reference = "original labeled training images"
    annotated = "established model-assisted test annotation"
    rows = []

    def add(model, stage, score, source, artifact):
        rows.append({"model": model, "stage": stage, "n": int(score["n"]),
                     "accuracy": float(score["accuracy"]),
                     "macro_f1": float(score["macro_f1"]),
                     "reference_source": source, "model_artifact": artifact})

    dummy_train_prediction = np.full(len(y), int(np.bincount(y).argmax()))
    add("Most-frequent dummy", "final_train",
        {"n": len(y), "accuracy": accuracy_score(y, dummy_train_prediction),
         "macro_f1": f1_score(y, dummy_train_prediction, average="macro", zero_division=0)},
        reference, "dummy fitted on all 12600 training images")
    add("Most-frequent dummy", "validation", svm["dummy_validation"], reference,
        "dummy fitted on fitting partition")
    add("Most-frequent dummy", "test_full", svm["dummy_test_full"], annotated,
        "dummy fitted on all 12600 training images")
    add("HOG + linear SVM", "final_train", svm_train, reference,
        "checkpoints/final_svm.joblib")
    add("HOG + linear SVM", "validation", svm["validation"], reference,
        "selected fitting-partition model")
    add("HOG + linear SVM", "test_full", svm["test_full"], annotated,
        "checkpoints/final_svm.joblib")
    add("HOG + linear SVM", "test_overlap_excluded", svm["test_overlap_excluded"],
        annotated, "checkpoints/final_svm.joblib")
    add("ResNet-18 head warm-up", "validation",
        {"n": warm_val.validation_n, "accuracy": warm_val.validation_accuracy,
         "macro_f1": warm_val.validation_macro_f1}, reference,
        "checkpoints/warmup.pt")
    add("ResNet-18 layer4 fine-tuned", "validation",
        {"n": selected_val.validation_n, "accuracy": selected_val.validation_accuracy,
         "macro_f1": selected_val.validation_macro_f1}, reference,
        f"checkpoints/{selected_id}_best.pt")
    add("ResNet-18 layer4 fine-tuned", "final_train", cnn["final_train"], reference,
        "checkpoints/final_cnn.pt")
    add("ResNet-18 layer4 fine-tuned", "test_full", cnn["test_full"], annotated,
        "checkpoints/final_cnn.pt")
    add("ResNet-18 layer4 fine-tuned", "test_overlap_excluded",
        cnn["test_overlap_excluded"], annotated, "checkpoints/final_cnn.pt")
    table = pd.DataFrame(rows)
    table.to_csv(results / "model_comparison.csv", index=False)
    selected = pd.DataFrame([
        {"model": "HOG + linear SVM", "selected_C": svm["selected_C"],
         "head_lr": np.nan, "backbone_lr": np.nan, "weight_decay": np.nan,
         "selected_fine_tune_epochs": np.nan, "validation_macro_f1": svm["validation"]["macro_f1"]},
        {"model": "ResNet-18 layer4 fine-tuned", "selected_C": np.nan,
         "head_lr": cnn["config"]["head_lr"],
         "backbone_lr": cnn["config"]["backbone_lr"],
         "weight_decay": cnn["config"]["weight_decay"],
         "selected_fine_tune_epochs": cnn["selected_fine_tune_epochs"],
         "validation_macro_f1": float(selected_val.validation_macro_f1)}])
    selected.to_csv(results / "selected_hyperparameters.csv", index=False)
    logs = pd.read_csv(results / "cnn_epoch_logs.csv")
    logs.groupby(["experiment_id", "stage"], as_index=False).agg(
        completed_epochs=("stage_epoch", "nunique"),
        total_elapsed_seconds=("elapsed_seconds", "sum")).to_csv(
            results / "cnn_training_time_summary.csv", index=False)
    for stage, filename, title in [
        ("validation", "model_validation_comparison.png",
         "Common validation set: original training labels"),
        ("test_full", "model_test_comparison.png",
         "Full test set: agreement with model-assisted annotations")]:
        view = table.loc[table.stage.eq(stage)].copy()
        names = view.model.str.replace("ResNet-18 layer4 fine-tuned", "Fine-tuned CNN",
                                       regex=False).str.replace(
                                           "ResNet-18 head warm-up", "Head warm-up", regex=False)
        positions = np.arange(len(view))
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.bar(positions - 0.18, view.accuracy, width=0.36, label="Accuracy")
        ax.bar(positions + 0.18, view.macro_f1, width=0.36, label="Macro-F1")
        ax.set_xticks(positions, names, rotation=20, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(ROOT / "plots" / filename, dpi=160)
        plt.close(fig)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
