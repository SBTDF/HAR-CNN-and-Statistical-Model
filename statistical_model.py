"""Fresh HOG + stochastic-gradient linear SVM grid and fixed-test report."""
from __future__ import annotations

import io
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from har_data import LABELS, ROOT

OUT = ROOT / "results"
PLOTS = ROOT / "plots"
GRID = [0.01, 0.1, 1, 10]


def raw_images(name):
    return [row["image"]["bytes"] for row in pq.read_table(ROOT / f"data/{name}.parquet", columns=["image"]).to_pylist()]


def hog_features(name):
    path = OUT / f"{name}_hog_features.npy"
    expected = 12600 if name == "train" else 5400
    if path.exists():
        data = np.load(path, mmap_mode="r")
        assert data.shape == (expected, 1764)
        return data
    raws = raw_images(name)
    assert len(raws) == expected
    data = np.empty((len(raws), 1764), dtype=np.float32)
    for index, raw in enumerate(raws):
        with Image.open(io.BytesIO(raw)) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB").resize((64, 64)), dtype=np.uint8)
        data[index] = hog(rgb2gray(rgb), orientations=9, pixels_per_cell=(8, 8),
                          cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
        if (index + 1) % 1000 == 0:
            print(f"{name} HOG {index+1}/{len(raws)}", flush=True)
    np.save(path, data)
    assert data.shape[1] == 1764
    return data


def model(c, n_samples):
    # Mean hinge loss + alpha/2 * ||w||^2 corresponds to linear-SVM C = 1/(alpha*n).
    alpha = 1.0 / (c * n_samples)
    return make_pipeline(StandardScaler(), SGDClassifier(
        loss="hinge", penalty="l2", alpha=alpha, max_iter=1000, tol=1e-3,
        learning_rate="adaptive", eta0=0.01, n_iter_no_change=5,
        average=True, random_state=42))


def save_report(tag, subset, actual, predicted, index):
    actual_names = np.array(LABELS)[actual]
    predicted_names = np.array(LABELS)[predicted]
    pd.DataFrame({"test_index" if subset.startswith("test") else "train_index": index,
                  "reference_label": actual_names, "predicted_label": predicted_names}).to_csv(
                      OUT / f"{tag}_{subset}_predictions.csv", index=False)
    pd.DataFrame(classification_report(actual, predicted, labels=list(range(15)),
                                       target_names=LABELS, output_dict=True, zero_division=0)).T.to_csv(
                                           OUT / f"{tag}_{subset}_per_class.csv")
    matrix = confusion_matrix(actual, predicted, labels=list(range(15)))
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(OUT / f"{tag}_{subset}_confusion.csv")
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(15), yticks=range(15), xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted", ylabel="Reference", title=f"{tag}: {subset} (n={len(actual)})")
    plt.setp(ax.get_xticklabels(), rotation=55, ha="right")
    fig.tight_layout()
    fig.savefig(PLOTS / f"{tag}_{subset}_confusion.png", dpi=140)
    plt.close(fig)
    return {"n": len(actual), "accuracy": accuracy_score(actual, predicted),
            "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0)}


def main():
    split = pd.read_csv(OUT / "split_indices.csv").sort_values("index")
    assert split["index"].tolist() == list(range(12600))
    fit = split.partition.eq("fit").to_numpy()
    val = ~fit
    y = split.label.to_numpy(dtype=int)
    train_x = hog_features("train")
    rows = []
    for c in GRID:
        classifier = model(c, int(fit.sum()))
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", ConvergenceWarning)
            classifier.fit(train_x[fit], y[fit])
        nonconverged = any(issubclass(w.category, ConvergenceWarning) for w in seen)
        pred = classifier.predict(train_x[val])
        rows.append({"C": c, "validation_n": int(val.sum()),
                     "validation_accuracy": accuracy_score(y[val], pred),
                     "validation_macro_f1": f1_score(y[val], pred, average="macro"),
                     "fitting_seconds": time.perf_counter() - started,
                     "converged": not nonconverged, "max_iter": 1000, "tol": 1e-3,
                     "alpha": 1.0 / (c * int(fit.sum())), "solver": "SGDClassifier_hinge_ovr"})
        pd.DataFrame(rows).to_csv(OUT / "svm_grid_progress.csv", index=False)
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "svm_grid.csv", index=False)
    eligible = table.loc[table.converged]
    if eligible.empty:
        raise RuntimeError("No SVM candidate converged")
    best = eligible.sort_values(["validation_macro_f1", "validation_accuracy", "C"],
                                ascending=[False, False, True]).iloc[0]
    selected_c = float(best.C)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(table.C, table.validation_macro_f1, marker="o", label="Macro-F1")
    ax.plot(table.C, table.validation_accuracy, marker="s", label="Accuracy")
    ax.set_xscale("log")
    ax.set(xlabel="SVM C", ylabel="Validation score", title="HOG + linear SVM validation search")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "svm_validation_grid.png", dpi=150)
    plt.close(fig)

    selected = model(selected_c, int(fit.sum())).fit(train_x[fit], y[fit])
    val_pred = selected.predict(train_x[val])
    validation = save_report("hog_linear_svm", "validation", y[val], val_pred,
                             split.loc[val, "index"].to_numpy())
    final = model(selected_c, len(y)).fit(train_x, y)
    joblib.dump(final, ROOT / "checkpoints/final_svm.joblib", compress=3)
    test_x = hog_features("test")
    test_labels = pd.read_csv(ROOT / "annotation/test_manual_labels.csv")
    assert test_labels.test_index.tolist() == list(range(5400))
    test_y = test_labels.manual_label.map({name: i for i, name in enumerate(LABELS)}).to_numpy(dtype=int)
    test_pred = final.predict(test_x)
    full = save_report("hog_linear_svm", "test_full", test_y, test_pred, np.arange(5400))
    overlap = pd.read_csv(OUT / "test_train_overlap.csv")
    clear = ~(overlap.exact_train_matches.gt(0) | overlap.near_train_matches.gt(0)).to_numpy()
    screened = save_report("hog_linear_svm", "test_overlap_excluded", test_y[clear],
                           test_pred[clear], np.arange(5400)[clear])
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((fit.sum(), 1)), y[fit])
    dummy_val = dummy.predict(np.zeros((val.sum(), 1)))
    dummy_validation = save_report("dummy", "validation", y[val], dummy_val,
                                   split.loc[val, "index"].to_numpy())
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y), 1)), y)
    dummy_pred = dummy.predict(np.zeros((5400, 1)))
    dummy_test = save_report("dummy", "test_full", test_y, dummy_pred, np.arange(5400))
    outcome = {"selected_C": selected_c, "validation": validation,
               "test_full": full, "test_overlap_excluded": screened,
               "dummy_validation": dummy_validation, "dummy_test_full": dummy_test,
               "test_label_source": "established model-assisted annotations; not independent ground truth"}
    (OUT / "svm_results.json").write_text(json.dumps(outcome, indent=2))
    print(json.dumps(outcome, indent=2), flush=True)


if __name__ == "__main__":
    main()
