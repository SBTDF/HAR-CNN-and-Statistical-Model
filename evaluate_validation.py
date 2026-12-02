"""Evaluate saved warm-up and fine-tuned checkpoints on the shared validation set."""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from cnn_model import (CKPT, CONFIGS, DEVICE, LABELS, OUT, PLOTS, ROOT,
                       load_image_data, make_model, split_data, train_bytes)


def evaluate(tag, checkpoint, raws, labels, indices, transform):
    model, _ = make_model()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"])
    model.eval()
    loader = load_image_data(raws, labels, indices, transform)
    prediction = np.empty(len(indices), dtype=int)
    with torch.inference_mode():
        for step, (image, _, _) in enumerate(loader):
            start = step * loader.batch_size
            prediction[start:start+len(image)] = model(image.to(DEVICE)).argmax(1).cpu().numpy()
    truth = labels[indices]
    metrics = {"experiment_id": tag, "validation_n": len(indices),
               "validation_accuracy": accuracy_score(truth, prediction),
               "validation_macro_f1": f1_score(truth, prediction, average="macro", zero_division=0),
               "checkpoint": str(checkpoint.relative_to(ROOT))}
    pd.DataFrame({"train_index": indices, "reference_label": np.array(LABELS)[truth],
                  "predicted_label": np.array(LABELS)[prediction]}).to_csv(
                      OUT / f"{tag}_validation_predictions.csv", index=False)
    pd.DataFrame(classification_report(truth, prediction, labels=list(range(15)),
                                       target_names=LABELS, output_dict=True, zero_division=0)).T.to_csv(
                                           OUT / f"{tag}_validation_per_class.csv")
    cm = confusion_matrix(truth, prediction, labels=list(range(15)))
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(OUT / f"{tag}_validation_confusion.csv")
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(15), yticks=range(15), xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted", ylabel="Original training label", title=f"{tag}: validation (n={len(indices)})")
    plt.setp(ax.get_xticklabels(), rotation=55, ha="right")
    fig.tight_layout()
    fig.savefig(PLOTS / f"{tag}_validation_confusion.png", dpi=140)
    plt.close(fig)
    return metrics


def main():
    labels, _, val = split_data()
    raws = train_bytes()
    _, transform = make_model()
    rows = [evaluate("cnn_warmup", CKPT / "warmup.pt", raws, labels, val, transform)]
    for config in CONFIGS:
        path = CKPT / f"{config['experiment_id']}_best.pt"
        if path.exists():
            rows.append(evaluate(config["experiment_id"], path, raws, labels, val, transform))
    pd.DataFrame(rows).to_csv(OUT / "cnn_validation_checkpoint_results.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
