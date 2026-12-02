"""Save actual correct and incorrect prediction galleries, when available."""
from __future__ import annotations

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from har_data import ROOT


def gallery(prediction_file, parquet_file, index_column, output_file, title):
    frame = pd.read_csv(prediction_file)
    correct = frame.loc[frame.reference_label.eq(frame.predicted_label)]
    wrong = frame.loc[frame.reference_label.ne(frame.predicted_label)]
    chosen = pd.concat([correct.sample(n=min(6, len(correct)), random_state=42),
                        wrong.sample(n=min(6, len(wrong)), random_state=42)])
    raws = [row["image"]["bytes"] for row in pq.read_table(parquet_file, columns=["image"]).to_pylist()]
    fig, axes = plt.subplots(3, 4, figsize=(13, 9))
    for ax, row in zip(axes.flat, chosen.itertuples()):
        index = int(getattr(row, index_column))
        with Image.open(io.BytesIO(raws[index])) as image:
            ax.imshow(ImageOps.exif_transpose(image).convert("RGB"))
        ax.set_title(f"#{index}  Ref: {row.reference_label}\nPred: {row.predicted_label}", fontsize=8)
        ax.axis("off")
    for ax in list(axes.flat)[len(chosen):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_file, dpi=150)
    plt.close(fig)


def main():
    candidates = [
        ("hog_linear_svm_test_full_predictions.csv", "test", "test_index",
         "hog_linear_svm_test_examples.png", "SVM test examples; reference labels are model-assisted"),
        ("cnn_test_full_predictions.csv", "test", "test_index",
         "cnn_test_examples.png", "Final CNN test examples; reference labels are model-assisted"),
    ]
    candidates += [(f"cnn_grid_{i}_validation_predictions.csv", "train", "train_index",
                    f"cnn_grid_{i}_validation_examples.png",
                    f"CNN configuration {i}: validation examples") for i in range(4)]
    for name, split, index_column, output, title in candidates:
        path = ROOT / "results" / name
        if path.exists():
            gallery(path, ROOT / "data" / f"{split}.parquet", index_column,
                    ROOT / "plots" / output, title)
            print("Saved", output)


if __name__ == "__main__":
    main()
