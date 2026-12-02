"""Audit raw images, verify established labels, and save one shared group split."""
from __future__ import annotations

import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from har_data import LABELS, ROOT, group_near_duplicates, perceptual_hash, training_audit

OUT = ROOT / "results"
SEED = 42


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    train = training_audit().sort_values("index").reset_index(drop=True)
    assert len(train) == 12600 and train["index"].tolist() == list(range(12600))
    assert train.label.value_counts().sort_index().eq(840).all()
    assert train.groupby("group_id").label.nunique().max() == 1

    source = pq.read_table(ROOT / "data/test.parquet", columns=["image", "labels"]).to_pylist()
    assert len(source) == 5400
    assert all(int(row["labels"]) == 0 for row in source)
    labels = pd.read_csv(ROOT / "annotation/test_manual_labels.csv", keep_default_na=False)
    manifest = pd.read_csv(ROOT / "annotation/test_annotation_manifest.csv", keep_default_na=False)
    assert labels.test_index.tolist() == manifest.test_index.tolist() == list(range(5400))
    assert labels.manual_label.tolist() == manifest.manual_label.tolist()
    assert set(labels.manual_label) <= set(LABELS)

    test_records = []
    for i, row in enumerate(source):
        raw = row["image"]["bytes"]
        try:
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                test_records.append({"test_index": i, "annotated_label": labels.manual_label[i],
                                     "width": image.width, "height": image.height, "mode": image.mode,
                                     "sha256": hashlib.sha256(raw).hexdigest(),
                                     "phash": f"{perceptual_hash(image):016x}", "error": ""})
        except Exception as exc:
            test_records.append({"test_index": i, "annotated_label": labels.manual_label[i],
                                 "width": np.nan, "height": np.nan, "mode": "", "sha256": "",
                                 "phash": "", "error": f"{type(exc).__name__}: {exc}"})
    test = pd.DataFrame(test_records)
    test.to_csv(OUT / "test_image_audit.csv", index=False)
    test.annotated_label.value_counts().reindex(LABELS, fill_value=0).rename_axis("class_name").rename(
        "count").to_csv(OUT / "test_annotation_counts.csv")
    assert test.error.eq("").all()
    test_groups, test_exact, test_near = group_near_duplicates(test)
    test["test_group_id"] = test_groups

    # Seven 9-bit bands guarantee a candidate for a 63-bit pHash at Hamming <= 6.
    buckets = defaultdict(list)
    hashes = {}
    exact = defaultdict(list)
    for row in train.itertuples():
        index, value = int(row.index), int(row.phash, 16)
        hashes[index] = value
        exact[row.sha256].append(index)
        for band in range(7):
            buckets[(band, (value >> (band * 9)) & 511)].append(index)
    overlaps = []
    for row in test.itertuples():
        value = int(row.phash, 16)
        candidates = set()
        for band in range(7):
            candidates.update(buckets[(band, (value >> (band * 9)) & 511)])
        near = sorted(i for i in candidates if (value ^ hashes[i]).bit_count() <= 6)
        overlaps.append({"test_index": row.test_index, "exact_train_matches": len(exact[row.sha256]),
                         "near_train_matches": len(near), "nearest_train_index": near[0] if near else ""})
    overlap = pd.DataFrame(overlaps)
    overlap.to_csv(OUT / "test_train_overlap.csv", index=False)
    test.to_csv(OUT / "test_image_metadata.csv", index=False)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fit_idx, val_idx = next(cv.split(np.zeros((len(train), 1)), train.label, train.group_id))
    partition = np.full(len(train), "fit", dtype=object)
    partition[val_idx] = "validation"
    split = train[["index", "label", "class_name", "group_id"]].copy()
    split["partition"] = partition
    assert split.groupby("group_id").partition.nunique().max() == 1
    split.to_csv(OUT / "split_indices.csv", index=False)
    counts = split.groupby(["partition", "class_name"]).size().rename("count").reset_index()
    counts.to_csv(OUT / "split_class_counts.csv", index=False)
    summary = {"seed": SEED, "class_mapping": {name: i for i, name in enumerate(LABELS)},
               "train_parquet_sha256": file_sha256(ROOT / "data/train.parquet"),
               "test_parquet_sha256": file_sha256(ROOT / "data/test.parquet"),
               "established_test_labels_sha256": file_sha256(ROOT / "annotation/test_manual_labels.csv"),
               "fit_count": int(len(fit_idx)), "validation_count": int(len(val_idx)),
               "train_rows": len(train), "test_rows": len(test),
               "test_source_labels": "all placeholder zero; ignored",
               "test_label_source": "existing model-assisted visual annotation CSV",
               "test_mode_counts": test["mode"].value_counts().to_dict(),
               "test_width_range": [int(test.width.min()), int(test.width.max())],
               "test_height_range": [int(test.height.min()), int(test.height.max())],
               "test_corrupt_count": int(test.error.ne("").sum()),
               "test_exact_duplicate_extra_images": int(test_exact),
               "test_near_group_merges": int(test_near),
               "test_exact_train_overlaps": int(overlap.exact_train_matches.gt(0).sum()),
               "test_exact_or_near_train_overlaps": int((overlap.exact_train_matches.gt(0) |
                                                          overlap.near_train_matches.gt(0)).sum())}
    (OUT / "data_protocol.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
