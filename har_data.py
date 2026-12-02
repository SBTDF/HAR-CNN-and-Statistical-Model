"""Shared dataset audit and duplicate grouping for the revised HAR experiment."""
from __future__ import annotations

import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "train.parquet"
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"
LABELS = ["calling", "clapping", "cycling", "dancing", "drinking", "eating",
          "fighting", "hugging", "laughing", "listening_to_music", "running",
          "sitting", "sleeping", "texting", "using_laptop"]
SEED = 42


def perceptual_hash(image: Image.Image) -> int:
    gray = ImageOps.grayscale(image).resize((32, 32), Image.Resampling.LANCZOS)
    coeff = dctn(np.asarray(gray, dtype=np.float32), type=2, norm="ortho")[:8, :8]
    values = coeff.ravel()[1:]
    result = 0
    for bit in values > np.median(values):
        result = (result << 1) | int(bit)
    return result


def group_near_duplicates(frame: pd.DataFrame):
    """Join exact SHA matches and 63-bit pHash neighbors at Hamming <= 6."""
    n = len(frame)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    exact = {}
    exact_pairs = 0
    for i, sha in enumerate(frame.sha256):
        if sha in exact:
            union(i, exact[sha])
            exact_pairs += 1
        else:
            exact[sha] = i
    buckets = defaultdict(list)
    near_pairs = 0
    hashes = [int(h, 16) for h in frame.phash]
    for i, value in enumerate(hashes):
        checked = set()
        for band in range(7):
            key = (band, (value >> (band * 9)) & 511)
            for j in buckets[key]:
                if j in checked:
                    continue
                checked.add(j)
                if (value ^ hashes[j]).bit_count() <= 6:
                    if find(i) != find(j):
                        near_pairs += 1
                    union(i, j)
            buckets[key].append(i)
    roots = np.array([find(i) for i in range(n)], dtype=int)
    return roots, exact_pairs, near_pairs


def training_audit():
    RESULTS.mkdir(exist_ok=True)
    PLOTS.mkdir(exist_ok=True)
    meta_path = RESULTS / "image_audit.csv"
    if meta_path.exists():
        frame = pd.read_csv(meta_path)
    else:
        records = []
        data = pq.read_table(DATA, columns=["image", "labels"]).to_pylist()
        for i, record in enumerate(data):
            raw = record["image"]["bytes"]
            label = int(record["labels"])
            try:
                with Image.open(io.BytesIO(raw)) as image:
                    image.load()
                    records.append({"index": i, "label": label, "class_name": LABELS[label],
                                    "width": image.width, "height": image.height, "mode": image.mode,
                                    "sha256": hashlib.sha256(raw).hexdigest(),
                                    "phash": f"{perceptual_hash(image):016x}", "error": ""})
            except Exception as exc:
                records.append({"index": i, "label": label, "class_name": LABELS[label],
                                "width": np.nan, "height": np.nan, "mode": "",
                                "sha256": "", "phash": "",
                                "error": f"{type(exc).__name__}: {exc}"})
            if (i + 1) % 2000 == 0:
                print(f"Audited {i+1}/{len(data)} original training images", flush=True)
        frame = pd.DataFrame(records)
        frame.to_csv(meta_path, index=False)
    good = frame[frame.error.isna() | frame.error.eq("")].copy().reset_index(drop=True)
    roots, exact_pairs, near_pairs = group_near_duplicates(good)
    good["group_id"] = roots
    good.to_csv(RESULTS / "valid_image_metadata.csv", index=False)
    sizes = good.groupby(["width", "height"]).size().reset_index(name="count").sort_values("count", ascending=False)
    sizes.to_csv(RESULTS / "image_sizes.csv", index=False)
    counts = good.groupby(["label", "class_name"]).size().reset_index(name="count")
    counts.to_csv(RESULTS / "class_counts.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(counts.class_name, counts["count"], color="#315f9b")
    ax.set(xlabel="Activity", ylabel="Images", title="Original training class distribution")
    ax.tick_params(axis="x", labelrotation=50)
    fig.tight_layout()
    fig.savefig(PLOTS / "class_distribution.png", dpi=160)
    plt.close(fig)
    if not (PLOTS / "sample_gallery.png").exists():
        data = pq.read_table(DATA, columns=["image"]).to_pylist()
        fig, axes = plt.subplots(3, 5, figsize=(13, 8))
        for label, ax in enumerate(axes.flat):
            idx = int(good.loc[good.label.eq(label), "index"].iloc[0])
            with Image.open(io.BytesIO(data[idx]["image"]["bytes"])) as image:
                ax.imshow(ImageOps.exif_transpose(image).convert("RGB"))
            ax.set_title(LABELS[label], fontsize=10)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(PLOTS / "sample_gallery.png", dpi=150)
        plt.close(fig)
    summary = {"source_rows": len(frame), "valid_rows": len(good),
               "corrupt_rows": len(frame) - len(good),
               "mode_counts": good["mode"].value_counts().to_dict(),
               "width_min": int(good.width.min()), "width_max": int(good.width.max()),
               "height_min": int(good.height.min()), "height_max": int(good.height.max()),
               "distinct_image_sizes": len(sizes),
               "exact_duplicate_extra_images": int(exact_pairs),
               "near_duplicate_group_merges": int(near_pairs),
               "duplicate_groups": int(sum(v > 1 for v in Counter(roots).values())),
               "max_group_size": int(max(Counter(roots).values())),
               "mixed_label_groups": int(sum(g.label.nunique() > 1 for _, g in good.groupby("group_id")))}
    (RESULTS / "dataset_audit.json").write_text(json.dumps(summary, indent=2))
    return good
