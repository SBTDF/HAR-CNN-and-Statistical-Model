"""Refit the CNN selected from the completed 15-epoch grid, then test once."""
from __future__ import annotations

import io
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn

from cnn_model import (BATCH, CKPT, CONFIGS, DEVICE, OUT, PLOTS, ROOT, LABELS,
                       cached_metrics, layer3_cache, load_cached_data,
                       load_image_data, make_model, seed_all,
                       set_frozen_bn_eval, train_bytes, trainable_forward)

SELECTION_BUDGET = 15


def selected_setting():
    logs = pd.read_csv(OUT / "cnn_epoch_logs.csv")
    stage = logs.loc[logs.stage.eq("layer4_finetune") &
                     logs.stage_epoch.between(1, SELECTION_BUDGET)].copy()
    for config in CONFIGS:
        epochs = stage.loc[stage.experiment_id.eq(config["experiment_id"]), "stage_epoch"]
        if len(epochs) != SELECTION_BUDGET or set(epochs) != set(range(1, SELECTION_BUDGET + 1)):
            raise RuntimeError(f"Equal validation grid incomplete: {config['experiment_id']} has {len(epochs)}/{SELECTION_BUDGET} epochs")
    best = stage.sort_values(["validation_macro_f1", "validation_cross_entropy", "stage_epoch"],
                             ascending=[False, True, True]).iloc[0]
    config = next(c for c in CONFIGS if c["experiment_id"] == best.experiment_id)
    return config, int(best.stage_epoch), best.to_dict()


def report(tag, y_true, y_pred, original_indices):
    pd.DataFrame({"test_index": original_indices,
                  "reference_label": np.array(LABELS)[y_true],
                  "predicted_label": np.array(LABELS)[y_pred]}).to_csv(
                      OUT / f"cnn_{tag}_predictions.csv", index=False)
    pd.DataFrame(classification_report(y_true, y_pred, labels=list(range(15)),
                                       target_names=LABELS, output_dict=True, zero_division=0)).T.to_csv(
                                           OUT / f"cnn_{tag}_per_class.csv")
    cm = confusion_matrix(y_true, y_pred, labels=list(range(15)))
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(OUT / f"cnn_{tag}_confusion.csv")
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(15), yticks=range(15), xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted", ylabel="Reference", title=f"Fine-tuned CNN {tag}, n={len(y_true)}")
    plt.setp(ax.get_xticklabels(), rotation=55, ha="right")
    fig.tight_layout()
    fig.savefig(PLOTS / f"cnn_{tag}_confusion.png", dpi=140)
    plt.close(fig)
    return {"n": int(len(y_true)), "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0)}


def main():
    config, duration, selected_row = selected_setting()
    seed_all()
    model, transform = make_model()  # Fresh original ImageNet weights and head.
    labels = pd.read_csv(OUT / "split_indices.csv").sort_values("index").label.to_numpy(dtype=np.int64)
    assert len(labels) == 12600
    raws = train_bytes()
    features = np.load(OUT / "resnet_train_embeddings.npy")
    x = torch.from_numpy(features).to(DEVICE)
    y = torch.from_numpy(labels).to(DEVICE)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    optimizer = torch.optim.SGD(model.fc.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0001)
    final_log = []
    for epoch in range(1, 4):
        model.fc.train()
        generator = torch.Generator().manual_seed(42 + epoch)
        order = torch.randperm(12600, generator=generator).numpy()
        total = 0.0
        started = time.perf_counter()
        for start in range(0, 12600, BATCH):
            index = order[start:start+BATCH]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model.fc(x[index]), y[index])
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(index)
        final_log.append({"stage": "head_warmup", "epoch": epoch,
                          "online_train_cross_entropy": total / 12600,
                          "elapsed_seconds": time.perf_counter()-started})
    for p in model.layer4.parameters():
        p.requires_grad = True
    optimizer = torch.optim.SGD([
        {"params": model.layer4.parameters(), "lr": config["backbone_lr"]},
        {"params": model.fc.parameters(), "lr": config["head_lr"]}],
        momentum=0.9, weight_decay=config["weight_decay"])
    cache = layer3_cache(model, raws, labels, transform)
    loader = load_cached_data(cache, labels, np.arange(12600), shuffle=True)
    for epoch in range(1, duration+1):
        model.train()
        set_frozen_bn_eval(model)
        total = 0.0
        started = time.perf_counter()
        for step, (image, target, _) in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(
                trainable_forward(model, image.to(DEVICE)), target.to(DEVICE))
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(target)
            if step % 50 == 0:
                print(f"Final CNN epoch {epoch}: {step}/{len(loader)} batches", flush=True)
        final_log.append({"stage": "layer4_finetune", "epoch": epoch,
                          "online_train_cross_entropy": total / 12600,
                          "elapsed_seconds": time.perf_counter()-started})
        pd.DataFrame(final_log).to_csv(OUT / "cnn_final_fit_log.csv", index=False)
    torch.save({"model": model.state_dict(), "config": config,
                "warmup_epochs": 3, "fine_tune_epochs": duration}, CKPT / "final_cnn.pt")

    train_evaluation = cached_metrics(model, load_cached_data(
        cache, labels, np.arange(12600)))

    source = pq.read_table(ROOT / "data/test.parquet", columns=["image"]).to_pylist()
    test_raws = [row["image"]["bytes"] for row in source]
    annotation = pd.read_csv(ROOT / "annotation/test_manual_labels.csv")
    assert annotation.test_index.tolist() == list(range(5400))
    test_y = annotation.manual_label.map({name: i for i, name in enumerate(LABELS)}).to_numpy(dtype=np.int64)
    test_loader = load_image_data(test_raws, test_y, np.arange(5400), transform)
    model.eval()
    pred = np.empty(5400, dtype=int)
    with torch.inference_mode():
        for image, _, index in test_loader:
            pred[index.numpy()] = model(image.to(DEVICE)).argmax(1).cpu().numpy()
    full = report("test_full", test_y, pred, np.arange(5400))
    overlap = pd.read_csv(OUT / "test_train_overlap.csv")
    keep = ~(overlap.exact_train_matches.gt(0) | overlap.near_train_matches.gt(0)).to_numpy()
    screened = report("test_overlap_excluded", test_y[keep], pred[keep], np.arange(5400)[keep])
    outcome = {"selected_validation_row": selected_row, "config": config,
               "selection_budget_epochs_per_configuration": SELECTION_BUDGET,
               "selected_fine_tune_epochs": duration,
               "final_train": {"n": 12600, **train_evaluation},
               "test_full": full,
               "test_overlap_excluded": screened,
               "test_label_source": "established model-assisted annotations; not independent ground truth"}
    (OUT / "cnn_final_results.json").write_text(json.dumps(outcome, indent=2, default=float))
    print(json.dumps(outcome, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
