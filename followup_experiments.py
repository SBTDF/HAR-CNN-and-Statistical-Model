# AI-generated with OpenAI Codex: the experiment orchestration and
# validation-only checkpoint-selection implementation in this module.
"""Controlled validation-only ResNet-18 generalization experiments.

Run `python followup_experiments.py --id mild_aug_42 --augmentation mild`.
Original results, checkpoints, and test data are only read, never rewritten.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

from cnn_model import (BATCH, CKPT, DEVICE, LABELS, OUT, ROOT, cached_metrics,
                       frozen_forward, load_cached_data, load_image_data,
                       make_model, seed_all, set_frozen_bn_eval, split_data,
                       train_bytes, trainable_forward)
from followup_augmentation import (crop_only_transform, flip_only_transform,
                                    mild_flip_crop_transform)

BASE = ROOT / "followup"
RESULTS = BASE / "results"
CHECKPOINTS = BASE / "checkpoints"
PLOTS = BASE / "plots"


def prepare_dirs():
    for directory in (RESULTS, CHECKPOINTS, PLOTS):
        directory.mkdir(parents=True, exist_ok=True)


def warmup_for_seed(seed: int, fit: np.ndarray, labels: np.ndarray) -> Path:
    if seed == 42:
        return CKPT / "warmup.pt"
    destination = CHECKPOINTS / f"warmup_seed_{seed}.pt"
    if destination.exists():
        saved = torch.load(destination, map_location="cpu", weights_only=False)
        assert saved["seed"] == seed and np.array_equal(saved["fit_indices"], fit)
        return destination
    seed_all(seed)
    model, _ = make_model()
    features = np.load(OUT / "resnet_train_embeddings.npy", mmap_mode="r")
    x = torch.from_numpy(np.asarray(features).copy()).to(DEVICE)
    y = torch.from_numpy(labels).to(DEVICE)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    optimizer = torch.optim.SGD(model.fc.parameters(), lr=0.01,
                                momentum=0.9, weight_decay=0.0001)
    for epoch in range(1, 4):
        model.fc.train()
        order = torch.randperm(len(fit), generator=torch.Generator().manual_seed(
            seed + epoch)).numpy()
        for start in range(0, len(fit), BATCH):
            index = fit[order[start:start + BATCH]]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model.fc(x[index]), y[index])
            loss.backward()
            optimizer.step()
    torch.save({"model": model.state_dict(), "seed": seed,
                "fit_indices": fit}, destination)
    return destination


def configuration(args):
    return {"experiment_id": args.id, "seed": args.seed,
            "augmentation": args.augmentation, "head_lr": args.head_lr,
            "backbone_lr": args.backbone_lr, "weight_decay": args.weight_decay,
            "dropout": args.dropout, "schedule": args.schedule,
            "max_epochs": args.max_epochs, "patience": args.patience,
            "batch_size": BATCH,
            "validation_preprocessing": "ResNet18_Weights.IMAGENET1K_V1.transforms()",
            "fit_evaluation_preprocessing": "same deterministic transform as validation"}


def save_validation_report(experiment_id, model, cache, labels, val):
    model.eval()
    loader = load_cached_data(cache, labels, val)
    predictions = []
    with torch.inference_mode():
        for x, _, _ in loader:
            predictions.extend(trainable_forward(model, x.to(DEVICE)).argmax(1).cpu().tolist())
    truth = labels[val]
    predicted = np.asarray(predictions, dtype=int)
    pd.DataFrame({"train_index": val,
                  "reference_label": np.asarray(LABELS)[truth],
                  "predicted_label": np.asarray(LABELS)[predicted]}).to_csv(
                      RESULTS / f"{experiment_id}_validation_predictions.csv", index=False)
    pd.DataFrame(classification_report(truth, predicted, labels=list(range(15)),
                                       target_names=LABELS, output_dict=True,
                                       zero_division=0)).T.to_csv(
                                           RESULTS / f"{experiment_id}_validation_per_class.csv")
    matrix = confusion_matrix(truth, predicted, labels=list(range(15)))
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
        RESULTS / f"{experiment_id}_validation_confusion.csv")
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(15), yticks=range(15), xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted", ylabel="Original training label",
           title=f"{experiment_id}: validation (n={len(val)})")
    plt.setp(ax.get_xticklabels(), rotation=55, ha="right")
    fig.tight_layout()
    fig.savefig(PLOTS / f"{experiment_id}_validation_confusion.png", dpi=140)
    plt.close(fig)


def save_curves(experiment_id, frame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    axes[0].plot(frame.epoch, frame.fit_eval_accuracy, marker="o", label="Fitting")
    axes[0].plot(frame.epoch, frame.validation_accuracy, marker="s", label="Validation")
    axes[0].set(xlabel="Fine-tuning epoch", ylabel="Accuracy", title="Deterministic evaluation")
    axes[0].legend()
    axes[1].plot(frame.epoch, frame.fit_eval_cross_entropy, marker="o", label="Fitting")
    axes[1].plot(frame.epoch, frame.validation_cross_entropy, marker="s", label="Validation")
    axes[1].set(xlabel="Fine-tuning epoch", ylabel="Cross-entropy", title="Ordinary evaluation loss")
    axes[1].legend()
    axes[2].plot(frame.epoch, frame.fit_eval_macro_f1, marker="o", label="Fitting")
    axes[2].plot(frame.epoch, frame.validation_macro_f1, marker="s", label="Validation")
    axes[2].set(xlabel="Fine-tuning epoch", ylabel="Macro-F1", title="Class-balanced score")
    axes[2].legend()
    fig.suptitle(experiment_id)
    fig.tight_layout()
    fig.savefig(PLOTS / f"{experiment_id}_learning_curves.png", dpi=150)
    plt.close(fig)


def update_table():
    records = [json.loads(path.read_text()) for path in sorted(
        RESULTS.glob("*_summary.json"))]
    if records:
        pd.DataFrame(records).to_csv(RESULTS / "experiment_table.csv", index=False)


def run(args):
    prepare_dirs()
    config = configuration(args)
    if (RESULTS / f"{args.id}_summary.json").exists() and not args.resume:
        raise FileExistsError(f"Completed experiment {args.id} is preserved; choose a new ID")
    config_path = RESULTS / f"{args.id}_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise RuntimeError(f"Experiment ID {args.id} already has different settings")
    else:
        config_path.write_text(json.dumps(config, indent=2))
    seed_all(args.seed)
    labels, fit, val = split_data()
    warmup_path = warmup_for_seed(args.seed, fit, labels)
    seed_all(args.seed)
    model, prescribed = make_model()
    warm = torch.load(warmup_path, map_location="cpu", weights_only=False)
    assert np.array_equal(warm["fit_indices"], fit)
    model.load_state_dict(warm["model"])
    if args.dropout > 0:
        model.fc = nn.Sequential(nn.Dropout(args.dropout), model.fc).to(DEVICE)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    initial_conv = model.layer4[0].conv1.weight.detach().clone()
    initial_frozen = model.layer3[0].conv1.weight.detach().clone()
    initial_bn = model.layer4[0].bn1.running_mean.detach().clone()

    cache = np.load(OUT / "resnet_layer3_train.npy", mmap_mode="r")
    assert cache.shape == (12600, 256, 14, 14)
    fit_eval_loader = load_cached_data(cache, labels, fit)
    val_loader = load_cached_data(cache, labels, val)
    if args.augmentation != "none":
        raw = train_bytes()
        factory = {"mild": mild_flip_crop_transform,
                   "flip_only": flip_only_transform,
                   "crop_only": crop_only_transform}[args.augmentation]
        transform = factory(prescribed.mean, prescribed.std)
        train_loader = load_image_data(raw, labels, fit, transform, shuffle=True)
    else:
        train_loader = load_cached_data(cache, labels, fit, shuffle=True)

    optimizer = torch.optim.SGD([
        {"params": model.layer4.parameters(), "lr": args.backbone_lr},
        {"params": model.fc.parameters(), "lr": args.head_lr}],
        momentum=0.9, weight_decay=args.weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2,
        threshold=0.0, threshold_mode="abs")
        if args.schedule == "plateau" else None)
    best_key, best_macro, best_epoch, stale = None, -1.0, 0, 0
    log_path = RESULTS / f"{args.id}_epochs.csv"
    rows = []
    latest_path = CHECKPOINTS / f"{args.id}_latest.pt"
    start_epoch = 1
    if args.resume:
        saved = torch.load(latest_path, map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise RuntimeError("Resume settings differ from saved settings")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["torch_rng"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        best_key, best_macro = saved["best_key"], saved["best_macro"]
        best_epoch, stale = saved["best_epoch"], saved["stale"]
        rows = pd.read_csv(log_path).to_dict("records")
        start_epoch = int(saved["epoch"]) + 1

    for epoch in range(start_epoch, args.max_epochs + 1):
        started = time.perf_counter()
        model.train()
        set_frozen_bn_eval(model)
        online_loss = 0.0
        first_gradient_nonzero = False
        head_lr_now = optimizer.param_groups[1]["lr"]
        backbone_lr_now = optimizer.param_groups[0]["lr"]
        for batch_number, (images, targets, _) in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            if args.augmentation != "none":
                with torch.no_grad():
                    features = frozen_forward(model, images.to(DEVICE))
            else:
                features = images.to(DEVICE)
            scores = trainable_forward(model, features)
            loss = nn.functional.cross_entropy(scores, targets.to(DEVICE))
            loss.backward()
            if batch_number == 1:
                gradient = model.layer4[0].conv1.weight.grad
                first_gradient_nonzero = gradient is not None and bool(
                    gradient.abs().sum().item() > 0)
            optimizer.step()
            online_loss += float(loss.item()) * len(targets)
            if batch_number % 100 == 0:
                print(f"{args.id} epoch {epoch}: {batch_number}/{len(train_loader)} batches",
                      flush=True)
        fit_metrics = cached_metrics(model, fit_eval_loader)
        validation_weight_before = model.layer4[0].conv1.weight.detach().clone()
        validation_bn_before = model.layer4[0].bn1.running_mean.detach().clone()
        validation = cached_metrics(model, val_loader)
        assert torch.equal(validation_weight_before, model.layer4[0].conv1.weight.detach())
        assert torch.equal(validation_bn_before, model.layer4[0].bn1.running_mean.detach())
        score = float(validation["macro_f1"])
        key = (score, -float(validation["cross_entropy"]), -epoch)
        if score > best_macro + 1e-12:
            best_macro, stale = score, 0
        else:
            stale += 1
        if best_key is None or key > best_key:
            best_key, best_epoch = key, epoch
            torch.save({"model": model.state_dict(), "config": config,
                        "epoch": epoch, "fit": fit_metrics,
                        "validation": validation},
                       CHECKPOINTS / f"{args.id}_best.pt")
        if scheduler is not None:
            scheduler.step(score)
        row = {"experiment_id": args.id, "seed": args.seed, "epoch": epoch,
               "augmentation": args.augmentation, "dropout": args.dropout,
               "weight_decay": args.weight_decay, "head_lr": head_lr_now,
               "backbone_lr": backbone_lr_now,
               "online_train_cross_entropy": online_loss / len(fit),
               "fit_eval_cross_entropy": fit_metrics["cross_entropy"],
               "fit_eval_accuracy": fit_metrics["accuracy"],
               "fit_eval_macro_f1": fit_metrics["macro_f1"],
               "validation_cross_entropy": validation["cross_entropy"],
               "validation_accuracy": validation["accuracy"],
               "validation_macro_f1": validation["macro_f1"],
               "elapsed_seconds": time.perf_counter() - started,
               "best_epoch_so_far": best_epoch, "epochs_without_macro_f1_gain": stale,
               "layer4_gradient_nonzero": first_gradient_nonzero}
        rows.append(row)
        pd.DataFrame(rows).to_csv(log_path, index=False)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler else None,
                    "config": config, "epoch": epoch, "best_key": best_key,
                    "best_macro": best_macro, "best_epoch": best_epoch, "stale": stale,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "python_rng": random.getstate(), "numpy_rng": np.random.get_state()},
                   latest_path)
        print(json.dumps(row), flush=True)
        if stale >= args.patience:
            print(f"Early stop after {stale} epochs without macro-F1 gain", flush=True)
            break

    best_saved = torch.load(CHECKPOINTS / f"{args.id}_best.pt",
                            map_location="cpu", weights_only=False)
    model.load_state_dict(best_saved["model"])
    assert not torch.equal(initial_conv, model.layer4[0].conv1.weight.detach())
    assert torch.equal(initial_frozen, model.layer3[0].conv1.weight.detach())
    assert torch.equal(initial_bn, model.layer4[0].bn1.running_mean.detach())
    assert all(row["layer4_gradient_nonzero"] for row in rows)
    save_validation_report(args.id, model, cache, labels, val)
    frame = pd.DataFrame(rows)
    save_curves(args.id, frame)
    final = rows[-1]
    summary = {**config, "completed_epochs": len(rows), "best_epoch": best_epoch,
               "best_fit_eval_accuracy": best_saved["fit"]["accuracy"],
               "best_fit_eval_macro_f1": best_saved["fit"]["macro_f1"],
               "best_fit_eval_cross_entropy": best_saved["fit"]["cross_entropy"],
               "best_validation_accuracy": best_saved["validation"]["accuracy"],
               "best_validation_macro_f1": best_saved["validation"]["macro_f1"],
               "best_validation_cross_entropy": best_saved["validation"]["cross_entropy"],
               "last_validation_accuracy": final["validation_accuracy"],
               "last_validation_macro_f1": final["validation_macro_f1"],
               "last_validation_cross_entropy": final["validation_cross_entropy"],
               "total_epoch_seconds": float(frame.elapsed_seconds.sum()),
               "early_stopped": len(rows) < args.max_epochs,
               "layer4_changed": True, "frozen_layer3_unchanged": True,
               "batchnorm_running_mean_unchanged": True,
               "test_evaluated": False}
    (RESULTS / f"{args.id}_summary.json").write_text(json.dumps(summary, indent=2))
    update_table()
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True)
    parser.add_argument("--augmentation", choices=["none", "mild", "flip_only", "crop_only"],
                        default="none")
    parser.add_argument("--head-lr", type=float, default=0.01)
    parser.add_argument("--backbone-lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--schedule", choices=["none", "plateau"], default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.id.replace("_", "").isalnum():
        parser.error("--id must use letters, numbers, and underscores only")
    if not 1 <= args.max_epochs <= 25 or args.patience != 5:
        parser.error("max epochs must be 1..25 and patience must be 5")
    if not 0 <= args.dropout < 1 or args.weight_decay < 0:
        parser.error("dropout must be in [0,1) and weight decay nonnegative")
    run(args)


if __name__ == "__main__":
    main()
