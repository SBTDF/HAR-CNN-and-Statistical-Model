"""ResNet-18 head warm-up and genuine layer4 fine-tuning on the shared split.

Run `python cnn_model.py warmup`, then `python cnn_model.py grid --config 0` etc.
The default grid budget is 15 Stage-2 epochs per configuration. `--epochs` can
record an explicitly incomplete CPU run without mislabeling it as a full grid.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import os
import platform
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18

from har_data import LABELS, ROOT

os.environ["TORCH_HOME"] = str(ROOT / "data/torch_cache")
torch.set_num_threads(min(8, os.cpu_count() or 1))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = ROOT / "results"
CKPT = ROOT / "checkpoints"
PLOTS = ROOT / "plots"
SEED = 42
BATCH = 32
CONFIGS = [
    {"experiment_id": f"cnn_grid_{i}", "head_lr": head_lr,
     "backbone_lr": head_lr / 10, "weight_decay": wd, "planned_epochs": 15}
    for i, (head_lr, wd) in enumerate([(0.001, 0), (0.001, 0.0001),
                                         (0.01, 0), (0.01, 0.0001)])
]


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Images(Dataset):
    def __init__(self, raws, labels, indices, transform):
        self.raws, self.labels, self.indices, self.transform = raws, labels, indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = int(self.indices[position])
        with Image.open(io.BytesIO(self.raws[index])) as image:
            tensor = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return tensor, int(self.labels[index]), index


class CachedLayer3(Dataset):
    """Memory-mapped deterministic outputs of the frozen ResNet stages."""
    def __init__(self, cache, labels, indices):
        self.cache, self.labels, self.indices = cache, labels, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = int(self.indices[position])
        return torch.from_numpy(self.cache[index].copy()), int(self.labels[index]), index


def make_model():
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(LABELS))
    return model.to(DEVICE), weights.transforms()


def train_bytes():
    rows = pq.read_table(ROOT / "data/train.parquet", columns=["image"]).to_pylist()
    return [row["image"]["bytes"] for row in rows]


def split_data():
    frame = pd.read_csv(OUT / "split_indices.csv").sort_values("index")
    assert frame["index"].tolist() == list(range(12600))
    labels = frame.label.to_numpy(dtype=np.int64)
    fit = frame.loc[frame.partition.eq("fit"), "index"].to_numpy(dtype=np.int64)
    val = frame.loc[frame.partition.eq("validation"), "index"].to_numpy(dtype=np.int64)
    return labels, fit, val


def load_image_data(raws, labels, indices, transform, shuffle=False):
    return DataLoader(Images(raws, labels, indices, transform), batch_size=BATCH,
                      shuffle=shuffle, num_workers=0)


def load_cached_data(cache, labels, indices, shuffle=False):
    return DataLoader(CachedLayer3(cache, labels, indices), batch_size=BATCH,
                      shuffle=shuffle, num_workers=0)


def frozen_forward(model, images):
    x = model.conv1(images)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    return model.layer3(x)


def trainable_forward(model, layer3_output):
    x = model.layer4(layer3_output)
    x = model.avgpool(x)
    return model.fc(torch.flatten(x, 1))


def layer3_cache(model, raws, labels, transform):
    """Cache outputs only because layers through layer3 are frozen and deterministic."""
    path = OUT / "resnet_layer3_train.npy"
    expected = (12600, 256, 14, 14)
    if not path.exists():
        temporary = OUT / "resnet_layer3_train.tmp.npy"
        saved = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                          shape=expected)
        loader = load_image_data(raws, labels, np.arange(12600), transform)
        model.eval()
        with torch.inference_mode():
            for step, (images, _, indices) in enumerate(loader, start=1):
                saved[indices.numpy()] = frozen_forward(model, images.to(DEVICE)).cpu().numpy()
                if step % 50 == 0:
                    print(f"Frozen layer3 cache: {step*BATCH}/12600", flush=True)
        saved.flush()
        del saved
        temporary.replace(path)
    cache = np.load(path, mmap_mode="r")
    assert cache.shape == expected and cache.dtype == np.float32
    model.eval()
    with torch.inference_mode():
        x, _, indices = next(iter(load_image_data(raws, labels,
                                                  np.arange(BATCH), transform)))
        x = x.to(DEVICE)
        direct = model(x)
        direct_features = frozen_forward(model, x)
        cached_features = torch.from_numpy(np.asarray(cache[indices.numpy()]).copy()).to(DEVICE)
        from_cache = trainable_forward(model, cached_features)
        max_absolute_error = float((direct - from_cache).abs().max().item())
        max_feature_error = float((direct_features - cached_features).abs().max().item())
    print("Layer3 cache verification errors", max_feature_error, max_absolute_error, flush=True)
    assert max_feature_error < 0.001 and max_absolute_error < 0.005
    assert torch.equal(direct.argmax(1), from_cache.argmax(1))
    (OUT / "layer3_cache_verification.json").write_text(json.dumps({
        "rows": len(cache), "shape_per_image": list(expected[1:]),
        "verification_images": BATCH,
        "max_absolute_feature_error": max_feature_error,
        "max_absolute_logit_error": max_absolute_error,
        "argmax_predictions_equal": True,
        "feature_error_limit": 0.001, "logit_error_limit": 0.005,
        "earlier_layers_frozen": True, "batchnorm_running_statistics_fixed": True}, indent=2))
    return cache


def set_frozen_bn_eval(model):
    # Running means/variances stay at ImageNet values, including in layer4.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def metrics(model, loader):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, truth, guess = 0.0, [], []
    with torch.inference_mode():
        for x, y, _ in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            scores = model(x)
            total_loss += float(loss_fn(scores, y).item())
            truth.extend(y.cpu().tolist())
            guess.extend(scores.argmax(dim=1).cpu().tolist())
    return {"cross_entropy": total_loss / len(truth),
            "accuracy": accuracy_score(truth, guess),
            "macro_f1": f1_score(truth, guess, average="macro", zero_division=0)}


def cached_metrics(model, loader):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, truth, guess = 0.0, [], []
    with torch.inference_mode():
        for x, y, _ in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            scores = trainable_forward(model, x)
            total_loss += float(loss_fn(scores, y).item())
            truth.extend(y.cpu().tolist())
            guess.extend(scores.argmax(dim=1).cpu().tolist())
    return {"cross_entropy": total_loss / len(truth),
            "accuracy": accuracy_score(truth, guess),
            "macro_f1": f1_score(truth, guess, average="macro", zero_division=0)}


def log_row(row):
    path = OUT / "cnn_epoch_logs.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    old = old.loc[~((old.experiment_id.eq(row["experiment_id"])) &
                    (old.stage.eq(row["stage"])) & (old.stage_epoch.eq(row["stage_epoch"])))].copy() if len(old) else old
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)
    print(json.dumps(row), flush=True)


def embeddings(model, loader, path):
    if path.exists():
        result = np.load(path)
        assert result.shape == (12600, 512)
        return result
    result = np.empty((12600, 512), dtype=np.float32)
    original_fc = model.fc
    model.fc = nn.Identity()
    model.eval()
    with torch.inference_mode():
        for step, (x, _, index) in enumerate(loader, start=1):
            result[index.numpy()] = model(x.to(DEVICE)).cpu().numpy()
            if step % 50 == 0:
                print(f"Warm-up embeddings: {step*BATCH}/12600", flush=True)
    model.fc = original_fc
    np.save(path, result)
    return result


def head_metrics(head, x, y, indices):
    head.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(indices), 256):
            scores.append(head(x[indices[start:start+256]]).cpu())
    scores = torch.cat(scores)
    target = y[indices].cpu()
    return {"cross_entropy": float(nn.functional.cross_entropy(scores, target).item()),
            "accuracy": accuracy_score(target.numpy(), scores.argmax(1).numpy()),
            "macro_f1": f1_score(target.numpy(), scores.argmax(1).numpy(), average="macro", zero_division=0)}


def warmup():
    seed_all()
    labels, fit, val = split_data()
    raws = train_bytes()
    model, transform = make_model()
    preprocessing = {"weights": "ResNet18_Weights.IMAGENET1K_V1",
                     "resize_shorter_side": 256, "center_crop": 224,
                     "mean": list(transform.mean), "std": list(transform.std),
                     "orientation": "EXIF corrected", "mode": "RGB", "augmentation": "none",
                     "batch_size": BATCH, "device": str(DEVICE), "torch": torch.__version__,
                     "python": platform.python_version()}
    (OUT / "cnn_preprocessing.json").write_text(json.dumps(preprocessing, indent=2))
    all_loader = load_image_data(raws, labels, np.arange(12600), transform)
    features = embeddings(model, all_loader, OUT / "resnet_train_embeddings.npy")
    x = torch.from_numpy(features).to(DEVICE)
    y = torch.from_numpy(labels).to(DEVICE)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 7695
    optimizer = torch.optim.SGD(model.fc.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0001)
    for epoch in range(1, 4):
        started = time.perf_counter()
        model.fc.train()
        generator = torch.Generator().manual_seed(SEED + epoch)
        order = torch.randperm(len(fit), generator=generator).numpy()
        total = 0.0
        for start in range(0, len(fit), BATCH):
            index = fit[order[start:start+BATCH]]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model.fc(x[index]), y[index])
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(index)
        fit_metrics = head_metrics(model.fc, x, y, fit)
        val_metrics = head_metrics(model.fc, x, y, val)
        log_row({"experiment_id": "cnn_warmup", "stage": "head_warmup", "stage_epoch": epoch,
                 "cumulative_epoch": epoch, "head_lr": 0.01, "backbone_lr": 0.0,
                 "weight_decay": 0.0001, "online_train_cross_entropy": total / len(fit),
                 "train_eval_cross_entropy": fit_metrics["cross_entropy"],
                 "train_eval_accuracy": fit_metrics["accuracy"],
                 "validation_cross_entropy": val_metrics["cross_entropy"],
                 "validation_accuracy": val_metrics["accuracy"],
                 "validation_macro_f1": val_metrics["macro_f1"],
                 "elapsed_seconds": time.perf_counter() - started})
    torch.save({"model": model.state_dict(), "stage": "head_warmup", "seed": SEED,
                "fit_indices": fit, "validation_indices": val}, CKPT / "warmup.pt")
    (OUT / "warmup_result.json").write_text(json.dumps({"validation": val_metrics,
        "trainable_parameters": 7695, "checkpoint": "checkpoints/warmup.pt"}, indent=2))
    print("Saved common warm-up checkpoint", flush=True)


def fine_tune(config_index, epochs, resume=False):
    assert 0 <= config_index < len(CONFIGS)
    assert 1 <= epochs <= 15
    config = CONFIGS[config_index]
    seed_all()
    labels, fit, val = split_data()
    raws = train_bytes()
    model, transform = make_model()
    warm = torch.load(CKPT / "warmup.pt", map_location="cpu", weights_only=False)
    assert np.array_equal(warm["fit_indices"], fit)
    model.load_state_dict(warm["model"])
    for p in model.parameters():
        p.requires_grad = False
    for p in model.layer4.parameters():
        p.requires_grad = True
    for p in model.fc.parameters():
        p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.SGD([
        {"params": model.layer4.parameters(), "lr": config["backbone_lr"]},
        {"params": model.fc.parameters(), "lr": config["head_lr"]}],
        momentum=0.9, weight_decay=config["weight_decay"])
    cache = layer3_cache(model, raws, labels, transform)
    fit_loader = load_cached_data(cache, labels, fit, shuffle=True)
    fit_eval_loader = load_cached_data(cache, labels, fit)
    val_loader = load_cached_data(cache, labels, val)
    before_conv = model.layer4[0].conv1.weight.detach().clone()
    before_head = model.fc.weight.detach().clone()
    before_frozen = model.layer3[0].conv1.weight.detach().clone()
    before_bn = model.layer4[0].bn1.running_mean.detach().clone()
    verification = {"experiment_id": config["experiment_id"], "trainable_parameters": trainable,
                    "layer4_gradient_nonzero": False, "layer4_conv_changed": False,
                    "head_changed": False, "earlier_conv_unchanged": False,
                    "batchnorm_running_mean_unchanged": False,
                    "validation_weights_unchanged": False,
                    "validation_running_statistics_unchanged": False}
    best = None
    start_epoch = 1
    if resume:
        latest = torch.load(CKPT / f"{config['experiment_id']}_latest.pt",
                            map_location="cpu", weights_only=False)
        assert latest["config"] == config
        model.load_state_dict(latest["model"])
        optimizer.load_state_dict(latest["optimizer"])
        start_epoch = int(latest["epoch"]) + 1
        saved_best = torch.load(CKPT / f"{config['experiment_id']}_best.pt",
                                map_location="cpu", weights_only=False)
        saved_validation = saved_best["validation"]
        saved_epoch = int(saved_best["epoch"])
        best = ((saved_validation["macro_f1"], -saved_validation["cross_entropy"],
                 -saved_epoch), saved_epoch)
        verification = json.loads((OUT / f"{config['experiment_id']}_verification.json").read_text())
        if "rng_state" in latest:
            torch.set_rng_state(latest["rng_state"])
        else:
            # Older checkpoint lacked RNG state; retain weights/momentum and restart shuffle deterministically.
            seed_all(SEED + start_epoch)
    for epoch in range(start_epoch, epochs + 1):
        started = time.perf_counter()
        model.train()
        set_frozen_bn_eval(model)
        total_loss = 0.0
        for step, (x, y, _) in enumerate(fit_loader):
            optimizer.zero_grad(set_to_none=True)
            scores = trainable_forward(model, x.to(DEVICE))
            loss = nn.functional.cross_entropy(scores, y.to(DEVICE))
            loss.backward()
            if epoch == 1 and step == 0:
                grad = model.layer4[0].conv1.weight.grad
                verification["layer4_gradient_nonzero"] = grad is not None and bool(grad.abs().sum().item() > 0)
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
            if (step + 1) % 50 == 0:
                print(f"{config['experiment_id']} epoch {epoch}: {step+1}/{len(fit_loader)} batches", flush=True)
        train_eval = cached_metrics(model, fit_eval_loader)
        validation_weight_before = model.layer4[0].conv1.weight.detach().clone()
        validation_bn_before = model.layer4[0].bn1.running_mean.detach().clone()
        validation = cached_metrics(model, val_loader)
        verification["validation_weights_unchanged"] = bool(torch.equal(
            validation_weight_before, model.layer4[0].conv1.weight.detach()))
        verification["validation_running_statistics_unchanged"] = bool(torch.equal(
            validation_bn_before, model.layer4[0].bn1.running_mean.detach()))
        row = {"experiment_id": config["experiment_id"], "stage": "layer4_finetune",
               "stage_epoch": epoch, "cumulative_epoch": epoch+3,
               "device": str(DEVICE), "torch": torch.__version__,
               "continued_from_checkpoint": bool(resume),
               "head_lr": config["head_lr"], "backbone_lr": config["backbone_lr"],
               "weight_decay": config["weight_decay"], "online_train_cross_entropy": total_loss / len(fit),
               "train_eval_cross_entropy": train_eval["cross_entropy"],
               "train_eval_accuracy": train_eval["accuracy"],
               "validation_cross_entropy": validation["cross_entropy"],
               "validation_accuracy": validation["accuracy"],
               "validation_macro_f1": validation["macro_f1"],
               "elapsed_seconds": time.perf_counter() - started}
        log_row(row)
        key = (validation["macro_f1"], -validation["cross_entropy"], -epoch)
        if best is None or key > best[0]:
            best = (key, epoch)
            torch.save({"model": model.state_dict(), "config": config, "epoch": epoch,
                        "validation": validation}, CKPT / f"{config['experiment_id']}_best.pt")
        torch.save({"model": model.state_dict(), "config": config, "epoch": epoch,
                    "validation": validation, "optimizer": optimizer.state_dict(),
                    "rng_state": torch.get_rng_state()},
                   CKPT / f"{config['experiment_id']}_latest.pt")
        verification["layer4_conv_changed"] = bool(not torch.equal(before_conv, model.layer4[0].conv1.weight.detach()))
        verification["head_changed"] = bool(not torch.equal(before_head, model.fc.weight.detach()))
        verification["earlier_conv_unchanged"] = bool(torch.equal(before_frozen, model.layer3[0].conv1.weight.detach()))
        verification["batchnorm_running_mean_unchanged"] = bool(torch.equal(before_bn, model.layer4[0].bn1.running_mean.detach()))
        (OUT / f"{config['experiment_id']}_verification.json").write_text(json.dumps(verification, indent=2))
        print("Epoch seconds", round(row["elapsed_seconds"], 1), "best epoch", best[1], flush=True)
    return verification


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["warmup", "grid"])
    parser.add_argument("--config", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    CKPT.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    PLOTS.mkdir(exist_ok=True)
    (OUT / "cnn_configurations.json").write_text(json.dumps(CONFIGS, indent=2))
    if args.stage == "warmup":
        warmup()
    else:
        fine_tune(args.config, args.epochs, resume=args.resume)


if __name__ == "__main__":
    main()
