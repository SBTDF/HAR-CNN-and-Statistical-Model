# AI-generated with OpenAI Codex: augmentation transform definitions and
# the fitting-image inspection gallery in this module.
"""Training-only image augmentation and an inspection gallery from fitting images."""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

from cnn_model import LABELS, ROOT, split_data, train_bytes

FOLLOWUP = ROOT / "followup"


def mild_flip_crop_transform(mean, std, flip_probability=0.5):
    # First make a centered 256-square region, then move a 224 crop at most 16
    # pixels in either direction relative to the deterministic center crop.
    return T.Compose([
        T.Resize(256), T.CenterCrop(256), T.RandomCrop(224),
        T.RandomHorizontalFlip(p=flip_probability), T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def flip_only_transform(mean, std, flip_probability=0.5):
    return T.Compose([
        T.Resize(256), T.CenterCrop(224),
        T.RandomHorizontalFlip(p=flip_probability), T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def crop_only_transform(mean, std):
    return T.Compose([
        T.Resize(256), T.CenterCrop(256), T.RandomCrop(224),
        T.ToTensor(), T.Normalize(mean=mean, std=std),
    ])


def gallery():
    FOLLOWUP.joinpath("plots").mkdir(parents=True, exist_ok=True)
    labels, fit, _ = split_data()
    raws = train_bytes()
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    transform = mild_flip_crop_transform(mean, std)
    rng = np.random.default_rng(42)
    chosen = [int(rng.choice(fit[labels[fit] == class_id]))
              for class_id in [0, 2, 3, 5, 7, 9, 11, 13]]
    fig, axes = plt.subplots(4, 4, figsize=(13, 13))
    torch.manual_seed(42)
    for position, index in enumerate(chosen):
        with Image.open(io.BytesIO(raws[index])) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        original = T.CenterCrop(224)(T.Resize(256)(image))
        augmented_tensor = transform(image)
        augmented = augmented_tensor * torch.tensor(std)[:, None, None]
        augmented = (augmented + torch.tensor(mean)[:, None, None]).clamp(0, 1)
        row, column = divmod(position, 2)
        original_axis = axes[row, column * 2]
        augmented_axis = axes[row, column * 2 + 1]
        original_axis.imshow(original)
        augmented_axis.imshow(augmented.permute(1, 2, 0).numpy())
        original_axis.set_title(f"Original #{index}: {LABELS[labels[index]]}", fontsize=9)
        augmented_axis.set_title("Mild crop + possible flip", fontsize=9)
        original_axis.axis("off")
        augmented_axis.axis("off")
    fig.tight_layout()
    output = FOLLOWUP / "plots" / "augmentation_samples.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    gallery()
