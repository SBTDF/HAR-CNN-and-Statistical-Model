"""Finish every 15-epoch CNN setting, resuming saved optimizer state when present."""
from __future__ import annotations

import subprocess
import sys
import argparse

import torch

from cnn_model import CKPT, CONFIGS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true",
                        help="Restart each configuration from the common warm-up checkpoint")
    args = parser.parse_args()
    for index, config in enumerate(CONFIGS):
        latest = CKPT / f"{config['experiment_id']}_latest.pt"
        command = [sys.executable, "-u", "cnn_model.py", "grid", "--config", str(index),
                   "--epochs", "15"]
        if latest.exists() and not args.fresh:
            saved = torch.load(latest, map_location="cpu", weights_only=False)
            if saved["config"] != config:
                raise RuntimeError(f"Checkpoint settings differ for {config['experiment_id']}")
            if int(saved["epoch"]) == 15:
                print(f"Already complete: {config['experiment_id']}", flush=True)
                continue
            command.append("--resume")
        print("Running", " ".join(command), flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
