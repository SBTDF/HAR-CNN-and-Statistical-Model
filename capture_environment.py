"""Record the package and hardware versions used by this experiment."""
from __future__ import annotations

import importlib.metadata as metadata
import json
import platform

import torch

from har_data import RESULTS


def main():
    packages = ["numpy", "pandas", "scikit-learn", "joblib", "scikit-image",
                "scipy", "torch", "torchvision", "Pillow", "pyarrow",
                "matplotlib", "requests", "nbformat", "nbclient", "notebook", "ipykernel"]
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: metadata.version(name) for name in packages},
            "torch_cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu_count": __import__("os").cpu_count()}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "experiment_environment.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
