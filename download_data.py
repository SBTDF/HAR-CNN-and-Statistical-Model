"""Download the labeled training shard and ImageNet ResNet-18 weights."""
from pathlib import Path
import hashlib
import requests

URL = "https://huggingface.co/datasets/Bingsu/Human_Action_Recognition/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
OUT = Path(__file__).resolve().parent / "data" / "train.parquet"
WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
WEIGHTS = OUT.parent / "torch_cache" / "hub" / "checkpoints" / "resnet18-f37072fd.pth"

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for url, out, expected in [(URL, OUT, 229053743), (WEIGHTS_URL, WEIGHTS, 46830571)]:
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and out.stat().st_size == expected:
            print(f"Already downloaded: {out} ({out.stat().st_size} bytes)")
            continue
        tmp = out.with_suffix(".part")
        with requests.get(url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            with tmp.open("wb") as file:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        file.write(chunk)
                        if file.tell() % (25 * 1024 * 1024) < 1024 * 1024:
                            print(f"{out.name}: {file.tell()/1024**2:.0f} MiB", flush=True)
        tmp.replace(out)
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
        print(f"Saved {out} ({out.stat().st_size} bytes), SHA256 {digest}")

if __name__ == "__main__":
    main()
