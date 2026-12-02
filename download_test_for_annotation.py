"""Download the supplied test images for best-effort visual annotation.

The Parquet `labels` values are placeholders and are ignored.
"""
from pathlib import Path
import hashlib
import requests

URL = "https://huggingface.co/datasets/Bingsu/Human_Action_Recognition/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
OUT = Path(__file__).resolve().parent / "data" / "test.parquet"
EXPECTED_BYTES = 98055831

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.stat().st_size == EXPECTED_BYTES:
        print(f"Already downloaded: {OUT}")
        return
    tmp = OUT.with_suffix(".part")
    with requests.get(URL, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with tmp.open("wb") as file:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    file.write(chunk)
    tmp.replace(OUT)
    print(f"Saved {OUT}, {OUT.stat().st_size} bytes, SHA256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")

if __name__ == "__main__":
    main()
