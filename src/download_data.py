"""Download the IBM HR Analytics Employee Attrition sample dataset.

The file is a fictionalised sample created by IBM data scientists and widely
mirrored for teaching / Kaggle use. It is NOT real IBM employee data.
Data are downloaded into ``data/`` (git-ignored) and never committed.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

# Public GitHub mirror of the IBM sample file. A second, independent mirror
# (mrc03/IBM-HR-Analytics-Employee-Attrition-Performance) was checked during
# development and returned a byte-identical file (same SHA-256 below).
URL = (
    "https://raw.githubusercontent.com/mragpavank/"
    "ibm-hr-analytics-attrition-dataset/master/"
    "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)
EXPECTED_SHA256 = "a5c31e38bd7fafc9bc333884eb181b06b41b8e5e488e8f7ccb27199fb3be7659"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"


def download(force: bool = False) -> Path:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and not force:
        print(f"Already present: {DEST}")
        return DEST
    print(f"Downloading {URL}")
    req = urllib.request.Request(URL, headers={"User-Agent": "hr-attrition-analytics"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (fixed URL)
        payload = resp.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(
            f"SHA-256 mismatch: got {digest}, expected {EXPECTED_SHA256}. "
            "Refusing to write an unverified file."
        )
    DEST.write_bytes(payload)
    print(f"Wrote {DEST} ({len(payload):,} bytes, sha256 verified)")
    return DEST


if __name__ == "__main__":
    download()
