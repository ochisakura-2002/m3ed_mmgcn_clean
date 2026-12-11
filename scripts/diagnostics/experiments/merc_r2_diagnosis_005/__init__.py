"""Versioned, frozen-input Protocol B paired probe."""

from hashlib import sha256
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
CONFIG = Path("configs/benchmarks/ablations/merc_r2_diagnosis_005/probe.yaml")
DOCS = Path("docs/research/r2_diagnosis_implementation_005")
CONTRACT_SHA256 = "3263be6cd9df7d3d283858f74182f3712337beaf5abc4cc872bafed896435a34"
GROUP = "merc_r2_diagnosis_005"
SESSIONS = ("Ses01", "Ses02", "Ses03", "Ses04")
LABELS = ("hap", "sad", "neu", "ang", "exc", "fru")


def contract():
    raw = (ROOT / CONFIG).read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != CONTRACT_SHA256:
        raise ValueError("paired probe config differs from the registered contract")
    return yaml.safe_load(raw)
