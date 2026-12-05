"""Identify the HW3 run and its version in the Triton model repository."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import TypedDict


class ServingConfig(TypedDict):
    run_prefix: str
    model_name: str
    model_version: str


def read_serving_config(path: Path = Path("configs/serving.json")) -> ServingConfig:
    config: ServingConfig = json.loads(path.read_text(encoding="utf-8"))
    if not config["run_prefix"].strip("/"):
        raise ValueError("Set run_prefix to the S3 directory containing model.pt and config.json")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", config["model_name"]):
        raise ValueError("model_name must contain only letters, digits, underscores or hyphens")
    if not re.fullmatch(r"[1-9][0-9]*", config["model_version"]):
        raise ValueError("model_version must be a positive decimal integer encoded as a string")
    return config
