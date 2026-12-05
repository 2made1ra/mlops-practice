"""Shared test images and HTTP contract for the serving checks."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from mlops_practice.s3 import checked_object, read_object
from mlops_practice.serving_config import ServingConfig

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client

    from mlops_practice.convert import Annotations, ImageRecord
    from mlops_practice.publish import Manifest
    from mlops_practice.train import Config


@dataclass(frozen=True)
class TestImage:
    filename: str
    label: int
    png: bytes


@dataclass
class TestSet:
    prefix: str
    classes: list[str]
    images: list[TestImage]


def client_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=Path("configs/serving.json"))
    parser.add_argument("--run-prefix", help="override the selected S3 model run")
    parser.add_argument("--url", default="http://localhost:8080", help="wrapper base URL")


def load_test_set(s3: S3Client, bucket: str, run_prefix: str) -> TestSet:
    run: Config = json.loads(read_object(s3, bucket, f"{run_prefix}/config.json"))
    prefix = run["data"]["s3_path"].rstrip("/")
    manifest: Manifest = json.loads(read_object(s3, bucket, f"{prefix}/manifest.json"))
    entries = {entry["path"]: entry for entry in manifest["files"]}
    name = "annotations/test.json"
    annotations: Annotations = json.loads(
        checked_object(s3, bucket, f"{prefix}/{name}", entries[name]["sha256"])
    )
    classes, records = annotations["classes"], annotations["images"]
    if not records or len(records) != manifest["num_images"]["test"]:
        raise ValueError(f"Unexpected number of images in {prefix}/{name}: {len(records)}")

    def download(row: ImageRecord) -> TestImage:
        label = row["label"]
        if not 0 <= label < len(classes) or row["label_name"] != classes[label]:
            raise ValueError(f"Invalid test label for {row['file_name']}")
        png = checked_object(s3, bucket, f"{prefix}/{row['file_name']}", row["sha256"])
        return TestImage(Path(row["file_name"]).name, label, png)

    print(f"Reading {len(records)} test PNGs from s3://{bucket}/{prefix}", flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        return TestSet(prefix, classes, list(pool.map(download, records)))


async def post_image(client: httpx.AsyncClient, image: TestImage) -> httpx.Response:
    return await client.post("/predict", files={"file": (image.filename, image.png, "image/png")})


def probabilities(
    response: httpx.Response, classes: list[str], config: ServingConfig
) -> list[float]:
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict):
        raise TypeError("Expected a JSON object from /predict")
    if (result.get("model_name"), result.get("model_version")) != (
        config["model_name"],
        config["model_version"],
    ):
        raise ValueError("Unexpected model name or version in /predict")
    scores = result.get("probabilities")
    if (
        not isinstance(scores, list)
        or len(scores) != len(classes)
        or not all(type(p) in (int, float) and 0 <= p <= 1 for p in scores)
        or not math.isclose(sum(scores), 1.0, abs_tol=1e-5)
    ):
        raise ValueError("Invalid class probabilities from /predict")
    label = max(range(len(classes)), key=scores.__getitem__)
    if result.get("class_id") != label or result.get("class_name") != classes[label]:
        raise ValueError("Predicted class disagrees with the probabilities or dataset class order")
    return scores
