"""Serve CIFAR predictions using the Triton HTTP v2 inference protocol."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
from typing import BinaryIO
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request, UploadFile
import httpx
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from mlops_practice.serving_config import read_serving_config


@dataclass
class Model:
    name: str
    version: str
    classes: list[str]
    stats_path: Path

    @property
    def path(self) -> str:
        return f"/v2/models/{quote(self.name, safe='')}/versions/{quote(self.version, safe='')}"

    @classmethod
    def from_env(cls) -> Model:
        config = read_serving_config(
            Path(os.environ.get("SERVING_CONFIG", "configs/serving.json"))
        )
        stats_path = Path(os.environ.get("STATS_PATH", "data/processed/serving/stats.json"))
        normalization(stats_path.read_bytes())
        classes = json.loads(stats_path.with_name("classes.json").read_text(encoding="utf-8"))
        if (
            not isinstance(classes, list)
            or len(classes) != 10
            or not all(isinstance(name, str) and name for name in classes)
        ):
            raise ValueError("Expected the ten CIFAR class names in classes.json")
        return cls(config["model_name"], config["model_version"], classes, stats_path)


@lru_cache(maxsize=1)
def normalization(raw: bytes) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    stats = json.loads(raw)
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,):
        raise ValueError("stats.json must contain a mean and std for each RGB channel")
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
        raise ValueError("Expected finite normalization statistics with positive std")
    return mean.reshape(3, 1, 1), std.reshape(3, 1, 1)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = Model.from_env()
    async with httpx.AsyncClient(
        base_url=os.environ.get("TRITON_URL", "http://localhost:8000"), timeout=10.0
    ) as client:
        app.state.client = client
        yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health(request: Request) -> dict[str, str]:
    model: Model = request.app.state.model
    client: httpx.AsyncClient = request.app.state.client
    try:
        for path in ("/v2/health/ready", f"{model.path}/ready"):
            (await client.get(path)).raise_for_status()
    except httpx.HTTPError as error:
        raise HTTPException(503, "Triton or the requested model version is unavailable") from error
    return {"status": "ready"}


def preprocess(file: BinaryIO, model: Model) -> NDArray[np.float32]:
    try:
        with Image.open(file, formats=("PNG", "JPEG")) as source:
            image = source.convert("RGB")
            if image.size != (32, 32):
                image = image.resize((32, 32), Image.Resampling.BILINEAR)
            pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "Expected a readable PNG or JPEG image") from error
    try:
        mean, std = normalization(model.stats_path.read_bytes())
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise HTTPException(503, "Normalization statistics are unavailable or invalid") from error
    return (pixels / np.float32(255) - mean) / std


@dataclass
class Prediction:
    class_id: int
    class_name: str
    probabilities: list[float]
    model_name: str
    model_version: str


@app.post("/predict")
async def predict(file: UploadFile, request: Request) -> Prediction:
    model: Model = request.app.state.model
    client: httpx.AsyncClient = request.app.state.client
    pixels = await asyncio.to_thread(preprocess, file.file, model)
    # The Triton binary extension avoids serializing 3072 floats as decimal strings.
    binary = pixels.astype("<f4", copy=False).tobytes(order="C")
    header = json.dumps(
        {
            "inputs": [
                {
                    "name": "input",
                    "shape": [1, 3, 32, 32],
                    "datatype": "FP32",
                    "parameters": {"binary_data_size": len(binary)},
                }
            ],
            "outputs": [{"name": "logits", "parameters": {"binary_data": False}}],
        }
    ).encode("utf-8")
    try:
        response = await client.post(
            f"{model.path}/infer",
            content=header + binary,
            headers={
                "Content-Type": "application/octet-stream",
                "Inference-Header-Content-Length": str(len(header)),
            },
        )
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise HTTPException(503, "Triton inference is unavailable") from error
    try:
        output = response.json()["outputs"][0]
        logits = np.asarray(output["data"], dtype=np.float64)
        if (
            output["name"] != "logits"
            or output["shape"] != [1, len(model.classes)]
            or logits.shape != (len(model.classes),)
            or not np.isfinite(logits).all()
        ):
            raise ValueError("Unexpected model output")
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise HTTPException(502, "Triton returned invalid logits") from error
    weights = np.exp(logits - logits.max())
    probabilities = weights / weights.sum()
    class_id = int(probabilities.argmax())
    return Prediction(
        class_id, model.classes[class_id], probabilities.tolist(), model.name, model.version
    )
