"""Compare HW3 test metrics with predictions from the HTTP wrapper."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os

import httpx
import numpy as np

from mlops_practice.s3 import make_client, read_object
from mlops_practice.serving_client import (
    TestSet,
    client_arguments,
    load_test_set,
    post_image,
    probabilities,
)
from mlops_practice.serving_config import ServingConfig, read_serving_config


async def evaluate(url: str, test: TestSet, config: ServingConfig) -> dict[str, float]:
    classes = len(test.classes)
    matrix = np.zeros((classes, classes), dtype=np.int64)
    losses: list[float] = []
    queue = iter(test.images)
    async with httpx.AsyncClient(base_url=url, timeout=30.0) as client:

        async def worker() -> None:
            for image in queue:
                try:
                    scores = probabilities(await post_image(client, image), test.classes, config)
                except (httpx.HTTPError, ValueError, TypeError) as error:
                    raise ValueError(f"{image.filename}: {error}") from error
                prediction = max(range(classes), key=scores.__getitem__)
                matrix[image.label, prediction] += 1
                p_true = scores[image.label]
                losses.append(-math.log(p_true) if p_true > 0 else math.inf)

        await asyncio.gather(*(worker() for _ in range(8)))

    correct = matrix.diagonal()
    f1 = 2 * correct / np.maximum(1, matrix.sum(axis=1) + matrix.sum(axis=0))
    return {
        "loss": math.fsum(losses) / len(losses),
        "accuracy": float(correct.sum()) / len(losses),
        "macro_f1": float(f1.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    client_arguments(parser)
    parser.add_argument("--loss-atol", type=float, default=1e-5)
    parser.add_argument("--accuracy-atol", type=float, default=0.0)
    parser.add_argument("--macro-f1-atol", type=float, default=1e-7)
    args = parser.parse_args()
    tolerances = {
        "loss": args.loss_atol,
        "accuracy": args.accuracy_atol,
        "macro_f1": args.macro_f1_atol,
    }
    if any(not math.isfinite(value) or value < 0 for value in tolerances.values()):
        parser.error("tolerances must be finite and non-negative")
    config = read_serving_config(args.config)
    prefix = (args.run_prefix or config["run_prefix"]).rstrip("/")
    s3 = make_client()
    bucket = os.environ["S3_BUCKET"]
    expected: dict[str, float] = json.loads(read_object(s3, bucket, f"{prefix}/metrics.json"))[
        "test"
    ]
    test = load_test_set(s3, bucket, prefix)
    scores = asyncio.run(evaluate(args.url, test, config))
    print(f"{prefix} · {test.prefix} · {len(test.images)} test images")
    print("| Метрика | Обучение | Сервис | Абсолютная разница | Допуск |")
    print("|---|---:|---:|---:|---:|")
    failed: list[str] = []
    for metric, atol in tolerances.items():
        diff = abs(expected[metric] - scores[metric])
        print(
            f"| {metric} | {expected[metric]:.9f} | {scores[metric]:.9f} | {diff:.3g} | {atol:g} |"
        )
        if not math.isfinite(diff) or diff > atol:
            failed.append(metric)
    if failed:
        raise SystemExit(f"Exceeded absolute tolerance for {', '.join(failed)}")


if __name__ == "__main__":
    main()
