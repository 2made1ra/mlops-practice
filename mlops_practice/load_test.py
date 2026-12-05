"""Run closed-loop HTTP load tests against the image prediction wrapper."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Iterator, Sequence
import csv
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import random
import subprocess
from time import perf_counter

import httpx
import numpy as np

from mlops_practice.s3 import make_client
from mlops_practice.serving_client import (
    TestImage,
    TestSet,
    client_arguments,
    load_test_set,
    post_image,
    probabilities,
)
from mlops_practice.serving_config import ServingConfig, read_serving_config


@dataclass
class Sample:
    index: int
    image: str
    ms: float
    status: int | None
    error: str


@dataclass
class Result:
    workers: int
    samples: list[Sample]
    elapsed: float
    avg_batch: float
    queue_ms: float

    @property
    def errors(self) -> int:
        return sum(bool(s.error) for s in self.samples)

    @property
    def rps(self) -> float:
        return (len(self.samples) - self.errors) / self.elapsed

    def latency(self, q: float) -> float:
        return float(np.percentile([s.ms for s in self.samples], q))


async def phase(
    client: httpx.AsyncClient,
    images: Sequence[TestImage],
    workers: int,
    classes: list[str],
    config: ServingConfig,
) -> tuple[list[Sample], float]:
    # Every coroutine pulls one image, sends it, and waits before pulling another.
    pending: Iterator[tuple[int, TestImage]] = enumerate(images)
    samples: list[Sample] = []

    async def worker() -> None:
        for index, image in pending:
            status: int | None = None
            error = ""
            started = perf_counter()
            try:
                response = await post_image(client, image)
            except httpx.RequestError as exc:
                finished = perf_counter()
                error = str(exc) or type(exc).__name__
            else:
                finished = perf_counter()
                status = response.status_code
                try:
                    probabilities(response, classes, config)
                except (httpx.HTTPStatusError, ValueError, TypeError) as exc:
                    error = str(exc) or type(exc).__name__
            samples.append(
                Sample(index, image.filename, (finished - started) * 1000, status, error)
            )

    started = perf_counter()
    await asyncio.gather(*(worker() for _ in range(workers)))
    return samples, perf_counter() - started


async def counters(triton: httpx.AsyncClient, model: str) -> tuple[int, int, int]:
    response = await triton.get(f"{model}/stats")
    response.raise_for_status()
    stats = response.json()["model_stats"][0]
    queue = stats["inference_stats"]["queue"]
    return int(stats["inference_count"]), int(stats["execution_count"]), int(queue["ns"])


async def benchmark(
    args: argparse.Namespace, test: TestSet, config: ServingConfig
) -> tuple[list[Result], str]:
    model = f"/v2/models/{config['model_name']}/versions/{config['model_version']}"
    rng = random.Random(args.seed)
    # Reuse the same ordered sample for every worker count.
    warmup = rng.choices(test.images, k=args.warmup)
    measured = rng.choices(test.images, k=args.requests)
    results: list[Result] = []
    async with httpx.AsyncClient(base_url=args.triton_url, timeout=10.0) as triton:
        response = await triton.get("/v2")
        response.raise_for_status()
        version = response.json()["version"]
        response = await triton.get(f"{model}/config")
        response.raise_for_status()
        settings = response.json()
        groups = ", ".join(f"{g['count']} × {g['kind']}" for g in settings["instance_group"])
        batch = settings["dynamic_batching"]
        conditions = (
            f"Triton {version}, {config['model_name']} v{config['model_version']}, {groups}. "
            f"Максимальный батч {settings['max_batch_size']}, задержка очереди "
            f"{batch.get('max_queue_delay_microseconds', 0)} мкс, "
            f"preferred_batch_size {batch.get('preferred_batch_size', [])}."
        )
        for workers in args.workers:
            limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
            async with httpx.AsyncClient(base_url=args.url, timeout=30.0, limits=limits) as client:
                print(f"Running {workers} workers", flush=True)
                await phase(client, warmup, workers, test.classes, config)
                before = await counters(triton, model)
                samples, elapsed = await phase(client, measured, workers, test.classes, config)
                after = await counters(triton, model)
                count, runs, queue_ns = (a - b for a, b in zip(after, before, strict=True))
                results.append(
                    Result(
                        workers,
                        samples,
                        elapsed,
                        count / runs if runs else 0.0,
                        queue_ns / count / 1e6 if count else 0.0,
                    )
                )
    return results, conditions


def client_cpu() -> str:
    if platform.system() == "Darwin":
        info = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        return info.stdout.strip() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", maxsplit=1)[-1].strip()
    return platform.machine()


def conclusions(results: list[Result]) -> str:
    results = sorted(results, key=lambda r: r.workers)
    first, last = results[0], results[-1]
    best = max(results, key=lambda row: row.rps)
    if best.rps == 0:
        return "Все измеренные запросы завершились ошибкой. Причины записаны в CSV."
    summary = (
        f"При числе клиентов от {first.workers} до {last.workers} медиана задержки "
        f"изменилась с {first.latency(50):.2f} до {last.latency(50):.2f} мс. "
        f"Максимум в серии составил {best.rps:.1f} успешных запросов/с "
        f"при числе клиентов {best.workers}."
    )
    if best.workers < last.workers:
        summary += f" На последней ступени пропускная способность упала до {last.rps:.1f}."
    else:
        summary += " Для поиска предела пропускной способности нужна более высокая нагрузка."
    mean_ms = sum(sample.ms for sample in last.samples) / len(last.samples)
    return (
        f"{summary} Средний батч Triton изменился с {first.avg_batch:.2f} до "
        f"{last.avg_batch:.2f} изображения. На последней ступени из {mean_ms:.2f} мс "
        f"средней задержки {last.queue_ms:.2f} мс приходилось на очередь Triton, "
        "остальное время включало передачу HTTP, обработку изображения и вычисление модели."
    )


def write_results(
    args: argparse.Namespace, test: TestSet, results: list[Result], conditions: str
) -> None:
    args.raw.parent.mkdir(parents=True, exist_ok=True)
    with args.raw.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["workers", "index", "image", "latency_ms", "http_status", "error"])
        for row in results:
            for s in sorted(row.samples, key=lambda item: item.index):
                writer.writerow([row.workers, s.index, s.image, f"{s.ms:.6f}", s.status, s.error])
    lines = [
        "# Нагрузочный тест POST /predict",
        "",
        f"Клиент — {client_cpu()}, {os.cpu_count()} логических ядер, {platform.platform()}.",
        args.environment,
        conditions,
        (
            f"Выборка `{test.prefix}`, seed {args.seed}. На каждую ступень приходится "
            f"{args.warmup} запросов прогрева и {args.requests} измеренных запросов."
        ),
        "Задержка включает все измеренные запросы. RPS учитывает только успешные ответы.",
        "",
        "| Workers | Запросов | Ошибок | RPS | Среднее, мс | Медиана, мс | p90, мс | p95, мс |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        mean = np.mean([s.ms for s in row.samples])
        lines.append(
            f"| {row.workers} | {len(row.samples)} | {row.errors} | {row.rps:.2f} | "
            f"{mean:.2f} | {row.latency(50):.2f} | {row.latency(90):.2f} | {row.latency(95):.2f} |"
        )
    lines += ["", "## Выводы", "", conclusions(results), ""]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    client_arguments(parser)
    parser.add_argument("--triton-url", default="http://localhost:8000", help="metadata/stats URL")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 5, 10])
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw", type=Path, default=Path("data/interim/serving/load_test.csv"))
    parser.add_argument("--report", type=Path, default=Path("reports/load_test.md"))
    parser.add_argument(
        "--environment",
        help="describe service location and Docker architecture (including emulation)",
    )
    args = parser.parse_args()
    if args.requests < 1000 or args.warmup < 1 or not all(w > 0 for w in args.workers):
        parser.error("--requests must be ≥1000, --warmup and --workers must be positive")
    if not args.environment:
        if httpx.URL(args.url).host not in {"localhost", "127.0.0.1", "::1"}:
            parser.error("describe the remote hosts with --environment")
        args.environment = "Клиент и сервис расположены на одной машине, HTTP через loopback."
    config = read_serving_config(args.config)
    prefix = (args.run_prefix or config["run_prefix"]).rstrip("/")
    s3 = make_client()
    test = load_test_set(s3, os.environ["S3_BUCKET"], prefix)
    results, conditions = asyncio.run(benchmark(args, test, config))
    write_results(args, test, results, conditions)
    print(f"Raw timings: {args.raw}\nReport: {args.report}")
    if any(row.errors for row in results):
        raise SystemExit("Load test returned failed requests; see raw timings")


if __name__ == "__main__":
    main()
