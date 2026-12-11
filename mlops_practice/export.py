"""Export an HW3 checkpoint and its preprocessing metadata for CPU serving."""

from __future__ import annotations

import argparse
import base64
import fcntl
import json
import os
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from mlops_practice.convert import Annotations
from mlops_practice.publish import Manifest
from mlops_practice.s3 import checked_object, make_client, read_object
from mlops_practice.serving_config import ServingConfig, read_serving_config
from mlops_practice.train import make_model, read_config

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client

TEMPLATE = Path(__file__).resolve().parents[1] / "configs/triton/config.pbtxt.template"


def export_onnx(model: nn.Module, path: Path) -> None:
    model.eval()
    generator = torch.Generator().manual_seed(42)
    example = torch.randn(2, 3, 32, 32, generator=generator)
    torch.onnx.export(
        model,
        (example,),
        path,
        dynamo=True,
        opset_version=18,
        input_names=["input"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", max=64)},),
        external_data=False,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        for batch_size in (1, 64):
            inputs = torch.randn(batch_size, 3, 32, 32, generator=generator)
            actual = session.run(["logits"], {"input": inputs.numpy()})[0]
            np.testing.assert_allclose(actual, model(inputs).numpy(), rtol=1e-4, atol=2e-5)


def write_demo_examples(
    client: S3Client, bucket: str, dataset: str, annotations: Annotations, path: Path
) -> None:
    classes = annotations["classes"]
    labels: set[int] = set()
    examples: list[dict[str, str]] = []
    for record in annotations["images"]:
        label = record["label"]
        if label in labels:
            continue
        if not 0 <= label < len(classes) or record["label_name"] != classes[label]:
            raise ValueError(f"Invalid test label for {record['file_name']}")
        filename = record["file_name"]
        png = checked_object(client, bucket, f"{dataset}/{filename}", record["sha256"])
        examples.append(
            {
                "filename": Path(filename).name,
                "class_name": classes[label],
                "image": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
            }
        )
        labels.add(label)
        if len(examples) == 4:
            break
    else:
        raise ValueError("Demo examples require test images from four distinct classes")
    path.write_text(
        json.dumps({"classes": classes, "examples": examples}) + "\n", encoding="utf-8"
    )


def export(config: ServingConfig, repository: Path, metadata: Path) -> None:
    client = make_client()
    bucket = os.environ["S3_BUCKET"]
    prefix = config["run_prefix"].strip("/")
    name, version = config["model_name"], config["model_version"]
    destination = repository / name / version
    repository.parent.mkdir(parents=True, exist_ok=True)
    metadata.mkdir(parents=True, exist_ok=True)
    # Stage on each destination filesystem so completed files can be installed by rename.
    with (
        TemporaryDirectory(dir=repository.parent) as workdir,
        TemporaryDirectory(dir=metadata) as metadir,
    ):
        work, meta_stage = Path(workdir), Path(metadir)
        config_path = work / "config.json"
        client.download_file(bucket, f"{prefix}/config.json", str(config_path))
        training = read_config(config_path)
        dataset = training["data"]["s3_path"].rstrip("/")
        manifest: Manifest = json.loads(read_object(client, bucket, f"{dataset}/manifest.json"))
        hashes = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
        stats = checked_object(client, bucket, f"{dataset}/stats.json", hashes["stats.json"])
        annotations: Annotations = json.loads(
            checked_object(
                client, bucket, f"{dataset}/annotations/test.json", hashes["annotations/test.json"]
            )
        )
        classes = annotations["classes"]
        (meta_stage / "stats.json").write_bytes(stats)
        (meta_stage / "classes.json").write_text(json.dumps(classes) + "\n", encoding="utf-8")
        write_demo_examples(client, bucket, dataset, annotations, meta_stage / "demo.json")
        model = make_model(training["model"], len(classes))
        checkpoint = work / "model.pt"
        client.download_file(bucket, f"{prefix}/model.pt", str(checkpoint))
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        export_onnx(model, work / "model.onnx")
        (work / "config.pbtxt").write_text(
            Template(TEMPLATE.read_text(encoding="utf-8")).substitute(
                model_name=name, model_version=version, classes=len(classes)
            ),
            encoding="utf-8",
        )
        with (metadata / ".export.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            destination.mkdir(parents=True, exist_ok=True)
            (work / "model.onnx").replace(destination / "model.onnx")
            (work / "config.pbtxt").replace(destination.parent / "config.pbtxt")
            for filename in ("stats.json", "classes.json", "demo.json"):
                (meta_stage / filename).replace(metadata / filename)
    print(f"Exported s3://{bucket}/{prefix}/model.pt to {destination}/model.onnx")
    print(f"Preprocessing metadata from s3://{bucket}/{dataset}/ saved in {metadata}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/serving.json"))
    parser.add_argument("--run-prefix", help="override the configured HW3 run prefix in S3")
    parser.add_argument("--repository", type=Path, default=Path("model_repository"))
    parser.add_argument("--metadata", type=Path, default=Path("data/processed/serving"))
    args = parser.parse_args()
    config = read_serving_config(args.config)
    if args.run_prefix:
        config["run_prefix"] = args.run_prefix
    export(config, args.repository, args.metadata)


if __name__ == "__main__":
    main()
