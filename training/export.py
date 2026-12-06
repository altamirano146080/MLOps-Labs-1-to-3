"""Select the best registered MLflow model, evaluate on test, and export to ONNX."""

import json
import os
from pathlib import Path
import time

import click
import mlflow
import mlflow.artifacts
import mlflow.pytorch
from mlflow.tracking import MlflowClient
import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DEFAULT_MODEL_NAME = "pet-classifier"
DEFAULT_OUTPUT_DIR = "model"


def select_best_version(client: MlflowClient, model_name: str):
    """Return (best_version, best_val_accuracy) among registered model versions."""
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise RuntimeError(f"No registered versions found for model '{model_name}'.")

    best_version = None
    best_val_acc = -1.0
    for version in versions:
        run = client.get_run(version.run_id)
        val_acc = run.data.metrics.get("val_accuracy", -1.0)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_version = version

    if best_version is None:
        raise RuntimeError(f"Could not find val_accuracy for '{model_name}'.")
    return best_version, best_val_acc


def evaluate_on_test(model: torch.nn.Module, data_dir: Path) -> float:
    """Evaluate the model once on the official Oxford-IIIT Pet test split."""
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )
    test_ds = datasets.OxfordIIITPet(
        root=str(data_dir),
        split="test",
        download=True,
        transform=transform,
    )
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += images.size(0)
    return correct / total


def export_and_verify_onnx(model: torch.nn.Module, onnx_path: Path) -> float:
    """Export PyTorch model to ONNX, verify outputs match, and return latency (ms)."""
    dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        opset_version=18,
        external_data=False,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    start = time.perf_counter()
    ort_out = session.run(None, {input_name: dummy_input.numpy()})[0]
    latency_ms = (time.perf_counter() - start) * 1000.0

    np.testing.assert_allclose(torch_out, ort_out, rtol=1e-3, atol=1e-4)
    return latency_ms


@click.command()
@click.option("--model-name", type=str, default=DEFAULT_MODEL_NAME, show_default=True)
@click.option(
    "--output-dir", type=click.Path(), default=DEFAULT_OUTPUT_DIR, show_default=True
)
@click.option("--data-dir", type=click.Path(), default="data", show_default=True)
def main(model_name: str, output_dir: str, data_dir: str) -> None:
    """Select best model, evaluate on test, export ONNX, and set champion alias."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    best_version, best_val_acc = select_best_version(client, model_name)
    click.echo(
        f"Selected {model_name} v{best_version.version} "
        f"(run_id={best_version.run_id}, val_accuracy={best_val_acc:.4f})"
    )

    model = mlflow.pytorch.load_model(f"models:/{model_name}/{best_version.version}")
    model.to("cpu")
    model.eval()

    test_acc = evaluate_on_test(model, Path(data_dir))
    client.log_metric(best_version.run_id, "test_accuracy", test_acc)
    click.echo(f"Test accuracy: {test_acc:.4f}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    onnx_path = out_path / "model.onnx"

    latency_ms = export_and_verify_onnx(model, onnx_path)
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    client.log_metric(best_version.run_id, "onnx_size_mb", size_mb)
    client.log_metric(best_version.run_id, "onnx_latency_ms", latency_ms)
    click.echo(f"Exported ONNX to {onnx_path} ({size_mb:.2f} MB, {latency_ms:.2f} ms)")

    labels_artifact = mlflow.artifacts.download_artifacts(
        run_id=best_version.run_id, artifact_path="class_labels.json"
    )
    with open(labels_artifact, "r", encoding="utf-8") as src:
        labels_data = json.load(src)
    with open(out_path / "class_labels.json", "w", encoding="utf-8") as dst:
        json.dump(labels_data, dst, indent=2)

    client.set_registered_model_alias(model_name, "champion", best_version.version)

    run_metrics = client.get_run(best_version.run_id).data.metrics
    metadata = {
        "model_name": model_name,
        "version": str(best_version.version),
        "alias": "champion",
        "run_id": best_version.run_id,
        "metrics": run_metrics,
    }
    with open(out_path / "metadata.json", "w", encoding="utf-8") as dst:
        json.dump(metadata, dst, indent=2)

    click.echo(f"Saved class_labels.json and metadata.json in {out_path}/")


if __name__ == "__main__":
    # pylint: disable=no-value-for-parameter
    main()
