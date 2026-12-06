"""Transfer learning with Optuna hyperparameter search and MLflow tracking."""

import os
from pathlib import Path
import random

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position
import mlflow
import mlflow.pytorch
import optuna
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

DEFAULT_EXPERIMENT_NAME = "oxford-iiit-pet-classification"
DEFAULT_MODEL_NAME = "pet-classifier"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageNetNormalize(nn.Module):
    """Normalize [0, 1] RGB tensor with ImageNet mean and standard deviation."""

    def __init__(self) -> None:
        super().__init__()
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize input batch."""
        return (x - self.mean) / self.std


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_dataloaders(
    data_dir: Path, batch_size: int, seed: int
) -> tuple[DataLoader, DataLoader, list[str]]:
    """Load Oxford-IIIT Pet trainval split and divide it 80/20 into train/val."""
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )
    dataset = datasets.OxfordIIITPet(
        root=str(data_dir),
        split="trainval",
        download=True,
        transform=transform,
    )
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size], generator=generator
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, list(dataset.classes)


def build_model(architecture: str, num_classes: int) -> nn.Module:
    """Build a frozen-backbone transfer learning model with ImageNet normalization."""
    if architecture == "mobilenet_v2":
        backbone = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
        )
        for param in backbone.parameters():
            param.requires_grad = False
        in_features = backbone.classifier[1].in_features
        backbone.classifier[1] = nn.Linear(in_features, num_classes)
    elif architecture == "mobilenet_v3_small":
        backbone = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        )
        for param in backbone.parameters():
            param.requires_grad = False
        in_features = backbone.classifier[3].in_features
        backbone.classifier[3] = nn.Linear(in_features, num_classes)
    elif architecture == "resnet18":
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        for param in backbone.parameters():
            param.requires_grad = False
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    return nn.Sequential(ImageNetNormalize(), backbone)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Train model for one epoch and return (loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate model on a DataLoader and return (loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def run_training(
    architecture: str,
    batch_size: int,
    lr: float,
    epochs: int,
    seed: int,
    data_dir: Path,
    device: torch.device,
    trial: optuna.Trial | None = None,
) -> tuple[nn.Module, list[str], float]:
    """Train a model configuration, logging epoch metrics to the active MLflow run."""
    set_seed(seed)
    train_loader, val_loader, class_names = get_dataloaders(data_dir, batch_size, seed)
    model = build_model(architecture, num_classes=len(class_names)).to(device)

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr)

    mlflow.log_params(
        {
            "architecture": architecture,
            "batch_size": batch_size,
            "lr": lr,
            "epochs": epochs,
            "seed": seed,
            "dataset": "OxfordIIITPet",
            "num_classes": len(class_names),
        }
    )

    best_val_acc = 0.0
    train_losses: list[float] = []
    val_losses: list[float] = []
    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        best_val_acc = max(best_val_acc, val_acc)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        mlflow.log_metrics(
            {
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            },
            step=epoch,
        )

        if trial is not None:
            trial.report(val_acc, step=epoch)
            if trial.should_prune():
                mlflow.set_tag("trial_state", "pruned")
                raise optuna.TrialPruned()

    fig, ax = plt.subplots()
    ax.plot(range(len(train_losses)), train_losses, label="Train Loss")
    ax.plot(range(len(val_losses)), val_losses, label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"Loss Curve ({architecture})")
    ax.legend()
    plot_path = Path("loss_curve.png")
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(str(plot_path))
    plot_path.unlink(missing_ok=True)

    return model, class_names, best_val_acc


@click.command()
@click.option("--n-trials", type=int, default=6, show_default=True)
@click.option("--trial-epochs", type=int, default=2, show_default=True)
@click.option("--final-epochs", type=int, default=4, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--data-dir", type=click.Path(), default="data", show_default=True)
@click.option(
    "--experiment-name",
    type=str,
    default=DEFAULT_EXPERIMENT_NAME,
    show_default=True,
)
@click.option("--model-name", type=str, default=DEFAULT_MODEL_NAME, show_default=True)
def main(
    n_trials: int,
    trial_epochs: int,
    final_epochs: int,
    seed: int,
    data_dir: str,
    experiment_name: str,
    model_name: str,
) -> None:
    """Run Optuna hyperparameter search and register the best model in MLflow."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(data_dir)

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    with mlflow.start_run(run_name="optuna_hyperparameter_optimization"):
        mlflow.log_params(
            {
                "n_trials": n_trials,
                "trial_epochs": trial_epochs,
                "final_epochs": final_epochs,
                "seed": seed,
                "search_architectures": "mobilenet_v2,mobilenet_v3_small,resnet18",
                "search_batch_sizes": "32,64",
                "search_lr_range": "1e-4..1e-2",
            }
        )

        def objective(trial: optuna.Trial) -> float:
            architecture = trial.suggest_categorical(
                "architecture", ["mobilenet_v2", "mobilenet_v3_small", "resnet18"]
            )
            batch_size = trial.suggest_categorical("batch_size", [32, 64])
            lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

            run_name = f"optuna_trial_{trial.number}"
            pruned = False
            with mlflow.start_run(run_name=run_name, nested=True):
                mlflow.log_param("trial_number", trial.number)
                try:
                    _, _, val_acc = run_training(
                        architecture=architecture,
                        batch_size=batch_size,
                        lr=lr,
                        epochs=trial_epochs,
                        seed=seed,
                        data_dir=data_path,
                        device=device,
                        trial=trial,
                    )
                    mlflow.set_tag("trial_state", "complete")
                    return val_acc
                except optuna.TrialPruned:
                    mlflow.set_tag("trial_state", "pruned")
                    pruned = True
                except Exception as exc:
                    mlflow.set_tag("trial_state", "failed")
                    mlflow.set_tag("error", str(exc))
                    raise

            if pruned:
                raise optuna.TrialPruned()

        study.optimize(objective, n_trials=n_trials, catch=(RuntimeError,))

        completed_trials = [
            t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
        ]
        pruned_trials = [
            t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED
        ]

        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metrics(
            {
                "best_trial_number": study.best_trial.number,
                "best_trial_val_accuracy": study.best_value,
                "completed_trials": len(completed_trials),
                "pruned_trials": len(pruned_trials),
            }
        )

        trials_df = study.trials_dataframe()
        trials_csv = Path("trials_summary.csv")
        trials_df.to_csv(trials_csv, index=False)
        mlflow.log_artifact(str(trials_csv))
        trials_csv.unlink(missing_ok=True)

        best = study.best_params
        with mlflow.start_run(run_name="final_model_training", nested=True):
            model, class_names, final_val_acc = run_training(
                architecture=best["architecture"],
                batch_size=best["batch_size"],
                lr=best["lr"],
                epochs=final_epochs,
                seed=seed,
                data_dir=data_path,
                device=device,
            )
            mlflow.log_dict({"classes": class_names}, "class_labels.json")
            model_cpu = model.to("cpu")
            model_cpu.eval()
            sample_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)
            with torch.no_grad():
                sample_output = model_cpu(sample_input).numpy()
            signature = mlflow.models.infer_signature(
                sample_input.numpy(), sample_output
            )
            mlflow.pytorch.log_model(
                model_cpu,
                name="model",
                registered_model_name=model_name,
                serialization_format="pickle",
                signature=signature,
            )
            click.echo(
                f"Registered {model_name} ({best['architecture']}) "
                f"with val_accuracy={final_val_acc:.4f}"
            )


if __name__ == "__main__":
    # pylint: disable=no-value-for-parameter
    main()
