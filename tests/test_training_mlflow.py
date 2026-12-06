"""Tests for Optuna + MLflow nested run integration."""

from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")
optuna = pytest.importorskip("optuna")
from mlflow.tracking import MlflowClient  # pylint: disable=wrong-import-position


def test_optuna_mlflow_nested_runs(tmp_path: Path, monkeypatch):
    """Verify parent run, nested child runs, pruning, and parentRunId linkage."""
    tracking_uri = f"sqlite:///{tmp_path / 'test_mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    exp_name = "test-optuna-nested"
    mlflow.set_experiment(exp_name)

    sampler = optuna.samplers.TPESampler(seed=42)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=1, n_warmup_steps=0)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    with mlflow.start_run(run_name="optuna_hyperparameter_optimization") as parent:
        parent_id = parent.info.run_id

        def objective(trial: optuna.Trial) -> float:
            lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
            with mlflow.start_run(run_name=f"optuna_trial_{trial.number}", nested=True):
                mlflow.log_params({"trial_number": trial.number, "lr": lr})
                val_acc = 0.5 + 0.1 * trial.number
                mlflow.log_metric("val_accuracy", val_acc, step=0)
                trial.report(val_acc, step=0)
                if trial.number == 2:
                    mlflow.set_tag("trial_state", "pruned")
                    raise optuna.TrialPruned()
                mlflow.set_tag("trial_state", "complete")
                return val_acc

        study.optimize(objective, n_trials=3)

        with mlflow.start_run(run_name="final_model_training", nested=True):
            mlflow.log_params(study.best_params)
            mlflow.log_metric("val_accuracy", study.best_value)

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(exp_name)
    runs = client.search_runs(experiment_ids=[exp.experiment_id])

    # 1 parent + 3 trials + 1 final_model_training = 5 runs
    assert len(runs) == 5

    parent_runs = [
        r for r in runs if r.info.run_name == "optuna_hyperparameter_optimization"
    ]
    assert len(parent_runs) == 1

    child_runs = [r for r in runs if r.info.run_id != parent_id]
    assert len(child_runs) == 4
    for child in child_runs:
        assert child.data.tags.get("mlflow.parentRunId") == parent_id

    pruned = [r for r in child_runs if r.data.tags.get("trial_state") == "pruned"]
    assert len(pruned) == 1
    assert study.best_trial.number == 1
