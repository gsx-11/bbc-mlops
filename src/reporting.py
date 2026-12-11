"""Shared evaluation reporting: metrics file, confusion matrix and the MLflow run."""
import json
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
from hydra.core.hydra_config import HydraConfig  # noqa: E402
from omegaconf import DictConfig  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)

from src.tracking import flatten_cfg, provenance, setup_mlflow  # noqa: E402


def evaluate_and_log(
    cfg: DictConfig,
    name: str,
    y_true,
    y_pred,
    log_model: Callable[[], None],
    extra: Callable[[], None] | None = None,
) -> dict[str, float]:
    """Write metrics + confusion matrix for model `name` and log everything to MLflow."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }
    metrics_dir = Path(cfg.paths.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{name}.json").write_text(json.dumps(metrics, indent=2))

    plots_dir = Path(cfg.paths.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plots_dir / f"confusion_{name}.png"
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, xticks_rotation=45)
    ax.set_title(f"Confusion matrix - {name}")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    uri = setup_mlflow(cfg)
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"model": name, **provenance()})
        mlflow.log_params(flatten_cfg(cfg))
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(plot_path))
        mlflow.log_artifacts(str(Path(HydraConfig.get().runtime.output_dir) / ".hydra"), "hydra")
        log_model()
        if extra is not None:
            extra()
        print(f"mlflow: run {run.info.run_id} logged to {uri}")

    print(classification_report(y_true, y_pred))
    print(f"evaluate: {name} {metrics}")
    return metrics
