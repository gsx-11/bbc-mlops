"""Stage `evaluate`: test metrics and confusion matrix for the selected model."""
import json
from pathlib import Path

import hydra
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from omegaconf import DictConfig  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)

import mlflow  # noqa: E402
from hydra.core.hydra_config import HydraConfig  # noqa: E402

from src.tracking import flatten_cfg, provenance, setup_mlflow  # noqa: E402
from src.utils import model_name  # noqa: E402


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    name = model_name()
    model = joblib.load(Path(cfg.paths.models_dir) / f"{name}.joblib")
    x_test = sp.load_npz(Path(cfg.data.features_dir) / "X_test.npz")
    y_test = pd.read_csv(Path(cfg.data.processed_dir) / "test.csv", keep_default_na=False)[
        "category"
    ]
    y_pred = model.predict(x_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
    }
    metrics_dir = Path(cfg.paths.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{name}.json").write_text(json.dumps(metrics, indent=2))

    plots_dir = Path(cfg.paths.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, xticks_rotation=45)
    ax.set_title(f"Confusion matrix - {name}")
    fig.tight_layout()
    plot_path = plots_dir / f"confusion_{name}.png"
    fig.savefig(plot_path, dpi=120)

    uri = setup_mlflow(cfg)
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"model": name, **provenance()})
        mlflow.log_params(flatten_cfg(cfg))
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(plot_path))
        mlflow.log_artifacts(str(Path(HydraConfig.get().runtime.output_dir) / ".hydra"), "hydra")
        mlflow.sklearn.log_model(model, name="model")
        print(f"mlflow: run {run.info.run_id} logged to {uri}")

    print(classification_report(y_test, y_pred))
    print(f"evaluate: {name} {metrics}")


if __name__ == "__main__":
    main()
