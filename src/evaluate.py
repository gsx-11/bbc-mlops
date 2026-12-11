"""Stage `evaluate`: test metrics, confusion matrix and MLflow run for a sklearn model."""
from pathlib import Path

import hydra
import joblib
import mlflow
import pandas as pd
import scipy.sparse as sp
from omegaconf import DictConfig

from src.reporting import evaluate_and_log
from src.utils import model_name


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    name = model_name()
    model = joblib.load(Path(cfg.paths.models_dir) / f"{name}.joblib")
    x_test = sp.load_npz(Path(cfg.data.features_dir) / "X_test.npz")
    y_test = pd.read_csv(Path(cfg.data.processed_dir) / "test.csv", keep_default_na=False)[
        "category"
    ]
    evaluate_and_log(
        cfg, name, y_test, model.predict(x_test),
        log_model=lambda: mlflow.sklearn.log_model(model, name="model"),
    )


if __name__ == "__main__":
    main()
