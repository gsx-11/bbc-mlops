import json
import logging
import tempfile
import time
from pathlib import Path

import hydra
import mlflow
import pandas as pd
import yaml
from omegaconf import OmegaConf
from sklearn.metrics import accuracy_score, f1_score

import classical
import lstm
import tracking
from plots import plot_confusion, plot_wordclouds

log = logging.getLogger(__name__)


def log_run(cfg, settings, metrics, history, train, predictions, output):
    uri = tracking.setup(cfg.mlflow)
    with mlflow.start_run(run_name=cfg.model.name) as run:
        train_file = Path(cfg.paths.processed_dir, "train.csv")
        mlflow.set_tags(tracking.lineage_tags(cfg.paths.raw_data, train_file))
        mlflow.set_tag("model", cfg.model.name)
        mlflow.log_params(pd.json_normalize(settings).to_dict("records")[0])
        mlflow.log_metrics(metrics)
        for step, values in enumerate(history, start=1):
            mlflow.log_metrics({f"epoch_{k}": v for k, v in values.items()}, step=step)
        if patch := tracking.git_patch():
            mlflow.log_text(patch, "uncommitted_changes.patch")
        with tempfile.TemporaryDirectory() as tmp:
            plot_confusion(
                predictions["label"], predictions["predicted"], cfg.data.labels,
                cfg.model.name, f"{tmp}/confusion_matrix.png",
            )
            plot_wordclouds(
                train, cfg.evaluation.wordcloud_max_words, cfg.seed, f"{tmp}/wordclouds.png"
            )
            mlflow.log_artifacts(tmp, "figures")
        mlflow.log_artifact(output / "config.yaml")
        mlflow.log_artifact(output / "predictions.csv")
        if cfg.mlflow.log_model:
            for path in output.glob("model.*"):
                mlflow.log_artifact(path, "model")
        log.info("MLflow run %s recorded in %s", run.info.run_id, uri)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg):
    train = pd.read_csv(Path(cfg.paths.processed_dir, "train.csv"))
    test = pd.read_csv(Path(cfg.paths.processed_dir, "test.csv"))
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    family = {"classical": classical, "lstm": lstm}[cfg.model.family]
    start = time.perf_counter()
    classes, proba, selection_score, history = family.fit_predict(cfg, train, test, output)
    seconds = time.perf_counter() - start

    predictions = test[["id", "label", "in_train"]].assign(
        predicted=[classes[i] for i in proba.argmax(axis=1)],
        confidence=proba.max(axis=1).round(4),
    )
    metrics = {
        "accuracy": accuracy_score(predictions["label"], predictions["predicted"]),
        "f1_macro": f1_score(predictions["label"], predictions["predicted"], average="macro"),
        "selection_f1_macro": selection_score,  # CV or validation split, never the test set
    }
    resolved = OmegaConf.to_container(cfg, resolve=True)
    settings = {k: resolved[k] for k in ("seed", "data", "preprocessing", "features", "model")}

    predictions.to_csv(output / "predictions.csv", index=False)
    (output / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    Path(cfg.metrics_file).write_text(json.dumps(metrics, indent=2) + "\n")
    log.info("%s %s", cfg.model.name, metrics)
    log_run(
        cfg, settings, {**metrics, "train_seconds": seconds}, history, train, predictions, output
    )
    return selection_score


if __name__ == "__main__":
    main()
