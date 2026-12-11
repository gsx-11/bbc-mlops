import json
from pathlib import Path

import hydra
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from plots import plot_confusion, plot_wordclouds


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg):
    reports, labels = Path(cfg.paths.reports_dir), list(cfg.data.labels)
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    metrics, errors = {}, []
    for file in sorted(Path(cfg.paths.models_dir).glob("*/predictions.csv")):
        name, table = file.parent.name, pd.read_csv(file)
        true, predicted = table["label"], table["predicted"]
        unseen, wrong = table[~table["in_train"]], table[true != predicted]
        f1 = f1_score(true, predicted, labels=labels, average=None)
        metrics[name] = {
            "accuracy": accuracy_score(true, predicted),
            "f1_macro": f1_score(true, predicted, average="macro"),
            "accuracy_unseen": accuracy_score(unseen["label"], unseen["predicted"]),
            "errors": len(wrong),
            "f1": dict(zip(labels, f1.tolist(), strict=True)),
        }
        errors.append(wrong.assign(model=name))
        plot_confusion(true, predicted, labels, name, figures / f"confusion_{name}.png")
        table[["label", "predicted"]].to_csv(reports / f"predictions_{name}.csv", index=False)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    errors = pd.concat(errors).sort_values(["id", "model"])
    raw = pd.read_csv(cfg.paths.raw_data)[cfg.data.text_column]
    errors["text"] = raw[errors["id"]].str[: cfg.evaluation.max_error_snippet].to_numpy()
    columns = ["id", "model", "label", "predicted", "confidence", "text"]
    errors[columns].to_csv(reports / "errors.csv", index=False)

    train = pd.read_csv(Path(cfg.paths.processed_dir, "train.csv"))
    plot_wordclouds(
        train, cfg.evaluation.wordcloud_max_words, cfg.seed, figures / "wordclouds.png"
    )


if __name__ == "__main__":
    main()
