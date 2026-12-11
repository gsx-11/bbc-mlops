"""Stage `features`: TF-IDF features fitted on the train split only."""
from pathlib import Path

import hydra
import joblib
import pandas as pd
import scipy.sparse as sp
from omegaconf import DictConfig
from sklearn.feature_extraction.text import TfidfVectorizer


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    proc = Path(cfg.data.processed_dir)
    train = pd.read_csv(proc / "train.csv", keep_default_na=False)
    test = pd.read_csv(proc / "test.csv", keep_default_na=False)

    vectorizer = TfidfVectorizer(
        ngram_range=tuple(cfg.features.ngram_range),
        sublinear_tf=cfg.features.sublinear_tf,
        norm=cfg.features.norm,
    )
    x_train = vectorizer.fit_transform(train["clean"])
    x_test = vectorizer.transform(test["clean"])

    out = Path(cfg.data.features_dir)
    out.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out / "X_train.npz", x_train)
    sp.save_npz(out / "X_test.npz", x_test)
    joblib.dump(vectorizer, out / "vectorizer.joblib")
    print(f"features: train {x_train.shape}, test {x_test.shape}")


if __name__ == "__main__":
    main()
