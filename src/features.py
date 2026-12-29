import logging
from pathlib import Path

import hydra
import joblib
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg):
    processed, out = Path(cfg.paths.processed_dir), Path(cfg.paths.features_dir)
    params = dict(cfg.features)
    ngrams = params.pop("ngram_min"), params.pop("ngram_max")
    vectorizer = TfidfVectorizer(ngram_range=ngrams, **params)
    x_train = vectorizer.fit_transform(pd.read_csv(processed / "train.csv")["text"])
    x_test = vectorizer.transform(pd.read_csv(processed / "test.csv")["text"])

    out.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out / "train.npz", x_train)
    sp.save_npz(out / "test.npz", x_test)
    joblib.dump(vectorizer, out / "vectorizer.joblib")
    log.info("TF-IDF: train %s, test %s", x_train.shape, x_test.shape)


if __name__ == "__main__":
    main()
