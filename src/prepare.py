import json
import logging
import re
from functools import lru_cache
from pathlib import Path

import hydra
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)


def build_cleaner(cfg):
    normalize = {
        "none": str,
        "lemma": lru_cache(None)(WordNetLemmatizer().lemmatize),
        "stem": lru_cache(None)(SnowballStemmer("english").stem),
    }[cfg["normalization"]]
    pattern = re.compile(r"[a-zA-Z]+" if cfg["letters_only"] else r"[a-zA-Z0-9]+")
    stop = set()
    if cfg["remove_stopwords"]:
        stop = set(stopwords.words("english")) - set(cfg["keep_words"])
    lowercase, min_length = cfg["lowercase"], cfg["min_token_length"]

    def clean(text):
        tokens = pattern.findall(text.lower() if lowercase else text)
        return " ".join(normalize(t) for t in tokens if t not in stop and len(t) >= min_length)

    return clean


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg):
    nltk.data.path = [cfg.paths.nltk_data]  # DVC copy only
    raw = pd.read_csv(cfg.paths.raw_data)
    text, label = raw[cfg.data.text_column], raw[cfg.data.label_column]
    df = pd.DataFrame(
        {"id": raw.index, "label": label, "text": text.map(build_cleaner(cfg.preprocessing))}
    )
    train, test = train_test_split(
        df,
        test_size=cfg.data.test_size,
        random_state=cfg.seed,
        stratify=label if cfg.data.stratify else None,
    )
    test = test.assign(in_train=text[test["id"]].isin(text[train["id"]]).to_numpy())

    out = Path(cfg.paths.processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    stats = {
        "rows": len(df),
        "train_rows": len(train),
        "test_rows": len(test),
        "test_rows_also_in_train": int(test["in_train"].sum()),
        "mean_tokens": round(float(df["text"].str.split().str.len().mean()), 2),
    }
    Path(cfg.paths.reports_dir, "data_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    log.info("%s", stats)


if __name__ == "__main__":
    main()
