"""Stage `prepare`: clean the raw articles and split them into train and test."""
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split

from src.preprocessing import build_stopwords, clean_text


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    df = pd.read_csv(cfg.data.raw_path, encoding="utf-8")
    df["text"] = df["text"].fillna("")

    stop = build_stopwords(list(cfg.preprocess.keep_stopwords))
    df["clean"] = df["text"].map(
        lambda t: clean_text(t, cfg.preprocess.method, stop, cfg.preprocess.min_token_len)
    )

    train, test = train_test_split(
        df[["clean", "category"]], test_size=cfg.data.test_size, random_state=cfg.seed
    )
    out = Path(cfg.data.processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    print(f"prepare: {len(train)} train / {len(test)} test rows -> {out}")


if __name__ == "__main__":
    main()
