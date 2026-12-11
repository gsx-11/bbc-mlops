"""Stage `wordclouds`: one word cloud per category from the cleaned training texts."""
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig
from wordcloud import WordCloud


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    train = pd.read_csv(Path(cfg.data.processed_dir) / "train.csv", keep_default_na=False)
    out = Path(cfg.paths.plots_dir)
    out.mkdir(parents=True, exist_ok=True)
    for category, texts in train.groupby("category")["clean"]:
        cloud = WordCloud(width=800, height=400, background_color="white", random_state=cfg.seed)
        cloud.generate(" ".join(texts)).to_file(str(out / f"wordcloud_{category}.png"))
    print(f"wordclouds: {train['category'].nunique()} images -> {out}")


if __name__ == "__main__":
    main()
