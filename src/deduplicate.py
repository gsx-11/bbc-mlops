"""Data v3: drop repeated articles. Run once by hand, then `dvc add`."""

import logging

import hydra
import pandas as pd

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg):
    df = pd.read_csv(cfg.paths.raw_data)
    key = df[cfg.data.text_column].str.replace(r"\W+", " ", regex=True).str.strip()
    conflicts = (df.groupby(key)[cfg.data.label_column].nunique() > 1).sum()
    kept = df[~key.duplicated()]
    kept.to_csv(cfg.paths.raw_data, index=False)
    log.info("%d rows -> %d rows, %d label conflicts", len(df), len(kept), conflicts)


if __name__ == "__main__":
    main()
