"""Stage `train`: fit the model selected with `model=<name>` on the TF-IDF features."""
from pathlib import Path

import hydra
import joblib
import pandas as pd
import scipy.sparse as sp
from hydra.utils import instantiate
from omegaconf import DictConfig

from src.utils import model_name


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    name = model_name()
    if "_target_" not in cfg.model:
        raise NotImplementedError(f"model {name!r} has no sklearn _target_ (LSTM comes later)")

    x_train = sp.load_npz(Path(cfg.data.features_dir) / "X_train.npz")
    y_train = pd.read_csv(Path(cfg.data.processed_dir) / "train.csv", keep_default_na=False)[
        "category"
    ]

    model = instantiate(cfg.model)
    model.fit(x_train, y_train)

    out = Path(cfg.paths.models_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / f"{name}.joblib")
    print(f"train: {name} fitted on {x_train.shape[0]} rows -> {out / f'{name}.joblib'}")


if __name__ == "__main__":
    main()
