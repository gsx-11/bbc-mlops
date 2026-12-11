"""Stage `lstm`: train and evaluate the BiLSTM classifier (model=lstm), log to MLflow."""
from pathlib import Path

import hydra
import joblib
import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.layers import (
    LSTM,
    Bidirectional,
    Dense,
    Dropout,
    Embedding,
    Input,
    SpatialDropout1D,
)
from keras.models import Sequential
from omegaconf import DictConfig

from src.preprocessing import WordIndexer
from src.reporting import evaluate_and_log


def build_model(m: DictConfig, n_classes: int) -> Sequential:
    model = Sequential(
        [
            Input(shape=(m.max_text_len,)),
            Embedding(m.vocabulary_size, m.emb_dim),
            SpatialDropout1D(m.spatial_dropout),
            Bidirectional(LSTM(m.lstm_units, dropout=m.lstm_dropout,
                               recurrent_dropout=m.lstm_dropout)),
            Dropout(m.dropout),
            Dense(m.dense_units, activation="relu"),
            Dropout(m.dropout),
            Dense(n_classes, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["acc"])
    return model


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    m = cfg.model
    if "emb_dim" not in m:
        raise ValueError("train_lstm needs the LSTM config: run with model=lstm")
    tf.keras.utils.set_random_seed(cfg.seed)

    proc = Path(cfg.data.processed_dir)
    train = pd.read_csv(proc / "train.csv", keep_default_na=False)
    test = pd.read_csv(proc / "test.csv", keep_default_na=False)
    classes = list(cfg.data.classes)
    to_idx = {c: i for i, c in enumerate(classes)}

    tokenizer = WordIndexer(m.vocabulary_size).fit(train["clean"])

    def encode(texts: pd.Series) -> np.ndarray:
        return tokenizer.transform(list(texts), maxlen=m.max_text_len)

    x_train, x_test = encode(train["clean"]), encode(test["clean"])
    y_train = train["category"].map(to_idx).to_numpy()
    y_test = test["category"].map(to_idx).to_numpy()

    model = build_model(m, len(classes))
    history = model.fit(
        x_train, y_train,
        epochs=m.epochs, batch_size=m.batch_size, validation_split=m.val_split,
        callbacks=[
            EarlyStopping(monitor="val_acc", mode="max", patience=m.early_stopping_patience,
                          restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=5, min_delta=1e-4,
                              verbose=1),
        ],
    )

    out = Path(cfg.paths.models_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "lstm.keras")
    joblib.dump(tokenizer, out / "lstm_tokenizer.joblib")

    y_pred = model.predict(x_test).argmax(axis=1)
    labels = lambda ids: [classes[i] for i in ids]  # noqa: E731

    def log_history() -> None:
        for epoch, (a, va, lo, vlo) in enumerate(zip(
            history.history["acc"], history.history["val_acc"],
            history.history["loss"], history.history["val_loss"],
        )):
            mlflow.log_metrics({"train_acc": a, "val_acc": va, "train_loss": lo,
                                "val_loss": vlo}, step=epoch)

    evaluate_and_log(
        cfg, "lstm", labels(y_test), labels(y_pred),
        log_model=lambda: mlflow.log_artifact(str(out / "lstm.keras")),
        extra=log_history,
    )


if __name__ == "__main__":
    main()
