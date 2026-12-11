from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml
from hydra import compose, initialize_config_dir

import tracking
from lstm import LSTMClassifier, build_vocab, encode
from prepare import build_cleaner
from validate import validate

ROOT = Path(__file__).parents[1]
BASE = {
    "lowercase": True, "letters_only": True, "min_token_length": 2,
    "remove_stopwords": False, "keep_words": [], "normalization": "none",
}


def test_cleaner():
    assert build_cleaner(BASE)("The £35bn plan, a 2nd TRY!") == "the bn plan nd try"
    assert build_cleaner({**BASE, "normalization": "stem"})("running elections") == "run elect"


@pytest.mark.parametrize("model", ["logreg", "naive_bayes", "lstm"])
def test_model_config_composes(model):
    with initialize_config_dir(str(ROOT / "conf"), version_base=None):
        assert compose("config", overrides=[f"model={model}"]).model.name == model


def test_every_model_file_has_a_train_stage():
    train = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]["train"]
    assert set(train["foreach"]) == {p.stem for p in (ROOT / "conf/model").glob("*.yaml")}
    assert {"conf/model/${key}.yaml": None} in train["do"]["params"]


def test_vocab_and_unknown_words():
    vocab = build_vocab(["b a a", "c b"], size=4)
    assert vocab == {"a": 2, "b": 3}
    assert encode(["a z b"], vocab, max_len=2)[0].tolist() == [2, 1]


def test_lstm_output_shape():
    cfg = {"embedding_dim": 4, "hidden_dim": 3, "dropout": 0.0}
    out = LSTMClassifier(10, 5, cfg)(torch.tensor([[2, 3, 0], [4, 5, 6]]), torch.tensor([2, 3]))
    assert out.shape == (2, 5)


def test_mlflow_fallback(tmp_path):
    fallback = f"sqlite:///{tmp_path}/mlflow.db"
    cfg = {"tracking_uri": "http://localhost:9", "fallback_uri": fallback,
           "connect_timeout": 0.5, "experiment": "test"}
    assert tracking.setup(cfg) == fallback


def test_validation_finds_bad_rows():
    df = pd.DataFrame(
        {"text": ["match", "stars", " ", None], "category": ["sport", "x", "tech", "tech"]}
    )
    failures = validate(df, "text", "category", ["sport", "tech"])
    assert {f["index"] for f in failures} == {"1", "2", "3"}
    assert validate(df[:1], "text", "category", ["sport", "tech"]) == []
