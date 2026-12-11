from pathlib import Path

import yaml
from omegaconf import OmegaConf

from src.tracking import _reachable, flatten_cfg, provenance

ROOT = Path(__file__).resolve().parent.parent


def test_flatten_cfg_nested_and_excludes_mlflow():
    cfg = OmegaConf.create({"a": {"b": 1, "c": [1, 2]}, "mlflow": {"uri": "x"}})
    flat = flatten_cfg(cfg)
    assert flat == {"a.b": "1", "a.c": "[1, 2]"}


def test_provenance_data_hash_matches_dvc_file(monkeypatch):
    monkeypatch.chdir(ROOT)
    tags = provenance()
    expected = yaml.safe_load((ROOT / "data/raw/bbc-text.csv.dvc").read_text())["outs"][0]["md5"]
    assert tags["data_hash"] == expected
    assert set(tags) == {"git_commit", "git_branch", "git_dirty", "data_hash"}
    assert len(tags["git_commit"]) == 40


def test_unreachable_server_detected():
    assert _reachable("http://localhost:5999") is False
    assert _reachable("sqlite:///mlflow.db") is True
