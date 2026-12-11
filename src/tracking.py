"""MLflow setup (with a local fallback) and Git/DVC provenance tags."""
import subprocess
from pathlib import Path

import mlflow
import requests
import yaml
from omegaconf import DictConfig, OmegaConf


def _reachable(uri: str) -> bool:
    if not uri.startswith("http"):
        return True
    try:
        return requests.get(uri.rstrip("/") + "/health", timeout=2).ok
    except requests.RequestException:
        return False


def setup_mlflow(cfg: DictConfig) -> str:
    """Use the MLflow server if reachable, else the local file store. Returns the URI used."""
    uri = cfg.mlflow.tracking_uri
    if not _reachable(uri):
        uri = cfg.mlflow.fallback_uri
        print(f"mlflow: server unreachable, falling back to {uri}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    return uri


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def provenance(raw_dvc: str = "data/raw/bbc-text.csv.dvc") -> dict[str, str]:
    """Tags tying a run to the exact code (Git commit) and input data (DVC md5)."""
    data_hash = yaml.safe_load(Path(raw_dvc).read_text())["outs"][0]["md5"]
    # dirty = uncommitted changes to code or config (DVC outputs are expected to change)
    dirty = bool(_git("status", "--porcelain", "--", "src", "conf", "dvc.yaml"))
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": str(dirty).lower(),
        "data_hash": data_hash,
    }


def flatten_cfg(cfg: DictConfig) -> dict[str, str]:
    """Resolved Hydra config as flat `a.b.c -> value` params (tracking section excluded)."""
    raw = OmegaConf.to_container(cfg, resolve=True)
    raw.pop("mlflow", None)
    flat: dict[str, str] = {}

    def walk(prefix: str, node: object) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                walk(f"{prefix}.{key}" if prefix else str(key), val)
        else:
            flat[prefix] = str(node)

    walk("", raw)
    return flat
