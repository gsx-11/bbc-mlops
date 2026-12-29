import hashlib
import logging
import os
import socket
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import mlflow
import yaml

log = logging.getLogger(__name__)

# dvc.lock and reports/ change during a run, so they are not listed
SOURCES = ("src", "conf", "dvc.yaml", "data", "pyproject.toml", "uv.lock")


def git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def git_patch():
    return git("diff", "HEAD", "--", *SOURCES)


def is_reachable(uri, timeout):
    url = urlparse(uri)
    if url.scheme not in ("http", "https"):
        return True
    port = url.port or (443 if url.scheme == "https" else 80)
    try:
        socket.create_connection((url.hostname, port), timeout).close()
        return True
    except OSError:
        return False


def setup(cfg):
    uri = cfg["tracking_uri"]
    if not is_reachable(uri, cfg["connect_timeout"]):
        log.warning("MLflow server %s not reachable, using %s", uri, cfg["fallback_uri"])
        uri = cfg["fallback_uri"]
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg["experiment"])
    return uri


def lineage_tags(raw_data, train_file):
    pointer = yaml.safe_load(Path(f"{raw_data}.dvc").read_text())
    return {
        "git_commit": git("rev-parse", "HEAD").strip() or "no-git",
        "git_dirty": str(bool(git_patch())).lower(),
        "data_md5": pointer["outs"][0]["md5"],
        "train_md5": hashlib.md5(Path(train_file).read_bytes()).hexdigest(),
        "launched_by": "dvc" if os.environ.get("DVC_ROOT") else "hydra",
        "dvc_exp": os.environ.get("DVC_EXP_NAME", ""),
    }
