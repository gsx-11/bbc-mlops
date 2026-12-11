import json
import logging
import sys
from pathlib import Path

import hydra

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg):
    metrics = json.loads(Path(cfg.paths.reports_dir, "metrics.json").read_text())
    best = max(metrics, key=lambda name: metrics[name]["accuracy"])
    accuracy, threshold = metrics[best]["accuracy"], cfg.evaluation.min_accuracy
    log.info("best model %s, accuracy %.4f, threshold %.2f", best, accuracy, threshold)
    if accuracy < threshold:
        sys.exit("quality gate failed")


if __name__ == "__main__":
    main()
