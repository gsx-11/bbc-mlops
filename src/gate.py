"""Stage `gate`: fail the pipeline if the best test accuracy is under the threshold."""
import json
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    accuracies = {
        p.stem: json.loads(p.read_text())["accuracy"]
        for p in sorted(Path(cfg.paths.metrics_dir).glob("*.json"))
    }
    best_name, best = max(accuracies.items(), key=lambda kv: kv[1])
    passed = best >= cfg.gate.min_accuracy
    report = {"passed": passed, "best_model": best_name, "best_accuracy": best,
              "threshold": cfg.gate.min_accuracy, "accuracies": accuracies}
    out = Path("reports/gate.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"gate: best {best_name} {best:.4f} vs threshold {cfg.gate.min_accuracy} -> "
          f"{'PASS' if passed else 'FAIL'}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
