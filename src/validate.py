"""Stage `validate`: Pandera schema check on the raw data. Fails the pipeline on any violation."""
import json
import sys
from pathlib import Path

import hydra
import pandas as pd
import pandera.pandas as pa
from omegaconf import DictConfig


def build_schema(classes: list[str]) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "text": pa.Column(
                str,
                checks=pa.Check(lambda s: s.str.strip().str.len() > 0, error="empty text"),
                nullable=False,
            ),
            "category": pa.Column(str, checks=pa.Check.isin(classes), nullable=False),
        },
        strict=False,
    )


def validate(df: pd.DataFrame, classes: list[str]) -> dict:
    """Return a report dict: status 'passed' or 'failed' with the failure cases."""
    try:
        build_schema(classes).validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        cases = err.failure_cases.astype(str).head(50).to_dict(orient="records")
        return {"status": "failed", "n_rows": len(df), "n_failures": len(err.failure_cases),
                "failures": cases}
    return {"status": "passed", "n_rows": len(df), "n_failures": 0, "failures": []}


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    df = pd.read_csv(cfg.data.raw_path)
    report = validate(df, list(cfg.data.classes))
    out = Path("reports/validation.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"validate: {report['status']} ({report['n_rows']} rows, "
          f"{report['n_failures']} failures) -> {out}")
    if report["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
