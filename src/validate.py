import json
import sys
from pathlib import Path

import hydra
import pandas as pd
import pandera.pandas as pa


def validate(df, text, label, labels):
    not_empty = pa.Check(lambda s: s.str.strip() != "", error="empty text")
    schema = pa.DataFrameSchema(
        {text: pa.Column(str, not_empty), label: pa.Column(str, pa.Check.isin(labels))}
    )
    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as error:
        cases = error.failure_cases[["column", "check", "failure_case", "index"]]
        return cases.astype(str).to_dict("records")
    return []


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg):
    df = pd.read_csv(cfg.paths.raw_data)
    failures = validate(df, cfg.data.text_column, cfg.data.label_column, list(cfg.data.labels))
    report = {"rows": len(df), "failures": failures}
    Path(cfg.paths.reports_dir, "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if failures:
        sys.exit(f"{len(failures)} invalid values, see validation.json")


if __name__ == "__main__":
    main()
