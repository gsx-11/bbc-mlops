"""Create data v2 from v1: drop rows whose text is an exact duplicate (keep the first)."""
import sys
from pathlib import Path

import pandas as pd

path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/bbc-text.csv")
df = pd.read_csv(path)
out = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
out.to_csv(path, index=False)
print(f"{path}: {len(df)} -> {len(out)} rows ({len(df) - len(out)} duplicates removed)")
