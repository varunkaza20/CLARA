"""Download (if absent) and summarise the 18 public datasets.

usage: python 00_prepare_data.py
writes 2_data/raw/<nn>_<package>_<item>.csv and 2_data/dataset_summary.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claralib import data, paths

if __name__ == "__main__":
    df = data.summary()
    out = paths.ROOT / "2_data" / "dataset_summary.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
