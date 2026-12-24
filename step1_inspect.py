from pathlib import Path
import pandas as pd

raw_dir = Path("data/raw")
csv_files = sorted(raw_dir.glob("*.csv"))

if not csv_files:
    print("No CSV files found in data/raw/! Check your folder name.")
else:
    for path in csv_files:
        print("=" * 70)
        print(f"FILE: {path.name}")
        # Read everything as text first so HS codes keep leading zeros!
        df = pd.read_csv(path, dtype=str, low_memory=False)
        print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
        print(f"Columns: {list(df.columns)}")
        print(f"Exact duplicate rows: {df.duplicated().sum():,}")
        print("Missing values per column:")
        print(df.isna().sum().to_dict())
        print("\nFirst 3 rows:")
        print(df.head(3).to_string(index=False))
        print()