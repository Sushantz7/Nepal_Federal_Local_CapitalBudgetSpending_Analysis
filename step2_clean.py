from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/cleaned")
CLEAN_DIR.mkdir(parents=True, exist_ok=True)


def strip_text(df: pd.DataFrame) -> pd.DataFrame:
    """Remove extra leading/trailing spaces from column names and text cells."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].str.strip()
    return df


def to_number(series: pd.Series) -> pd.Series:
    """Convert text numbers (including ones with commas) into real numbers."""
    return pd.to_numeric(series.str.replace(",", "", regex=False), errors="coerce")


def add_start_year(df: pd.DataFrame) -> pd.DataFrame:
    """Add numeric Start_Year_AD (e.g., '2022/23' -> 2022) for sorting and forecasting."""
    df = df.copy()
    if "AD_Year" in df.columns:
        year_text = df["AD_Year"].astype(str).str.extract(r"(\d{4})")[0]
        df["Start_Year_AD"] = pd.to_numeric(year_text, errors="coerce").astype("Int64")
    return df


def drop_actual_synonym_dupes(
    df: pd.DataFrame, key_cols: list[str]
) -> tuple[pd.DataFrame, int]:
    """Drop duplicate rows where 'Actual' and 'Actual_Expenditure' hold the exact same value."""
    if "Measure" not in df.columns or "Value" not in df.columns:
        return df, 0
    if not all(c in df.columns for c in key_cols):
        return df, 0

    is_synonym = df["Measure"].isin(["Actual", "Actual_Expenditure"])
    synonym_rows = df.loc[is_synonym].copy()
    other_rows = df.loc[~is_synonym].copy()

    if synonym_rows.empty:
        return df, 0

    # Keep 'Actual_Expenditure' over 'Actual' when all keys + Value match
    synonym_rows["_priority"] = synonym_rows["Measure"].map(
        {"Actual_Expenditure": 0, "Actual": 1}
    )
    synonym_rows = synonym_rows.sort_values("_priority")
    deduped = synonym_rows.drop_duplicates(subset=key_cols + ["Value"], keep="first")
    removed = len(synonym_rows) - len(deduped)
    deduped = deduped.drop(columns=["_priority"])

    return pd.concat([deduped, other_rows], ignore_index=True), removed


def clean_file(filename: str) -> dict | None:
    path = RAW_DIR / filename
    if not path.exists():
        print(f"[SKIP] Missing file: {path}")
        return None

    # Read everything as text first so 8-digit HS codes keep leading zeros
    df = pd.read_csv(path, dtype=str, low_memory=False)
    rows_before = len(df)
    missing_before = int(df.isna().sum().sum())

    # 1. Strip extra whitespace
    df = strip_text(df)

    # 2. Convert Value to numeric before checking duplicates (catches '123.0' vs '123.00')
    if "Value" in df.columns:
        df["Value"] = to_number(df["Value"])

    # 3. Drop exact duplicate rows
    before_exact = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    exact_dupes = before_exact - len(df)

    # 4. File-specific cleaning
    label_dupes = 0
    notes = []

    if filename == "trade_by_commodity.csv":
        if "HS_Code" in df.columns:
            is_digits = df["HS_Code"].str.isdigit().eq(True)
            df.loc[is_digits, "HS_Code"] = df.loc[is_digits, "HS_Code"].str.zfill(8)
            df["HS_Chapter"] = df["HS_Code"].str[:2]

        money_measures = {"Trade_Value", "Customs_Duty", "Total_Import_Revenue"}
        if "Measure" in df.columns and "Value" in df.columns:
            is_money = df["Measure"].isin(money_measures)
            df["Value_NPR_Million"] = float("nan")
            df.loc[is_money, "Value_NPR_Million"] = df.loc[is_money, "Value"] / 1000.0
            notes.append("HS codes kept as 8-digit text; NPR Thousand -> Million")

        if "BS_Year" in df.columns:
            df["Is_Revenue_Only_Year"] = df["BS_Year"] == "2070/71"
            notes.append("Flagged FY 2070/71 (revenue-only year)")

    elif filename == "trade_summary.csv":
        if "Value" in df.columns:
            df["Value_NPR_Million"] = df["Value"] / 1000.0
            notes.append("NPR Thousand -> Million")

    elif filename == "trade_by_customs_office.csv":
        if "Value" in df.columns:
            df["Value_NPR_Million"] = df["Value"] / 1000.0
            notes.append("NPR Thousand -> Million")
        office_cols = [c for c in df.columns if "office" in c.lower()]
        if office_cols:
            notes.append(f"Detected office column: {office_cols[0]}")

    elif filename == "local_gov.csv":
        df, label_dupes = drop_actual_synonym_dupes(
            df, ["AD_Year", "BS_Year", "Item", "Source_Group"]
        )
        notes.append("Already NPR Million; checked Actual synonym dupes")

    elif filename == "federal_expenditure.csv":
        df, label_dupes = drop_actual_synonym_dupes(
            df, ["AD_Year", "BS_Year", "Item", "Unit"]
        )
        notes.append("Preserved Unit split; checked Actual synonym dupes")

    # 5. Add numeric Start_Year_AD for trend lines and clean sorting
    df = add_start_year(df)

    # 6. Save cleaned file
    out_path = CLEAN_DIR / filename
    df.to_csv(out_path, index=False)

    return {
        "File": filename,
        "Rows_Before": rows_before,
        "Exact_Dupes_Removed": exact_dupes,
        "Label_Dupes_Removed": label_dupes,
        "Rows_After": len(df),
        "Missing_Cells_Raw": missing_before,
        "Notes": "; ".join(notes),
    }


def main() -> None:
    target_files = [
        "trade_by_commodity.csv",
        "trade_by_customs_office.csv",
        "trade_summary.csv",
        "local_gov.csv",
        "federal_expenditure.csv",
    ]

    report_rows = []
    for name in target_files:
        result = clean_file(name)
        if result is not None:
            report_rows.append(result)

    if not report_rows:
        print("No matching CSV files found in data/raw/. Check your filenames from Step 1!")
        return

    report_df = pd.DataFrame(report_rows)
    report_df.to_csv(CLEAN_DIR / "cleaning_report.csv", index=False)

    print("\n=== CLEANING REPORT ===")
    cols = [
        "File",
        "Rows_Before",
        "Exact_Dupes_Removed",
        "Label_Dupes_Removed",
        "Rows_After",
        "Missing_Cells_Raw",
    ]
    print(report_df[cols].to_string(index=False))
    print(f"\nSaved cleaned CSVs + cleaning_report.csv to: {CLEAN_DIR.resolve()}")


if __name__ == "__main__":
    main()