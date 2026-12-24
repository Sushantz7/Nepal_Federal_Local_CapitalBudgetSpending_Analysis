from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression

CLEAN_DIR = Path("data/cleaned")
RESULTS_DIR = Path("data/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def make_ad_label(start_year: int) -> str:
    """Turn 2023 into '2023/24' for clean chart labels."""
    return f"{int(start_year)}/{str(int(start_year) + 1)[-2:]}"


def add_anomaly_flags(
    df: pd.DataFrame, value_col: str, z_threshold: float = 1.5
) -> pd.DataFrame:
    """Flag unusually high or low values using Z-score and IQR fences."""
    out = df.copy()
    vals = pd.to_numeric(out[value_col], errors="coerce")
    valid = vals.dropna()

    out["Series_Mean"] = float("nan")
    out["Z_Score"] = float("nan")
    out["Z_Flag"] = False
    out["IQR_Flag"] = False
    out["Is_Anomaly"] = False
    out["Anomaly_Reason"] = "Normal"

    if len(valid) < 4:
        return out

    mean = float(valid.mean())
    std = float(valid.std(ddof=1))
    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = q3 - q1

    out["Series_Mean"] = round(mean, 2)

    if std > 0:
        z = (vals - mean) / std
        out["Z_Score"] = z.round(2)
        out["Z_Flag"] = (z.abs() >= z_threshold).fillna(False)

    if iqr > 0:
        low_fence = q1 - 1.5 * iqr
        high_fence = q3 + 1.5 * iqr
        out["IQR_Flag"] = ((vals < low_fence) | (vals > high_fence)).fillna(False)

    out["Is_Anomaly"] = out["Z_Flag"] | out["IQR_Flag"]
    high_mask = out["Is_Anomaly"] & (vals > mean)
    low_mask = out["Is_Anomaly"] & (vals < mean)
    out.loc[high_mask, "Anomaly_Reason"] = "Unusually High"
    out.loc[low_mask, "Anomaly_Reason"] = "Unusually Low"
    return out


def forecast_linear(
    df: pd.DataFrame,
    year_col: str,
    value_col: str,
    steps_ahead: int = 2,
    clip_pct: bool = False,
) -> tuple[pd.DataFrame, dict | None]:
    """Fit a simple scikit-learn LinearRegression trend line and project ahead."""
    clean = df[[year_col, value_col]].copy()
    clean[year_col] = pd.to_numeric(clean[year_col], errors="coerce")
    clean[value_col] = pd.to_numeric(clean[value_col], errors="coerce")
    clean = clean.dropna()

    if clean.empty:
        return pd.DataFrame(), None

    yearly = (
        clean.groupby(year_col, as_index=False)[value_col]
        .mean()
        .sort_values(year_col)
        .reset_index(drop=True)
    )

    if len(yearly) < 3:
        return pd.DataFrame(), None

    X_train = yearly[[year_col]].astype(float)
    y_train = yearly[value_col].astype(float)

    model = LinearRegression()
    model.fit(X_train, y_train)

    last_year = int(yearly[year_col].max())
    future_years = list(range(last_year + 1, last_year + 1 + steps_ahead))
    all_years = sorted(set(yearly[year_col].astype(int).tolist() + future_years))

    X_all = pd.DataFrame({year_col: [float(y) for y in all_years]})
    preds = pd.Series(model.predict(X_all), dtype=float)
    if clip_pct:
        preds = preds.clip(lower=0.0, upper=100.0)

    pred_df = pd.DataFrame(
        {
            "Start_Year_AD": all_years,
            "AD_Year": [make_ad_label(y) for y in all_years],
            "Predicted_Value": preds.round(2),
            "Is_Forecast": [y > last_year for y in all_years],
        }
    )

    merged = pred_df.merge(
        yearly.rename(columns={value_col: "Actual_Value"}),
        left_on="Start_Year_AD",
        right_on=year_col,
        how="left",
    )
    if year_col != "Start_Year_AD" and year_col in merged.columns:
        merged = merged.drop(columns=[year_col])

    metrics = {
        "Years_Used": len(yearly),
        "Last_Actual_Year": make_ad_label(last_year),
        "Slope_Per_Year": round(float(model.coef_[0]), 2),
        "R2_Score": round(float(model.score(X_train, y_train)), 3),
        "Next_Year_Forecast": float(
            merged.loc[merged["Is_Forecast"], "Predicted_Value"].iloc[0]
        ),
    }
    return merged, metrics


def analyze_federal_expenditure(metrics_log: list[dict]) -> None:
    path = CLEAN_DIR / "federal_expenditure.csv"
    if not path.exists():
        print("[SKIP] federal_expenditure.csv not found in data/cleaned/")
        return

    df = pd.read_csv(path)
    if "Unit" not in df.columns or "Measure" not in df.columns:
        print("[SKIP] federal_expenditure.csv missing Unit/Measure columns.")
        return

    # Focus on budget execution % (e.g., Capital Actual_To_Budget_Percent)
    pct_mask = (df["Unit"] == "Percent") & (
        df["Measure"].isin(["Actual_To_Budget_Percent", "Budget_Execution_Percent"])
    )
    pct_df = df.loc[pct_mask].copy()
    if pct_df.empty:
        print(
            "[INFO] No budget execution percent rows found in federal_expenditure.csv"
        )
        return

    pct_df["Value"] = pd.to_numeric(pct_df["Value"], errors="coerce")
    pct_df = pct_df.dropna(subset=["Start_Year_AD", "Value"])

    # Deduplicate if both measure names exist for the same year/item
    pct_df = pct_df.drop_duplicates(subset=["Start_Year_AD", "Item"], keep="first")

    anom_parts = []
    fcst_parts = []
    for item, group in pct_df.groupby("Item"):
        g = group.sort_values("Start_Year_AD").reset_index(drop=True)
        g_anom = add_anomaly_flags(g, "Value", z_threshold=1.5)
        anom_parts.append(g_anom)

        fcst, m = forecast_linear(
            g, "Start_Year_AD", "Value", steps_ahead=2, clip_pct=True
        )
        if not fcst.empty and m is not None:
            fcst["Item"] = item
            fcst["Metric"] = "Execution_Percent"
            fcst_parts.append(fcst)
            metrics_log.append(
                {
                    "Dataset": "Federal Expenditure",
                    "Series": f"{item} Execution %",
                    **m,
                }
            )

    anom_df = pd.concat(anom_parts, ignore_index=True)
    anom_df.to_csv(RESULTS_DIR / "federal_anomalies.csv", index=False)

    if fcst_parts:
        fcst_df = pd.concat(fcst_parts, ignore_index=True)
        fcst_df.to_csv(RESULTS_DIR / "federal_forecasts.csv", index=False)

    flagged = anom_df.loc[
        anom_df["Is_Anomaly"], ["BS_Year", "AD_Year", "Item", "Value", "Anomaly_Reason"]
    ]
    print(f"\n[Federal Expenditure] Flagged {len(flagged)} unusual year(s):")
    if not flagged.empty:
        print(flagged.to_string(index=False))


def analyze_trade_summary(metrics_log: list[dict]) -> None:
    path = CLEAN_DIR / "trade_summary.csv"
    if not path.exists():
        print("[SKIP] trade_summary.csv not found in data/cleaned/")
        return

    df = pd.read_csv(path)
    value_col = "Value_NPR_Million" if "Value_NPR_Million" in df.columns else "Value"
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=["Start_Year_AD", value_col])

    # Normalize label spacing/case (handles 'Customs_Revenue' or 'Customs Revenue')
    label_map = {
        "imports": "Imports",
        "exports": "Exports",
        "customs revenue": "Customs Revenue",
        "total trade": "Total Trade",
        "trade balance": "Trade Balance",
    }
    norm = (
        df["Measure"]
        .astype(str)
        .str.replace("_", " ", regex=False)
        .str.strip()
        .str.lower()
    )
    df["Series"] = norm.map(label_map).fillna(df["Measure"].astype(str))

    anom_parts = []
    fcst_parts = []
    for series_name, group in df.groupby("Series"):
        g = group.sort_values("Start_Year_AD").reset_index(drop=True)
        g_anom = add_anomaly_flags(g, value_col, z_threshold=1.5)
        anom_parts.append(g_anom)

        fcst, m = forecast_linear(g, "Start_Year_AD", value_col, steps_ahead=2)
        if not fcst.empty and m is not None:
            fcst["Series"] = series_name
            fcst_parts.append(fcst)
            metrics_log.append(
                {
                    "Dataset": "Customs Trade Summary",
                    "Series": f"{series_name} (NPR Million)",
                    **m,
                }
            )

    anom_df = pd.concat(anom_parts, ignore_index=True)
    anom_df.to_csv(RESULTS_DIR / "trade_summary_anomalies.csv", index=False)

    if fcst_parts:
        fcst_df = pd.concat(fcst_parts, ignore_index=True)
        fcst_df.to_csv(RESULTS_DIR / "trade_summary_forecasts.csv", index=False)

    flagged = anom_df.loc[
        anom_df["Is_Anomaly"],
        ["BS_Year", "AD_Year", "Series", value_col, "Anomaly_Reason"],
    ]
    print(f"\n[Trade Summary] Flagged {len(flagged)} unusual year(s):")
    if not flagged.empty:
        print(flagged.head(10).to_string(index=False))


def analyze_trade_by_commodity() -> None:
    path = CLEAN_DIR / "trade_by_commodity.csv"
    if not path.exists():
        print("[SKIP] trade_by_commodity.csv not found in data/cleaned/")
        return

    # Keep HS codes as text so leading zeros are preserved
    df = pd.read_csv(
        path,
        dtype={"HS_Code": str, "HS_Chapter": str},
        low_memory=False,
    )
    if "Is_Revenue_Only_Year" in df.columns:
        rev_only = df["Is_Revenue_Only_Year"].astype(str).str.lower() == "true"
        df = df.loc[~rev_only].copy()

    val_col = "Value_NPR_Million" if "Value_NPR_Million" in df.columns else "Value"
    trade_df = df.loc[df["Measure"] == "Trade_Value"].copy()
    trade_df[val_col] = pd.to_numeric(trade_df[val_col], errors="coerce")
    trade_df = trade_df.dropna(subset=["Start_Year_AD", "HS_Code", val_col])

    # Aggregate cleanly per commodity / flow / year
    grouped = (
        trade_df.groupby(
            [
                "Start_Year_AD",
                "BS_Year",
                "AD_Year",
                "Flow",
                "HS_Chapter",
                "HS_Code",
                "Commodity",
            ],
            as_index=False,
        )[val_col]
        .sum()
        .rename(columns={val_col: "Trade_Value_NPR_M"})
    )

    # 1. Save Top 15 commodities per year & flow for the dashboard
    top_df = (
        grouped.sort_values(
            ["Start_Year_AD", "Flow", "Trade_Value_NPR_M"],
            ascending=[True, True, False],
        )
        .groupby(["Start_Year_AD", "Flow"], as_index=False)
        .head(15)
        .reset_index(drop=True)
    )
    top_df.to_csv(RESULTS_DIR / "commodity_top_by_year.csv", index=False)

    # 2. Detect unusual commodity jumps/drops between consecutive available years
    grouped = grouped.sort_values(["HS_Code", "Flow", "Start_Year_AD"]).reset_index(
        drop=True
    )
    grouped["Prev_BS_Year"] = grouped.groupby(["HS_Code", "Flow"])["BS_Year"].shift(1)
    grouped["Prev_Value_NPR_M"] = grouped.groupby(["HS_Code", "Flow"])[
        "Trade_Value_NPR_M"
    ].shift(1)

    # Focus on meaningful items (>= NPR 50 Million in both periods) to skip tiny-item noise
    comp = grouped.dropna(subset=["Prev_Value_NPR_M"]).copy()
    comp = comp.loc[
        (comp["Prev_Value_NPR_M"] >= 50.0) & (comp["Trade_Value_NPR_M"] >= 50.0)
    ].copy()
    comp["Abs_Change_NPR_M"] = (
        comp["Trade_Value_NPR_M"] - comp["Prev_Value_NPR_M"]
    ).round(2)
    comp["Pct_Change"] = (
        (comp["Abs_Change_NPR_M"] / comp["Prev_Value_NPR_M"]) * 100.0
    ).round(1)

    anom_parts = []
    for flow, group in comp.groupby("Flow"):
        g_anom = add_anomaly_flags(group, "Pct_Change", z_threshold=2.0)
        anom_parts.append(g_anom)

    if anom_parts:
        all_comp = pd.concat(anom_parts, ignore_index=True)
        flagged = (
            all_comp.loc[all_comp["Is_Anomaly"]]
            .sort_values("Abs_Change_NPR_M", key=lambda s: s.abs(), ascending=False)
            .reset_index(drop=True)
        )
        flagged.to_csv(RESULTS_DIR / "commodity_anomalies.csv", index=False)
        print(
            f"\n[Trade By Commodity] Compared {len(comp):,} major commodity-period pairs "
            f"and flagged {len(flagged):,} unusual jumps/drops."
        )
        if not flagged.empty:
            cols = [
                "BS_Year",
                "Prev_BS_Year",
                "Flow",
                "HS_Code",
                "Commodity",
                "Pct_Change",
                "Anomaly_Reason",
            ]
            print(flagged[cols].head(5).to_string(index=False))
    else:
        print("\n[Trade By Commodity] Not enough multi-year pairs to compare.")


def analyze_customs_offices() -> None:
    path = CLEAN_DIR / "trade_by_customs_office.csv"
    if not path.exists():
        print("[SKIP] trade_by_customs_office.csv not found in data/cleaned/")
        return

    df = pd.read_csv(path)
    office_cols = [c for c in df.columns if "office" in c.lower()]
    if not office_cols:
        print(
            f"[SKIP] No office column detected in trade_by_customs_office.csv: {list(df.columns)}"
        )
        return

    office_col = office_cols[0]
    val_col = "Value_NPR_Million" if "Value_NPR_Million" in df.columns else "Value"
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")

    measure_col = "Measure" if "Measure" in df.columns else "Flow"
    if measure_col not in df.columns:
        print("[SKIP] No Measure/Flow column found in trade_by_customs_office.csv")
        return

    summary = (
        df.groupby(["BS_Year", "AD_Year", office_col, measure_col], as_index=False)[
            val_col
        ]
        .sum()
        .rename(
            columns={
                office_col: "Customs_Office",
                measure_col: "Measure",
                val_col: "Value_NPR_M",
            }
        )
        .sort_values(["BS_Year", "Value_NPR_M"], ascending=[False, False])
        .reset_index(drop=True)
    )
    summary.to_csv(RESULTS_DIR / "customs_office_summary.csv", index=False)
    print(
        f"\n[Customs Offices] Saved {len(summary)} summary rows across border offices."
    )


def analyze_local_gov(metrics_log: list[dict]) -> None:
    path = CLEAN_DIR / "local_gov.csv"
    if not path.exists():
        print("[SKIP] local_gov.csv not found in data/cleaned/")
        return

    df = pd.read_csv(path)
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df = df.dropna(subset=["Start_Year_AD", "Value"])

    group_cols = [c for c in ["Item", "Measure", "Source_Group"] if c in df.columns]
    if not group_cols:
        print(f"[SKIP] Unexpected columns in local_gov.csv: {list(df.columns)}")
        return

    summary = (
        df.groupby(
            ["Start_Year_AD", "BS_Year", "AD_Year"] + group_cols, as_index=False
        )["Value"]
        .sum()
        .sort_values(["Start_Year_AD"] + group_cols)
        .reset_index(drop=True)
    )
    summary.to_csv(RESULTS_DIR / "local_gov_summary.csv", index=False)

    anom_parts = []
    fcst_parts = []
    for keys, group in summary.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        label = " | ".join(str(k) for k in keys)

        g_anom = add_anomaly_flags(group, "Value", z_threshold=1.5)
        anom_parts.append(g_anom)

        fcst, m = forecast_linear(group, "Start_Year_AD", "Value", steps_ahead=2)
        if not fcst.empty and m is not None:
            fcst["Series"] = label
            fcst_parts.append(fcst)
            metrics_log.append(
                {
                    "Dataset": "Local Government",
                    "Series": f"{label} (NPR Million)",
                    **m,
                }
            )

    if anom_parts:
        anom_df = pd.concat(anom_parts, ignore_index=True)
        anom_df.to_csv(RESULTS_DIR / "local_gov_anomalies.csv", index=False)
        print(
            f"\n[Local Gov] Saved {len(anom_df)} rows ({int(anom_df['Is_Anomaly'].sum())} flagged anomalies)."
        )

    if fcst_parts:
        fcst_df = pd.concat(fcst_parts, ignore_index=True)
        fcst_df.to_csv(RESULTS_DIR / "local_gov_forecasts.csv", index=False)


def main() -> None:
    metrics_log: list[dict] = []

    analyze_federal_expenditure(metrics_log)
    analyze_trade_summary(metrics_log)
    analyze_trade_by_commodity()
    analyze_customs_offices()
    analyze_local_gov(metrics_log)

    if metrics_log:
        metrics_df = pd.DataFrame(metrics_log)
        metrics_df.to_csv(RESULTS_DIR / "model_metrics.csv", index=False)
        print("\n=== MODEL FORECAST SUMMARY (Linear Regression) ===")
        print(metrics_df.to_string(index=False))

    print(f"\nAll analysis tables saved to: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
