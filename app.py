from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
CLEAN_DIR = BASE_DIR / "data" / "cleaned"
RESULTS_DIR = BASE_DIR / "data" / "results"

st.set_page_config(
    page_title="Nepal Customs & Public Budget Analytics",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Data Loading & Formatting Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_csv(file_path: str, dtype_map: dict | None = None) -> pd.DataFrame:
    """Safely read a CSV file; return an empty DataFrame if missing."""
    path = Path(file_path)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, dtype=dtype_map, low_memory=False)
    if "Start_Year_AD" in df.columns:
        df["Start_Year_AD"] = pd.to_numeric(df["Start_Year_AD"], errors="coerce")
    return df


def to_bool(series: pd.Series) -> pd.Series:
    """Convert CSV boolean/text values reliably to True/False."""
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def fmt_npr(value: float | int | None, is_analyst: bool = False) -> str:
    """Format NPR Million either precisely (Analyst) or simply (Layman)."""
    if value is None or pd.isna(value):
        return "N/A"
    v = float(value)
    if is_analyst:
        return f"NPR {v:,.1f}M"
    sign = "-" if v < 0 else ""
    av = abs(v)
    if av >= 1_000_000:
        return f"{sign}NPR {av / 1_000_000:,.2f}T"
    if av >= 1_000:
        return f"{sign}NPR {av / 1_000:,.2f}B"
    return f"{sign}NPR {av:,.1f}M"


def short_label(text: str, max_len: int = 38) -> str:
    s = str(text)
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def get_exact_metric(
    metrics_df: pd.DataFrame, dataset_name: str, series_name: str
) -> pd.Series | None:
    """Look up an exact Linear Regression summary row from model_metrics.csv."""
    if metrics_df.empty or not {"Dataset", "Series"}.issubset(metrics_df.columns):
        return None
    row = metrics_df.loc[
        (metrics_df["Dataset"] == dataset_name)
        & (metrics_df["Series"].astype(str) == series_name)
    ]
    return row.iloc[0] if not row.empty else None


def show_plain_or_analyst_note(
    metric_row: pd.Series | None,
    unit_kind: str,
    is_analyst: bool,
    label: str = "This number",
) -> None:
    """Show either a plain-English takeaway or technical regression metrics."""
    if metric_row is None:
        return
    years_used = int(metric_row["Years_Used"])
    last_yr = metric_row["Last_Actual_Year"]
    slope = float(metric_row["Slope_Per_Year"])
    r2 = float(metric_row["R2_Score"])
    next_est = float(metric_row["Next_Year_Forecast"])

    if is_analyst:
        est_text = f"{next_est:,.2f}%" if unit_kind == "percent" else fmt_npr(next_est, True)
        slope_text = f"{slope:+,.2f} pp/yr" if unit_kind == "percent" else f"{slope:+,.2f}M/yr"
        st.caption(
            f"**Linear Regression Summary:** {years_used} annual points (latest: **{last_yr}**) · "
            f"Slope: **{slope_text}** · Next-year projection: **{est_text}** · **$R^2$ = {r2:.3f}**"
        )
    else:
        direction = "rising" if slope > 0 else ("falling" if slope < 0 else "flat")
        if abs(slope) < (0.3 if unit_kind == "percent" else 5.0):
            direction = "roughly steady"
        est_text = f"{next_est:,.1f}%" if unit_kind == "percent" else fmt_npr(next_est, False)
        step_text = (
            f"about {abs(slope):,.1f} percentage points a year"
            if unit_kind == "percent"
            else f"about {fmt_npr(abs(slope), False)} a year"
        )
        trend_phrase = (
            "staying roughly flat"
            if direction == "roughly steady"
            else f"{direction} by {step_text}"
        )
        confidence = (
            "a fairly consistent line"
            if r2 >= 0.7
            else ("a moderate trend with ups and downs" if r2 >= 0.35 else "bumpy year to year — treat the estimate loosely")
        )
        st.info(
            f"**In plain English:** Over the past **{years_used} years**, {label} has been "
            f"**{trend_phrase}**. If that broad pattern continues, next year could be around "
            f"**{est_text}**. The history is {confidence}."
        )


def build_trend_figure(
    fcst_df: pd.DataFrame,
    anom_df: pd.DataFrame,
    anom_value_col: str,
    title: str,
    y_label: str,
    as_percent: bool = False,
    is_analyst: bool = False,
) -> go.Figure:
    """Plot Actual values (always, even for 1-2 yrs), Trend/Forecast, and Anomalies."""
    fig = go.Figure()

    # Build chronological x-axis labels from numeric Start_Year_AD
    year_frames = []
    for frame in (anom_df, fcst_df):
        if not frame.empty and {"Start_Year_AD", "AD_Year"}.issubset(frame.columns):
            year_frames.append(frame[["Start_Year_AD", "AD_Year"]].dropna())

    ordered_years: list[str] = []
    if year_frames:
        all_y = pd.concat(year_frames, ignore_index=True)
        all_y["Start_Year_AD"] = pd.to_numeric(all_y["Start_Year_AD"], errors="coerce")
        all_y = (
            all_y.dropna()
            .drop_duplicates(subset=["Start_Year_AD"])
            .sort_values("Start_Year_AD")
        )
        ordered_years = all_y["AD_Year"].astype(str).tolist()

    suffix = "%" if as_percent else ""
    actual_vals_list: list[float] = []

    # 1. Actual values — ALWAYS drawn from anom_df so 1-2 year series never look blank
    if not anom_df.empty and anom_value_col in anom_df.columns:
        actuals = anom_df.copy()
        actuals[anom_value_col] = pd.to_numeric(actuals[anom_value_col], errors="coerce")
        actuals = actuals.dropna(subset=[anom_value_col]).sort_values("Start_Year_AD")
        if not actuals.empty:
            actual_vals_list = actuals[anom_value_col].tolist()
            fig.add_trace(
                go.Scatter(
                    x=actuals["AD_Year"].astype(str),
                    y=actuals[anom_value_col],
                    mode="lines+markers" if len(actuals) > 1 else "markers",
                    name="Actual" if is_analyst else "What Actually Happened",
                    line=dict(color="#3b82f6", width=3),
                    marker=dict(size=9),
                    hovertemplate=f"Actual: %{{y:,.2f}}{suffix}<extra></extra>",
                )
            )

    # 2. Linear Regression trend + 2-year forecast
    if not fcst_df.empty and "Predicted_Value" in fcst_df.columns:
        fcst_sorted = fcst_df.dropna(subset=["Predicted_Value"]).sort_values("Start_Year_AD")
        if not fcst_sorted.empty:
            fig.add_trace(
                go.Scatter(
                    x=fcst_sorted["AD_Year"].astype(str),
                    y=fcst_sorted["Predicted_Value"],
                    mode="lines+markers",
                    name="Linear Trend / Forecast" if is_analyst else "Simple Trend Estimate",
                    line=dict(color="#f59e0b", width=2.2, dash="dash"),
                    marker=dict(size=6),
                    hovertemplate=f"Estimate: %{{y:,.2f}}{suffix}<extra></extra>",
                )
            )

    # 3. Flagged unusual years (anomalies)
    if (
        not anom_df.empty
        and "Is_Anomaly" in anom_df.columns
        and anom_value_col in anom_df.columns
    ):
        flagged = anom_df.loc[to_bool(anom_df["Is_Anomaly"])].sort_values("Start_Year_AD")
        if not flagged.empty:
            reasons = (
                flagged["Anomaly_Reason"]
                if "Anomaly_Reason" in flagged.columns
                else ["Unusual"] * len(flagged)
            )
            fig.add_trace(
                go.Scatter(
                    x=flagged["AD_Year"].astype(str),
                    y=flagged[anom_value_col],
                    mode="markers",
                    name="Anomaly (Z / IQR)" if is_analyst else "Unusual Year",
                    marker=dict(
                        color="#ef4444",
                        size=13,
                        symbol="diamond",
                        line=dict(color="white", width=1.2),
                    ),
                    customdata=reasons,
                    hovertemplate=f"Flagged: %{{y:,.2f}}{suffix} (%{{customdata}})<extra></extra>",
                )
            )

    yaxis_cfg: dict = dict(title=y_label)
    if actual_vals_list and min(actual_vals_list) >= 0:
        yaxis_cfg["rangemode"] = "tozero"

    fig.update_layout(
        title=title,
        xaxis=dict(
            title="Fiscal Year (AD)",
            categoryorder="array" if ordered_years else "trace",
            categoryarray=ordered_years if ordered_years else None,
        ),
        yaxis=yaxis_cfg,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=75, b=40),
        height=430,
    )
    return fig


def latest_series_value(
    df: pd.DataFrame, filter_col: str, filter_val: str, val_col: str
) -> tuple[float | None, str]:
    """Grab the latest year's value and BS_Year label for KPI cards."""
    if df.empty or not {filter_col, val_col}.issubset(df.columns):
        return None, ""
    sub = df.loc[df[filter_col] == filter_val].sort_values("Start_Year_AD")
    if sub.empty:
        return None, ""
    last = sub.iloc[-1]
    val = pd.to_numeric(last[val_col], errors="coerce")
    return (None if pd.isna(val) else float(val)), str(last.get("BS_Year", ""))


# ---------------------------------------------------------------------------
# Load Cleaned & Analyzed Tables
# ---------------------------------------------------------------------------
cleaning_report = load_csv(str(CLEAN_DIR / "cleaning_report.csv"))
model_metrics = load_csv(str(RESULTS_DIR / "model_metrics.csv"))

ts_anom = load_csv(str(RESULTS_DIR / "trade_summary_anomalies.csv"))
ts_fcst = load_csv(str(RESULTS_DIR / "trade_summary_forecasts.csv"))
comm_top = load_csv(
    str(RESULTS_DIR / "commodity_top_by_year.csv"),
    dtype_map={"HS_Code": str, "HS_Chapter": str},
)
comm_anom = load_csv(
    str(RESULTS_DIR / "commodity_anomalies.csv"),
    dtype_map={"HS_Code": str, "HS_Chapter": str},
)
office_sum = load_csv(str(RESULTS_DIR / "customs_office_summary.csv"))

fed_anom = load_csv(str(RESULTS_DIR / "federal_anomalies.csv"))
fed_fcst = load_csv(str(RESULTS_DIR / "federal_forecasts.csv"))

lg_anom = load_csv(str(RESULTS_DIR / "local_gov_anomalies.csv"))
lg_fcst = load_csv(str(RESULTS_DIR / "local_gov_forecasts.csv"))

ts_val_col = "Value_NPR_Million" if "Value_NPR_Million" in ts_anom.columns else "Value"


# ---------------------------------------------------------------------------
# Sidebar — Audience Mode & Quick Context
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Audience Mode")
    view_mode = st.radio(
        "Choose how technical you want this dashboard:",
        ["Plain-English (General Public)", "Analyst (Technical)"],
        index=0,
        help="Switch anytime — both views use the exact same cleaned data.",
    )
    is_analyst = view_mode.startswith("Analyst")

    st.divider()
    st.subheader("About This Project")
    st.write(
        "Turns Nepal's public **Department of Customs** trade data and **government "
        "budget reports** into readable charts, simple forecasts, and unusual-year alerts."
    )

    if not cleaning_report.empty:
        total_raw = int(cleaning_report["Rows_Before"].sum())
        total_dupes = int(
            cleaning_report["Exact_Dupes_Removed"].sum()
            + cleaning_report["Label_Dupes_Removed"].sum()
        )
        st.metric("Records Processed", f"{total_raw:,}")
        st.metric("Duplicates Cleaned", f"{total_dupes:,}")

    st.divider()
    if is_analyst:
        st.markdown(
            "**Stack & Methods**\n"
            "- ETL: Python + Pandas\n"
            "- Forecast: `LinearRegression` (scikit-learn)\n"
            "- Anomalies: Z-score & IQR fences\n"
            "- UI: Streamlit + Plotly"
        )
    else:
        st.markdown(
            "**Quick Color Key**\n"
            "- 🔵 **Blue:** Real historical numbers\n"
            "- 🟠 **Orange dashed:** Simple trend guess\n"
            "- 🔴 **Red diamond:** Unusually high or low year"
        )
    st.caption("Sources: Department of Customs & FCGO via Open Data Nepal.")


# ---------------------------------------------------------------------------
# Page Header & Tabs
# ---------------------------------------------------------------------------
st.title("Nepal Customs & Public Budget Analytics")
if is_analyst:
    st.write(
        "Analyst View · Trade/customs revenue, federal execution %, consolidated local "
        "finances, linear trend diagnostics, Z-score/IQR flags, and CSV exports."
    )
else:
    st.write(
        "Plain-English View · See where Nepal's import money comes from, how much of the "
        "government budget actually gets spent, and which years stood out as unusual."
    )

tab_home, tab_customs, tab_fed, tab_local, tab_about = st.tabs(
    [
        "At a Glance",
        "Customs & Trade",
        "Federal Spending",
        "Local Government",
        "How It Works",
    ]
)


# ===========================================================================
# TAB 1: AT A GLANCE (GREAT FOR LAYMEN + 30-SECOND DEMO INTRO)
# ===========================================================================
with tab_home:
    imp_val, imp_yr = latest_series_value(ts_anom, "Series", "Imports", ts_val_col)
    exp_val, exp_yr = latest_series_value(ts_anom, "Series", "Exports", ts_val_col)
    rev_val, rev_yr = latest_series_value(ts_anom, "Series", "Customs Revenue", ts_val_col)
    cap_val, cap_yr = latest_series_value(fed_anom, "Item", "Capital", "Value")

    h1, h2, h3, h4 = st.columns(4)
    h1.metric(
        f"Latest Imports ({imp_yr or 'N/A'})",
        fmt_npr(imp_val, is_analyst),
        help="Total goods imported into Nepal in the latest year available in the dataset.",
    )
    h2.metric(
        f"Latest Exports ({exp_yr or 'N/A'})",
        fmt_npr(exp_val, is_analyst),
        help="Total goods exported from Nepal in the latest year available in the dataset.",
    )
    h3.metric(
        f"Customs Revenue ({rev_yr or 'N/A'})",
        fmt_npr(rev_val, is_analyst),
        help="Revenue collected at border customs offices.",
    )
    h4.metric(
        f"Development Budget Spent ({cap_yr or 'N/A'})",
        f"{cap_val:.1f}%" if cap_val is not None else "N/A",
        help="Share of Nepal's planned Capital (development) budget that was actually spent.",
    )

    st.divider()
    st.subheader("Key Takeaways at a Glance")

    takeaways: list[str] = []
    if imp_val is not None and exp_val is not None and exp_val > 0:
        ratio = imp_val / exp_val
        takeaways.append(
            f"**Trade gap:** In FY **{imp_yr} BS**, Nepal imported **{ratio:,.1f}×** as much "
            f"as it exported ({fmt_npr(imp_val, is_analyst)} in imports vs. "
            f"{fmt_npr(exp_val, is_analyst)} in exports)."
        )
    if cap_val is not None:
        takeaways.append(
            f"**Development spending gap:** In FY **{cap_yr} BS**, Nepal spent roughly "
            f"**{cap_val:.1f} rupees out of every 100 rupees** planned for Capital (roads, "
            f"bridges, infrastructure) projects."
        )
    if not fed_anom.empty and "Is_Anomaly" in fed_anom.columns:
        cap_flags = fed_anom.loc[
            (fed_anom["Item"] == "Capital") & to_bool(fed_anom["Is_Anomaly"])
        ].sort_values("Start_Year_AD")
        if not cap_flags.empty:
            yr_list = ", ".join(
                f"FY {r['BS_Year']} ({r['Value']:.1f}%)" for _, r in cap_flags.iterrows()
            )
            takeaways.append(
                f"**Unusual development-spending year(s):** Our automatic check flagged **{yr_list}**."
            )
    if not comm_anom.empty:
        takeaways.append(
            f"**Customs Big Data scan:** Out of tens of thousands of commodity records, "
            f"**{len(comm_anom):,}** major product changes stood out as unusually big jumps or drops."
        )

    if takeaways:
        for line in takeaways:
            st.markdown(f"- {line}")
    else:
        st.info(
            "No processed results found yet. Make sure `data/results/*.csv` files exist "
            "next to `app.py` (run `step2_clean.py` and `step3_analyze.py`)."
        )

    st.divider()
    c_guide1, c_guide2, c_guide3 = st.columns(3)
    c_guide1.markdown(
        "**1. Customs & Trade**\n\n"
        "Explore Nepal's imports, exports, customs revenue, top traded goods, "
        "and busiest border offices."
    )
    c_guide2.markdown(
        "**2. Federal Spending**\n\n"
        "See how much of Nepal's national budget actually gets spent — and which "
        "years dropped or spiked sharply."
    )
    c_guide3.markdown(
        "**3. Local Government**\n\n"
        "Track national local-government revenues, grants, and spending trends "
        "where multi-year data is available."
    )

    if not is_analyst:
        st.caption(
            "Want technical statistics (`Z-Score`, `R²`, `HS_Code`, model tables, CSV downloads)? "
            "Switch **Audience Mode** to **Analyst (Technical)** in the left sidebar."
        )


# ===========================================================================
# TAB 2: CUSTOMS & TRADE
# ===========================================================================
with tab_customs:
    if ts_anom.empty and comm_top.empty and office_sum.empty:
        st.info(
            "No Customs result tables found yet. Run `step2_clean.py` and `step3_analyze.py`."
        )
    else:
        imp_val, imp_yr = latest_series_value(ts_anom, "Series", "Imports", ts_val_col)
        exp_val, exp_yr = latest_series_value(ts_anom, "Series", "Exports", ts_val_col)
        rev_val, rev_yr = latest_series_value(ts_anom, "Series", "Customs Revenue", ts_val_col)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"Latest Imports ({imp_yr or 'N/A'})", fmt_npr(imp_val, is_analyst))
        k2.metric(f"Latest Exports ({exp_yr or 'N/A'})", fmt_npr(exp_val, is_analyst))
        k3.metric(f"Customs Revenue ({rev_yr or 'N/A'})", fmt_npr(rev_val, is_analyst))
        k4.metric("Unusual Product Changes", f"{len(comm_anom):,}")

        st.divider()

        if not ts_anom.empty:
            series_options = sorted(ts_anom["Series"].dropna().unique().tolist())
            default_idx = (
                series_options.index("Customs Revenue")
                if "Customs Revenue" in series_options
                else 0
            )
            selected_series = st.selectbox(
                "Pick a trade measure to view",
                series_options,
                index=default_idx,
            )

            s_anom = ts_anom.loc[ts_anom["Series"] == selected_series]
            s_fcst = (
                ts_fcst.loc[ts_fcst["Series"] == selected_series]
                if not ts_fcst.empty
                else pd.DataFrame()
            )
            fig_ts = build_trend_figure(
                s_fcst,
                s_anom,
                ts_val_col,
                f"Nepal {selected_series} — History, Trend & Unusual Years",
                "NPR Million",
                is_analyst=is_analyst,
            )
            st.plotly_chart(fig_ts, width="stretch")

            m_row = get_exact_metric(
                model_metrics, "Customs Trade Summary", f"{selected_series} (NPR Million)"
            )
            show_plain_or_analyst_note(
                m_row, "money", is_analyst, label=f"Nepal's {selected_series.lower()}"
            )

            if is_analyst and not s_anom.empty:
                with st.expander("View yearly trade numbers & anomaly flags"):
                    a_cols = [
                        c
                        for c in [
                            "BS_Year",
                            "AD_Year",
                            ts_val_col,
                            "Series_Mean",
                            "Z_Score",
                            "Z_Flag",
                            "IQR_Flag",
                            "Anomaly_Reason",
                        ]
                        if c in s_anom.columns
                    ]
                    st.dataframe(s_anom[a_cols], hide_index=True, width="stretch")
                    st.download_button(
                        f"Download {selected_series} CSV",
                        data=s_anom[a_cols].to_csv(index=False).encode("utf-8"),
                        file_name=f"trade_{selected_series.lower().replace(' ', '_')}.csv",
                        mime="text/csv",
                    )

        st.divider()
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("Top 15 Traded Goods")
            if comm_top.empty:
                st.info("Top commodities table not found.")
            else:
                flows = sorted(comm_top["Flow"].dropna().unique().tolist())
                c_flow = st.selectbox("Imports or Exports?", flows, key="top_flow")
                f_sub = comm_top.loc[comm_top["Flow"] == c_flow]
                bs_years = sorted(f_sub["BS_Year"].dropna().unique().tolist(), reverse=True)
                c_year = st.selectbox("Fiscal Year (BS)", bs_years, key="top_year")

                top_view = (
                    f_sub.loc[f_sub["BS_Year"] == c_year]
                    .sort_values("Trade_Value_NPR_M", ascending=True)
                    .copy()
                )
                top_view["Short_Name"] = top_view["Commodity"].apply(short_label)
                hover_cols: dict = {
                    "Commodity": True,
                    "Trade_Value_NPR_M": ":,.2f",
                    "Short_Name": False,
                }
                if is_analyst:
                    hover_cols["HS_Code"] = True
                    hover_cols["HS_Chapter"] = True

                fig_top = px.bar(
                    top_view,
                    x="Trade_Value_NPR_M",
                    y="Short_Name",
                    orientation="h",
                    labels={"Trade_Value_NPR_M": "NPR Million", "Short_Name": ""},
                    title=f"Top {c_flow} Goods — FY {c_year} BS",
                    hover_data=hover_cols,
                    color_discrete_sequence=["#3b82f6"],
                )
                fig_top.update_layout(height=450, margin=dict(l=10, r=20, t=50, b=30))
                st.plotly_chart(fig_top, width="stretch")

        with col_right:
            st.subheader("Busiest Border Customs Offices")
            if office_sum.empty:
                st.info("Customs office summary table not found.")
            else:
                o_years = sorted(office_sum["BS_Year"].dropna().unique().tolist(), reverse=True)
                o_year = st.selectbox("Fiscal Year (BS)", o_years, key="off_year")
                o_sub = office_sum.loc[office_sum["BS_Year"] == o_year]
                o_measures = sorted(o_sub["Measure"].dropna().unique().tolist())
                o_meas = st.selectbox("Measure", o_measures, key="off_meas")

                off_view = (
                    o_sub.loc[o_sub["Measure"] == o_meas]
                    .sort_values("Value_NPR_M", ascending=False)
                    .head(15)
                    .sort_values("Value_NPR_M", ascending=True)
                )
                fig_off = px.bar(
                    off_view,
                    x="Value_NPR_M",
                    y="Customs_Office",
                    orientation="h",
                    labels={"Value_NPR_M": "NPR Million", "Customs_Office": ""},
                    title=f"{o_meas} by Border Office — FY {o_year} BS",
                    hover_data={"Value_NPR_M": ":,.2f"},
                    color_discrete_sequence=["#f59e0b"],
                )
                fig_off.update_layout(height=450, margin=dict(l=10, r=20, t=50, b=30))
                st.plotly_chart(fig_off, width="stretch")

        st.divider()
        st.subheader("Unusual Jumps & Drops in Major Traded Goods")
        if is_analyst:
            st.caption(
                "Major commodities (≥ NPR 50M in both compared periods) where YoY % change "
                "triggered |Z-score| ≥ 2.0 or IQR fences. FY 2070/71 BS excluded (revenue-only year)."
            )
        else:
            st.caption(
                "Big-ticket items (at least NPR 50 Million in both years) whose value jumped "
                "or fell much faster than usual. You can search any product like *oil*, *rice*, or *vehicle*."
            )

        if comm_anom.empty:
            st.info("No flagged commodity changes found.")
        else:
            f1, f2 = st.columns([1, 2])
            with f1:
                anom_flows = ["All"] + sorted(comm_anom["Flow"].dropna().unique().tolist())
                sel_aflow = st.selectbox("Filter by Flow", anom_flows, key="anom_flow")
            with f2:
                prompt_lbl = (
                    "Search by Product Name or HS Code"
                    if is_analyst
                    else "Search for a product (e.g. rice, petrol, car)"
                )
                search_q = st.text_input(prompt_lbl, "")

            view = comm_anom.copy()
            if sel_aflow != "All":
                view = view.loc[view["Flow"] == sel_aflow]
            if search_q.strip():
                q = search_q.strip().lower()
                mask = view["Commodity"].astype(str).str.lower().str.contains(q, na=False)
                if "HS_Code" in view.columns:
                    mask = mask | view["HS_Code"].astype(str).str.lower().str.contains(q, na=False)
                view = view.loc[mask]

            if view.empty:
                st.info("No flagged products matched that filter or search.")
            elif is_analyst:
                cols = [
                    c
                    for c in [
                        "BS_Year",
                        "Prev_BS_Year",
                        "Flow",
                        "HS_Code",
                        "Commodity",
                        "Prev_Value_NPR_M",
                        "Trade_Value_NPR_M",
                        "Abs_Change_NPR_M",
                        "Pct_Change",
                        "Z_Score",
                        "Z_Flag",
                        "IQR_Flag",
                        "Anomaly_Reason",
                    ]
                    if c in view.columns
                ]
                st.dataframe(view[cols].head(250), hide_index=True, width="stretch")
                st.download_button(
                    "Download Flagged Commodities CSV",
                    data=view[cols].to_csv(index=False).encode("utf-8"),
                    file_name="flagged_commodity_anomalies.csv",
                    mime="text/csv",
                )
            else:
                cols = [
                    c
                    for c in [
                        "BS_Year",
                        "Prev_BS_Year",
                        "Flow",
                        "Commodity",
                        "Prev_Value_NPR_M",
                        "Trade_Value_NPR_M",
                        "Pct_Change",
                        "Anomaly_Reason",
                    ]
                    if c in view.columns
                ]
                friendly = view[cols].head(100).rename(
                    columns={
                        "BS_Year": "Year (BS)",
                        "Prev_BS_Year": "Compared To",
                        "Flow": "Type",
                        "Commodity": "Product",
                        "Prev_Value_NPR_M": "Earlier Value (NPR M)",
                        "Trade_Value_NPR_M": "New Value (NPR M)",
                        "Pct_Change": "Change (%)",
                        "Anomaly_Reason": "Status",
                    }
                )
                st.dataframe(friendly, hide_index=True, width="stretch")


# ===========================================================================
# TAB 3: FEDERAL SPENDING
# ===========================================================================
with tab_fed:
    if fed_anom.empty:
        st.info(
            "No federal spending results found yet. Make sure `federal_expenditure.csv` "
            "was processed by `step2_clean.py` and `step3_analyze.py`."
        )
    else:
        items = sorted(fed_anom["Item"].dropna().unique().tolist())
        default_item = items.index("Capital") if "Capital" in items else 0
        sel_item = st.selectbox(
            "Choose a national budget category",
            items,
            index=default_item,
            help="Capital = development (roads, infrastructure). Recurrent = salaries & daily operations.",
        )

        f_anom = fed_anom.loc[fed_anom["Item"] == sel_item].sort_values("Start_Year_AD")
        f_fcst = (
            fed_fcst.loc[fed_fcst["Item"] == sel_item].sort_values("Start_Year_AD")
            if not fed_fcst.empty
            else pd.DataFrame()
        )

        latest_pct = f_anom["Value"].iloc[-1] if not f_anom.empty else None
        latest_bs = (
            str(f_anom["BS_Year"].iloc[-1])
            if "BS_Year" in f_anom.columns and not f_anom.empty
            else ""
        )
        avg_pct = f_anom["Value"].mean() if not f_anom.empty else None
        n_flagged = (
            int(to_bool(f_anom["Is_Anomaly"]).sum())
            if "Is_Anomaly" in f_anom.columns
            else 0
        )
        next_est = (
            float(f_fcst.loc[to_bool(f_fcst["Is_Forecast"]), "Predicted_Value"].iloc[0])
            if not f_fcst.empty and to_bool(f_fcst["Is_Forecast"]).any()
            else None
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            f"Latest Spent ({latest_bs})",
            f"{latest_pct:.1f}%" if pd.notna(latest_pct) else "N/A",
        )
        c2.metric("Historical Average", f"{avg_pct:.1f}%" if pd.notna(avg_pct) else "N/A")
        c3.metric("Next-Year Estimate", f"{next_est:.1f}%" if pd.notna(next_est) else "N/A")
        c4.metric("Unusual Years", f"{n_flagged}")

        if not is_analyst and pd.notna(latest_pct):
            leftover = max(0.0, 100.0 - float(latest_pct))
            st.caption(
                f"Think of it like a household budget: out of every **NPR 100** planned for "
                f"**{sel_item}** in FY **{latest_bs} BS**, Nepal spent about **NPR {latest_pct:.1f}** "
                f"and left about **NPR {leftover:.1f}** unspent."
            )

        fig_fed = build_trend_figure(
            f_fcst,
            f_anom,
            "Value",
            f"Nepal Federal {sel_item} Budget Spent (%) — Actual vs. Trend",
            "Share of Planned Budget Spent (%)",
            as_percent=True,
            is_analyst=is_analyst,
        )
        st.plotly_chart(fig_fed, width="stretch")

        m_row = get_exact_metric(
            model_metrics, "Federal Expenditure", f"{sel_item} Execution %"
        )
        show_plain_or_analyst_note(
            m_row,
            "percent",
            is_analyst,
            label=f"federal {sel_item.lower()} budget execution",
        )

        st.subheader("Unusual Spending Years Caught Automatically")
        flagged_fed = f_anom.loc[to_bool(f_anom["Is_Anomaly"])]
        if flagged_fed.empty:
            st.success(f"No unusually high or low years were flagged for {sel_item}.")
        else:
            if is_analyst:
                fed_cols = [
                    c
                    for c in [
                        "BS_Year",
                        "AD_Year",
                        "Item",
                        "Value",
                        "Series_Mean",
                        "Z_Score",
                        "Z_Flag",
                        "IQR_Flag",
                        "Anomaly_Reason",
                    ]
                    if c in flagged_fed.columns
                ]
                st.dataframe(flagged_fed[fed_cols], hide_index=True, width="stretch")
            else:
                fed_cols = [
                    c
                    for c in ["BS_Year", "AD_Year", "Value", "Series_Mean", "Anomaly_Reason"]
                    if c in flagged_fed.columns
                ]
                friendly_fed = flagged_fed[fed_cols].rename(
                    columns={
                        "BS_Year": "Year (BS)",
                        "AD_Year": "Year (AD)",
                        "Value": "Spent (%)",
                        "Series_Mean": "Typical Average (%)",
                        "Anomaly_Reason": "Why Flagged",
                    }
                )
                st.dataframe(friendly_fed, hide_index=True, width="stretch")

        if is_analyst:
            with st.expander("View full federal series & export CSV"):
                full_cols = [
                    c
                    for c in [
                        "BS_Year",
                        "AD_Year",
                        "Item",
                        "Value",
                        "Series_Mean",
                        "Z_Score",
                        "Anomaly_Reason",
                    ]
                    if c in f_anom.columns
                ]
                st.dataframe(f_anom[full_cols], hide_index=True, width="stretch")
                st.download_button(
                    f"Download Federal {sel_item} CSV",
                    data=f_anom[full_cols].to_csv(index=False).encode("utf-8"),
                    file_name=f"federal_{sel_item.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )


# ===========================================================================
# TAB 4: LOCAL GOVERNMENT (FIXES BLANK CHART & DEFAULTS TO MULTI-YEAR SERIES)
# ===========================================================================
with tab_local:
    if lg_anom.empty:
        st.info(
            "No local government results found yet. Make sure `local_gov.csv` was processed "
            "by `step2_clean.py` and `step3_analyze.py`."
        )
    else:
        group_cols = [c for c in ["Item", "Measure", "Source_Group"] if c in lg_anom.columns]
        lg_view = lg_anom.copy()
        lg_view["Series"] = lg_view[group_cols].astype(str).agg(" | ".join, axis=1)

        # Pick the series with the most distinct years by default (avoids 1-year blank screens)
        year_counts = lg_view.groupby("Series")["Start_Year_AD"].nunique()
        lg_options = sorted(year_counts.index.tolist())
        best_series = year_counts.sort_values(ascending=False).index[0]

        sel_lg = st.selectbox(
            "Select a local government budget/revenue item",
            lg_options,
            index=lg_options.index(best_series),
            format_func=(
                lambda s: f"{s} ({int(year_counts[s])} yrs)"
                if is_analyst
                else f"{s.replace('_', ' ')} — {int(year_counts[s])} yr(s)"
            ),
        )

        l_anom = lg_view.loc[lg_view["Series"] == sel_lg].sort_values("Start_Year_AD")
        l_fcst = (
            lg_fcst.loc[lg_fcst["Series"] == sel_lg].sort_values("Start_Year_AD")
            if not lg_fcst.empty
            else pd.DataFrame()
        )

        n_years = int(l_anom["Start_Year_AD"].nunique())
        last_val = l_anom["Value"].iloc[-1] if not l_anom.empty else None
        last_bs = (
            str(l_anom["BS_Year"].iloc[-1])
            if "BS_Year" in l_anom.columns and not l_anom.empty
            else ""
        )
        avg_val = l_anom["Value"].mean() if not l_anom.empty else None
        n_lg_flag = (
            int(to_bool(l_anom["Is_Anomaly"]).sum())
            if "Is_Anomaly" in l_anom.columns
            else 0
        )
        next_lg = (
            float(l_fcst.loc[to_bool(l_fcst["Is_Forecast"]), "Predicted_Value"].iloc[0])
            if not l_fcst.empty and to_bool(l_fcst["Is_Forecast"]).any()
            else None
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Latest ({last_bs})", fmt_npr(last_val, is_analyst))
        m2.metric("Average", fmt_npr(avg_val, is_analyst))
        m3.metric("Next-Year Estimate", fmt_npr(next_lg, is_analyst))
        m4.metric("Unusual Years", f"{n_lg_flag}")

        fig_lg = build_trend_figure(
            l_fcst,
            l_anom,
            "Value",
            f"Local Government — {sel_lg.replace('_', ' ')}",
            "NPR Million",
            is_analyst=is_analyst,
        )
        st.plotly_chart(fig_lg, width="stretch")

        if n_years < 3:
            st.warning(
                f"Only **{n_years} year(s)** exist for this exact item label in the published "
                "file — so the dot shows the real value, while trend estimates need **3+ years** "
                "and unusual-year checks need **4+ years**. Pick an item labeled **3+ yrs** above "
                "to see a full trend line."
            )
        else:
            m_row = get_exact_metric(
                model_metrics, "Local Government", f"{sel_lg} (NPR Million)"
            )
            show_plain_or_analyst_note(
                m_row, "money", is_analyst, label="this local government series"
            )

        with st.expander("View Underlying Data Table"):
            if is_analyst:
                lg_cols = [
                    c
                    for c in ["BS_Year", "AD_Year"] + group_cols + ["Value", "Z_Score", "Z_Flag", "IQR_Flag", "Anomaly_Reason"]
                    if c in l_anom.columns
                ]
                st.dataframe(l_anom[lg_cols], hide_index=True, width="stretch")
                st.download_button(
                    "Download Selected Local Gov Series CSV",
                    data=l_anom[lg_cols].to_csv(index=False).encode("utf-8"),
                    file_name="local_gov_selected_series.csv",
                    mime="text/csv",
                )
            else:
                lg_cols = [
                    c
                    for c in ["BS_Year", "AD_Year", "Item", "Value", "Anomaly_Reason"]
                    if c in l_anom.columns
                ]
                friendly_lg = l_anom[lg_cols].rename(
                    columns={
                        "BS_Year": "Year (BS)",
                        "AD_Year": "Year (AD)",
                        "Item": "Category",
                        "Value": "Amount (NPR Million)",
                        "Anomaly_Reason": "Status",
                    }
                )
                st.dataframe(friendly_lg, hide_index=True, width="stretch")

        st.caption(
            "Data note: These figures represent FCGO's consolidated totals for Nepal's local "
            "governments combined. Individual budgets for all 753 municipalities (palikas) are "
            "stored inside the government's internal SuTRA system rather than one bulk open CSV."
        )


# ===========================================================================
# TAB 5: HOW IT WORKS & DATA QUALITY
# ===========================================================================
with tab_about:
    st.subheader("5-Step Scalable Architecture")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.markdown("**1. Public Sources**\n\nCustoms & FCGO open CSVs (Open Data Nepal)")
    s2.markdown("**2. Data Cleaning**\n\nDrop duplicates, keep HS leading zeros, unify units")
    s3.markdown("**3. Simple AI / Math**\n\nTrend line + unusual-year outlier check")
    s4.markdown("**4. Result Tables**\n\nFast, pre-computed CSVs (`data/results/`)")
    s5.markdown("**5. Web Dashboard**\n\nInteractive Dual-Mode Streamlit site")

    st.caption(
        "Why it scales: Right now the prototype reads public CSV snapshots. If daily border "
        "declarations or 753-palika treasury feeds are added later, only Steps 1–2 swap to "
        "cloud storage and scheduled batch/distributed pipelines — the analysis and website stay the same."
    )

    st.divider()

    if not is_analyst:
        st.subheader("Simple Glossary (No Math Degree Required)")
        g1, g2 = st.columns(2)
        with g1:
            st.markdown(
                "- **Imports / Exports:** Goods bought from abroad vs. sold abroad.\n"
                "- **Customs Revenue:** Taxes and duties collected at border offices.\n"
                "- **Capital Budget:** Money planned for building things (roads, schools, bridges)."
            )
        with g2:
            st.markdown(
                "- **Trend Estimate:** A straight line following past years to roughly guess the next year.\n"
                "- **Unusual Year (Anomaly):** A year much higher or lower than normal historical range.\n"
                "- **M / B / T:** Million (`10 lakh`), Billion (`100 crore`), Trillion (`1 lakh crore`)."
            )
        with st.expander("See Technical Proof Tables (Data Cleaning & Model Summary)"):
            if not cleaning_report.empty:
                st.dataframe(cleaning_report, hide_index=True, width="stretch")
            if not model_metrics.empty:
                st.dataframe(model_metrics, hide_index=True, width="stretch")
    else:
        st.subheader("Data Preprocessing Proof (`cleaning_report.csv`)")
        if cleaning_report.empty:
            st.info("`data/cleaned/cleaning_report.csv` not found.")
        else:
            st.dataframe(cleaning_report, hide_index=True, width="stretch")
            st.download_button(
                "Download Cleaning Report CSV",
                data=cleaning_report.to_csv(index=False).encode("utf-8"),
                file_name="cleaning_report.csv",
                mime="text/csv",
            )

        st.divider()
        st.subheader("Forecast Model Metrics (`model_metrics.csv`)")
        if model_metrics.empty:
            st.info("`data/results/model_metrics.csv` not found.")
        else:
            st.dataframe(model_metrics, hide_index=True, width="stretch")
            st.caption(
                "Methodology note: Macro series span 6–17 annual observations, so transparent "
                "OLS Linear Regression and statistical outlier rules (Z-score + IQR) are used "
                "instead of complex black-box models. Anomaly flags highlight patterns for "
                "review, not proof of fraud."
            )
            st.download_button(
                "Download Model Metrics CSV",
                data=model_metrics.to_csv(index=False).encode("utf-8"),
                file_name="model_metrics.csv",
                mime="text/csv",
            )