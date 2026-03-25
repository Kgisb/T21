
import io
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AOP Planner Dashboard", layout="wide")

DEFAULT_FILE = Path(__file__).parent / "DAAOP.csv"
DEFAULT_TEAM_FILE = Path(__file__).parent / "Team_DPAOP.csv"
MONTH_FORMAT = "%b-%Y"


@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes | None = None, filename: str | None = None) -> Dict[str, pd.DataFrame]:
    source_name = filename or DEFAULT_FILE.name
    suffix = Path(source_name).suffix.lower()

    if file_bytes is not None:
        if suffix == ".csv":
            raw = pd.read_csv(io.BytesIO(file_bytes))
        else:
            raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=0)
    else:
        raw = pd.read_csv(DEFAULT_FILE)

    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw[raw["Program Name"].notna()].copy()
    raw = raw[raw["Program Name"].astype(str).str.strip().ne("")].copy()

    id_cols = [
        "Sr. No.","Institute","Sales Vertical","Vertical Abv","Category","Cluster Code","Type",
        "Program Name","SFDC Code","SSD (T)","SED (T)","AO (T)","Fees","Inside sales Target",
        "#","Inside Sales SM","Inside Sales TL",
    ]
    summary_cols = [
        "TT Target","AOP Target","AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27",
    ]

    def is_month_col(col: str) -> bool:
        base = re.sub(r"\.(1|2)$", "", str(col))
        dt = pd.to_datetime(base, errors="coerce")
        return not pd.isna(dt)

    keep_cols = [c for c in raw.columns if c in id_cols + summary_cols or is_month_col(c)]
    raw = raw[keep_cols].copy()

    def classify_month_col(col: str) -> tuple[str, str]:
        col = str(col)
        if col.endswith(".1"):
            return col[:-2], "apps"
        if col.endswith(".2"):
            return col[:-2], "gsv"
        return col, "enrol"

    date_cols_enrol, date_cols_apps, date_cols_gsv = [], [], []
    for c in raw.columns:
        if is_month_col(c):
            _, block = classify_month_col(c)
            if block == "enrol":
                date_cols_enrol.append(c)
            elif block == "apps":
                date_cols_apps.append(c)
            else:
                date_cols_gsv.append(c)

    numeric_cols = [
        "Fees","Inside sales Target","TT Target","AOP Target","AOP GSV","A2E %",
        "TT App Target","AOP Apps","Total GSV Till March 27",
    ] + date_cols_enrol + date_cols_apps + date_cols_gsv

    for c in numeric_cols:
        if c in raw.columns:
            raw[c] = pd.to_numeric(raw[c], errors="coerce")

    for c in ["SSD (T)", "SED (T)", "AO (T)"]:
        if c in raw.columns:
            raw[c] = pd.to_datetime(raw[c], errors="coerce")

    def derive_base_program(row: pd.Series) -> str:
        code = str(row.get("SFDC Code", "")).strip()
        program = str(row.get("Program Name", "")).strip()
        if code and code.lower() != "nan":
            base = re.sub(r"([_-])\d{1,3}$", "", code)
            return base if base != code else code
        if program and program.lower() != "nan":
            tokens = program.split()
            if tokens and re.fullmatch(r"\d{1,3}(st|nd|rd|th)?", tokens[-1].lower()):
                return " ".join(tokens[:-1]).strip()
            return program
        return "Unknown"

    def derive_batch_number(row: pd.Series) -> str:
        code = str(row.get("SFDC Code", "")).strip()
        program = str(row.get("Program Name", "")).strip()
        m = re.search(r"([_-])(\d{1,3})$", code)
        if m:
            return m.group(2)
        tokens = program.split()
        if tokens:
            m2 = re.fullmatch(r"(\d{1,3})(st|nd|rd|th)?", tokens[-1].lower())
            if m2:
                return m2.group(1)
        return ""

    raw["Base Program"] = raw.apply(derive_base_program, axis=1)
    raw["Batch No"] = raw.apply(derive_batch_number, axis=1)

    batch_counts = raw.groupby("Base Program", as_index=False).agg(
        No_of_Batches=("SFDC Code", lambda s: pd.Series(s.astype(str).str.strip()).replace("nan", np.nan).nunique())
    )
    raw = raw.merge(batch_counts, on="Base Program", how="left")

    raw["Sales Window Days"] = (raw["SED (T)"] - raw["SSD (T)"]).dt.days + 1
    raw["Sales Window Days"] = raw["Sales Window Days"].where(raw["Sales Window Days"] > 0)
    raw["SSD to AO Gap"] = (raw["AO (T)"] - raw["SSD (T)"]).dt.days
    raw["SED to AO Gap"] = (raw["AO (T)"] - raw["SED (T)"]).dt.days
    raw["Likely Enrollments per Day"] = np.where(raw["Sales Window Days"] > 0, raw["AOP Target"] / raw["Sales Window Days"], np.nan)
    raw["Likely Applications per Day"] = np.where(raw["Sales Window Days"] > 0, raw["AOP Apps"] / raw["Sales Window Days"], np.nan)
    raw["Likely GSV per Day"] = np.where(raw["Sales Window Days"] > 0, raw["AOP GSV"] / raw["Sales Window Days"], np.nan)
    raw["Target Intensity"] = np.select(
        [
            raw["Likely Enrollments per Day"] >= 2,
            raw["Likely Enrollments per Day"] >= 1,
            raw["Likely Enrollments per Day"] >= 0.5,
        ],
        ["Very High", "High", "Medium"],
        default="Low",
    )
    raw["SSD Month"] = raw["SSD (T)"].dt.to_period("M").astype(str)
    raw["SED Month"] = raw["SED (T)"].dt.to_period("M").astype(str)

    def fee_band(x):
        if pd.isna(x):
            return "Unknown"
        if x < 50000:
            return "<50K"
        if x < 100000:
            return "50K-1L"
        if x < 200000:
            return "1L-2L"
        if x < 300000:
            return "2L-3L"
        if x < 500000:
            return "3L-5L"
        return "5L+"

    raw["Fee Band"] = raw["Fees"].apply(fee_band)
    raw["Implied Fee from AOP"] = np.where(raw["AOP Target"] > 0, (raw["AOP GSV"] * 10000000) / raw["AOP Target"], np.nan)

    def melt_block(cols: List[str], value_name: str) -> pd.DataFrame:
        idv = [c for c in id_cols + summary_cols + ["Base Program", "Batch No", "No_of_Batches"] if c in raw.columns]
        df2 = raw[idv + cols].copy()
        long_df = df2.melt(id_vars=idv, value_vars=cols, var_name="MonthRaw", value_name=value_name)
        long_df["MonthBase"] = long_df["MonthRaw"].astype(str).str.replace(r"\.(1|2)$", "", regex=True)
        long_df["Month"] = pd.to_datetime(long_df["MonthBase"], errors="coerce")
        long_df[value_name] = pd.to_numeric(long_df[value_name], errors="coerce").fillna(0)
        return long_df.drop(columns=["MonthRaw", "MonthBase"])

    enrol_long = melt_block(date_cols_enrol, "Enrollments")
    apps_long = melt_block(date_cols_apps, "Applications")
    gsv_long = melt_block(date_cols_gsv, "GSV_Cr")

    join_keys = ["Program Name", "SFDC Code", "Base Program", "Batch No", "No_of_Batches", "Month"]
    combined = enrol_long.merge(apps_long[join_keys + ["Applications"]], on=join_keys, how="left").merge(
        gsv_long[join_keys + ["GSV_Cr"]], on=join_keys, how="left"
    )
    combined["Applications"] = combined["Applications"].fillna(0)
    combined["GSV_Cr"] = combined["GSV_Cr"].fillna(0)
    combined = combined[combined["Month"].notna()].copy()
    combined["MonthLabel"] = combined["Month"].dt.strftime(MONTH_FORMAT)

    return {"raw": raw, "combined": combined, "source_name": source_name}



@st.cache_data(show_spinner=False)
def load_team_data(file_bytes: bytes | None = None, filename: str | None = None) -> Dict[str, pd.DataFrame]:
    source_name = filename or DEFAULT_TEAM_FILE.name
    suffix = Path(source_name).suffix.lower()

    if file_bytes is not None:
        if suffix == ".csv":
            raw = pd.read_csv(io.BytesIO(file_bytes))
        else:
            raw_sheet = pd.read_excel(io.BytesIO(file_bytes), header=None)
            headers = raw_sheet.iloc[1, 1:].tolist()
            raw = raw_sheet.iloc[2:, 1:].copy()
            raw.columns = headers
    else:
        raw = pd.read_csv(DEFAULT_TEAM_FILE)

    raw.columns = [c if isinstance(c, (pd.Timestamp,)) else str(c).strip() for c in raw.columns]
    raw = raw[raw["Advisor"].notna()].copy()

    if "SM" in raw.columns:
        raw["SM"] = raw["SM"].astype(str).str.strip()
    raw["Advisor"] = raw["Advisor"].astype(str).str.strip()

    if "DOJ" in raw.columns:
        raw["DOJ"] = pd.to_datetime(raw["DOJ"], errors="coerce")

    month_cols = [c for c in raw.columns if isinstance(c, pd.Timestamp)]
    for c in month_cols:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    advisor_long = raw.melt(
        id_vars=[c for c in ["SR. No", "SM", "Advisor", "DOJ"] if c in raw.columns],
        value_vars=month_cols,
        var_name="Month",
        value_name="Advisor Plan"
    )
    advisor_long["Month"] = pd.to_datetime(advisor_long["Month"], errors="coerce")
    advisor_long["Advisor Plan"] = pd.to_numeric(advisor_long["Advisor Plan"], errors="coerce").fillna(0)
    advisor_long["MonthLabel"] = advisor_long["Month"].dt.strftime(MONTH_FORMAT)

    if "DOJ" in advisor_long.columns:
        advisor_long["DOJ Month"] = advisor_long["DOJ"].dt.to_period("M").astype(str)
        advisor_long["Is Active by Month"] = np.where(
            advisor_long["DOJ"].notna() & advisor_long["Month"].notna() & (advisor_long["DOJ"] <= advisor_long["Month"] + pd.offsets.MonthEnd(0)),
            "Active",
            "Pre-Join / Unknown"
        )
    else:
        advisor_long["DOJ Month"] = ""
        advisor_long["Is Active by Month"] = "Unknown"

    advisor_long["Advisor Load Band"] = pd.cut(
        advisor_long["Advisor Plan"],
        bins=[-np.inf, 2, 4, 6, 8, np.inf],
        labels=["Very Light", "Light", "Moderate", "High", "Very High"]
    ).astype(str).replace("nan", "Unknown")

    return {"raw": raw, "long": advisor_long, "source_name": source_name}

def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters / Drawer")
    institute = st.sidebar.multiselect("Institute", sorted(df["Institute"].dropna().astype(str).unique().tolist()))
    category = st.sidebar.multiselect("Category", sorted(df["Category"].dropna().astype(str).unique().tolist()))
    vertical = st.sidebar.multiselect("Sales Vertical", sorted(df["Sales Vertical"].dropna().astype(str).unique().tolist()))
    sm = st.sidebar.multiselect("Inside Sales SM", sorted(df["Inside Sales SM"].dropna().astype(str).unique().tolist()))
    tl = st.sidebar.multiselect("Inside Sales TL", sorted(df["Inside Sales TL"].dropna().astype(str).unique().tolist()))
    base_program = st.sidebar.multiselect("Base Program", sorted(df["Base Program"].dropna().astype(str).unique().tolist()))

    min_month = df["Month"].min()
    max_month = df["Month"].max()
    month_range = st.sidebar.slider(
        "Month Range",
        min_value=min_month.to_pydatetime(),
        max_value=max_month.to_pydatetime(),
        value=(min_month.to_pydatetime(), max_month.to_pydatetime()),
        format="MMM YYYY",
    )

    filtered = df.copy()
    if institute:
        filtered = filtered[filtered["Institute"].isin(institute)]
    if category:
        filtered = filtered[filtered["Category"].isin(category)]
    if vertical:
        filtered = filtered[filtered["Sales Vertical"].isin(vertical)]
    if sm:
        filtered = filtered[filtered["Inside Sales SM"].isin(sm)]
    if tl:
        filtered = filtered[filtered["Inside Sales TL"].isin(tl)]
    if base_program:
        filtered = filtered[filtered["Base Program"].isin(base_program)]

    start_month, end_month = pd.to_datetime(month_range[0]), pd.to_datetime(month_range[1])
    filtered = filtered[(filtered["Month"] >= start_month) & (filtered["Month"] <= end_month)]

    st.sidebar.caption(f"Filtered rows: {len(filtered):,}")
    st.sidebar.caption(f"Base programs: {filtered['Base Program'].astype(str).nunique():,}")
    st.sidebar.caption(f"Batches: {filtered['SFDC Code'].astype(str).nunique():,}")
    return filtered


def format_int(x):
    return f"{x:,.0f}"

def format_cr(x):
    return f"₹ {x:,.2f} Cr"

def format_inr(x):
    return f"₹ {x:,.0f}"

def safe_first(series: pd.Series):
    s = series.dropna()
    return s.iloc[0] if not s.empty else np.nan

def safe_scatter(df: pd.DataFrame, x: str, y: str, size: str | None = None, color: str | None = None, hover_name: str | None = None, title: str = ""):
    plot_df = df.copy()
    if plot_df.empty:
        return None
    plot_df = plot_df.loc[:, ~plot_df.columns.duplicated()].copy()
    cols = [c for c in [x, y, size, color, hover_name] if c and c in plot_df.columns]
    plot_df = plot_df[cols].copy()
    for c in [x, y, size]:
        if c and c in plot_df.columns:
            plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")
    if color and color in plot_df.columns:
        plot_df[color] = plot_df[color].astype(str)
    if hover_name and hover_name in plot_df.columns:
        plot_df[hover_name] = plot_df[hover_name].astype(str)
    needed = [x, y] + ([size] if size else [])
    for c in needed:
        if c in plot_df.columns:
            plot_df = plot_df[plot_df[c].notna()]
    if plot_df.empty:
        return None
    return px.scatter(plot_df, x=x, y=y, size=size, color=color, hover_name=hover_name, title=title)


def safe_timeline(df: pd.DataFrame, start_col: str, end_col: str, y_col: str, color_col: str, title: str, hover_cols=None):
    plot_df = df.copy()
    if plot_df.empty:
        return None
    plot_df = plot_df.loc[:, ~plot_df.columns.duplicated()].copy()
    needed = [start_col, end_col, y_col, color_col]
    if hover_cols:
        needed.extend([c for c in hover_cols if c in plot_df.columns])
    needed = [c for c in needed if c in plot_df.columns]
    plot_df = plot_df[needed].copy()
    plot_df[start_col] = pd.to_datetime(plot_df[start_col], errors="coerce")
    plot_df[end_col] = pd.to_datetime(plot_df[end_col], errors="coerce")
    plot_df = plot_df[plot_df[start_col].notna() & plot_df[end_col].notna()].copy()
    plot_df = plot_df[plot_df[end_col] >= plot_df[start_col]].copy()
    if plot_df.empty:
        return None
    plot_df[y_col] = plot_df[y_col].astype(str)

    colors = {
        "Very High": "#d62728",
        "High": "#ff7f0e",
        "Medium": "#1f77b4",
        "Low": "#2ca02c",
        "New Start": "#1f77b4",
        "Already Running": "#2ca02c",
    }

    fig = go.Figure()
    shown = set()
    for _, row in plot_df.iterrows():
        val = str(row[color_col])
        row_color = colors.get(val, "#636efa")
        hover_text = ""
        for c in (hover_cols or []):
            if c in plot_df.columns:
                hover_text += f"{c}: {row[c]}<br>"
        fig.add_trace(
            go.Scatter(
                x=[row[start_col], row[end_col]],
                y=[row[y_col], row[y_col]],
                mode="lines",
                line=dict(width=14, color=row_color),
                hovertemplate=hover_text + "<extra></extra>",
                name=val,
                showlegend=val not in shown,
            )
        )
        shown.add(val)
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="", height=max(450, min(1200, 28 * len(plot_df))))
    fig.update_yaxes(autorange="reversed")
    return fig

def build_month_status_table(df: pd.DataFrame, month_start: pd.Timestamp) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    month_start = pd.Timestamp(month_start).normalize().replace(day=1)
    month_end = month_start + pd.offsets.MonthEnd(1)
    scope = df.copy()
    scope["SSD (T)"] = pd.to_datetime(scope["SSD (T)"], errors="coerce")
    scope["SED (T)"] = pd.to_datetime(scope["SED (T)"], errors="coerce")
    scope = scope[scope["SSD (T)"].notna() & scope["SED (T)"].notna()].copy()
    if scope.empty:
        return pd.DataFrame()

    scope["Status in Selected Month"] = np.select(
        [
            scope["SSD (T)"].between(month_start, month_end),
            (scope["SSD (T)"] < month_start) & (scope["SED (T)"] >= month_start),
        ],
        ["New Start", "Already Running"],
        default="Outside Selected Month",
    )
    scope = scope[scope["Status in Selected Month"] != "Outside Selected Month"].copy()
    return scope

def build_summary(filtered: pd.DataFrame, raw: pd.DataFrame, view_mode: str, family_choice=None):
    if view_mode == "Overall":
        summary = filtered.groupby(
            ["Institute","Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
            as_index=False,
        )[["Enrollments","Applications","GSV_Cr"]].sum()
        meta = raw[[
            "Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Fees","Inside sales Target","TT Target","AOP Target",
            "AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27","SSD (T)","SED (T)","AO (T)",
        ]].drop_duplicates(subset=["Program Name","SFDC Code"])
        summary = summary.merge(meta, on=["Program Name","SFDC Code","Base Program","Batch No","No_of_Batches"], how="left")
        label = "Program Summary"
    elif view_mode == "Unique Program":
        summary = filtered.groupby(
            ["Base Program","No_of_Batches","Institute","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
            as_index=False,
        )[["Enrollments","Applications","GSV_Cr"]].sum()
        meta = raw.groupby(["Base Program","No_of_Batches"], as_index=False).agg(
            Fees=("Fees", "mean"),
            **{
                "Inside sales Target": ("Inside sales Target", "sum"),
                "TT Target": ("TT Target", "sum"),
                "AOP Target": ("AOP Target", "sum"),
                "AOP GSV": ("AOP GSV", "sum"),
                "TT App Target": ("TT App Target", "sum"),
                "AOP Apps": ("AOP Apps", "sum"),
                "Total GSV Till March 27": ("Total GSV Till March 27", "sum"),
                "SSD (T)": ("SSD (T)", "min"),
                "SED (T)": ("SED (T)", "max"),
                "AO (T)": ("AO (T)", "max"),
                "Program Name": ("Program Name", safe_first),
            },
        )
        summary = summary.merge(meta, on=["Base Program","No_of_Batches"], how="left")
        summary["A2E %"] = np.where(summary["Applications"] > 0, summary["Enrollments"] / summary["Applications"], np.nan)
        label = "Unique Program Summary"
    else:
        family_options = sorted(filtered["Base Program"].dropna().astype(str).unique().tolist())
        chosen_family = family_choice or (family_options[0] if family_options else None)
        family_filtered = filtered[filtered["Base Program"].astype(str) == str(chosen_family)].copy()
        summary = family_filtered.groupby(
            ["Institute","Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
            as_index=False,
        )[["Enrollments","Applications","GSV_Cr"]].sum()
        meta = raw[[
            "Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Fees","Inside sales Target","TT Target","AOP Target",
            "AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27","SSD (T)","SED (T)","AO (T)",
        ]].drop_duplicates(subset=["Program Name","SFDC Code"])
        summary = summary.merge(meta, on=["Program Name","SFDC Code","Base Program","Batch No","No_of_Batches"], how="left")
        label = f"Program Family Summary: {chosen_family}"
    return summary.sort_values(["GSV_Cr","Enrollments"], ascending=[False, False]), label


st.title("AOP Planner Dashboard")
up1, up2 = st.columns(2)
with up1:
    uploaded = st.file_uploader("Upload AOP file", type=["csv", "xlsx"])
with up2:
    uploaded_team = st.file_uploader("Upload Advisor / Team file", type=["csv", "xlsx"])

book = load_data(uploaded.getvalue(), uploaded.name) if uploaded is not None else load_data()
team_book = load_team_data(uploaded_team.getvalue(), uploaded_team.name) if uploaded_team is not None else load_team_data()

combined = book["combined"].copy()
raw = book["raw"].copy()
source_name = book["source_name"]
team_raw = team_book["raw"].copy()
advisor_long = team_book["long"].copy()
team_source_name = team_book["source_name"]

filtered = apply_filters(combined)
filtered_raw = raw[raw["SFDC Code"].isin(filtered["SFDC Code"].dropna().unique())].copy()

st.caption(f"AOP Source: {source_name} | Advisor Source: {team_source_name}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Summary", "Inside Sales SM", "Prog. Dates Analysis", "Program Fee", "Advisor"])

with tab1:
    st.subheader("Summary")
    view_mode = st.radio("Program View", ["Overall", "Unique Program", "Program Family"], horizontal=True)
    family_choice = None
    if view_mode == "Program Family":
        family_options = sorted(filtered["Base Program"].dropna().astype(str).unique().tolist())
        if family_options:
            family_choice = st.selectbox("Choose Base Program Family", family_options)
        else:
            st.warning("No program family available under selected filters.")

    display_scope = filtered.copy()
    if view_mode == "Program Family" and family_choice:
        display_scope = display_scope[display_scope["Base Program"].astype(str) == family_choice].copy()

    program_count = display_scope["SFDC Code"].astype(str).nunique() if view_mode != "Unique Program" else display_scope["Base Program"].astype(str).nunique()
    unique_count = display_scope["Base Program"].astype(str).nunique()
    batch_count = display_scope["SFDC Code"].astype(str).nunique()
    total_batch_families = display_scope[["Base Program","No_of_Batches"]].drop_duplicates()["No_of_Batches"].sum()

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Programs", format_int(program_count))
    k2.metric("Base Programs", format_int(unique_count))
    k3.metric("Batches", format_int(batch_count))
    k4.metric("Enrollments", format_int(display_scope["Enrollments"].sum()))
    k5.metric("Applications", format_int(display_scope["Applications"].sum()))
    conv = (display_scope["Enrollments"].sum() / display_scope["Applications"].sum()) if display_scope["Applications"].sum() else np.nan
    k6.metric("Actual A2E", "-" if pd.isna(conv) else f"{conv:.1%}")

    g1, g2, g3 = st.columns(3)
    with g1:
        st.metric("GSV", format_cr(display_scope["GSV_Cr"].sum()))
    with g2:
        avg_fee = raw[raw["SFDC Code"].isin(display_scope["SFDC Code"].dropna().unique())]["Fees"].mean()
        st.metric("Avg Fees", "-" if pd.isna(avg_fee) else f"₹ {avg_fee:,.0f}")
    with g3:
        st.metric("Total Batch Count", format_int(total_batch_families))

    monthly = display_scope.groupby("Month", as_index=False)[["Enrollments","Applications","GSV_Cr"]].sum().sort_values("Month")
    monthly["MonthLabel"] = monthly["Month"].dt.strftime(MONTH_FORMAT)
    st.plotly_chart(px.bar(monthly, x="MonthLabel", y="Enrollments", title="Monthly Enrollment Target"), use_container_width=True)
    st.plotly_chart(px.line(monthly, x="MonthLabel", y="Applications", markers=True, title="Monthly Application Requirement"), use_container_width=True)
    st.plotly_chart(px.area(monthly, x="MonthLabel", y="GSV_Cr", title="Monthly GSV (Cr)"), use_container_width=True)

    summary, summary_label = build_summary(filtered, raw, view_mode, family_choice)
    st.subheader(summary_label)
    st.dataframe(summary, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Inside Sales SM")
    sm_summary = filtered.groupby("Inside Sales SM", as_index=False).agg(
        Programs=("Base Program", "nunique"),
        Batches=("SFDC Code", "nunique"),
        Enrollments=("Enrollments", "sum"),
        Applications=("Applications", "sum"),
        GSV_Cr=("GSV_Cr", "sum"),
    )
    st.dataframe(sm_summary, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Prog. Dates Analysis")

    st.markdown("**Color coding used in timeline**")
    cc1, cc2, cc3, cc4 = st.columns(4)
    cc1.markdown(":green[Low] = less than 0.5 likely enrollments/day")
    cc2.markdown(":blue[Medium] = 0.5 to below 1 likely enrollments/day")
    cc3.markdown(":orange[High] = 1 to below 2 likely enrollments/day")
    cc4.markdown(":red[Very High] = 2 or more likely enrollments/day")

    prog_dates = filtered_raw.copy()
    prog_dates = prog_dates[prog_dates["SSD (T)"].notna() | prog_dates["SED (T)"].notna() | prog_dates["AO (T)"].notna()].copy()

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Programs in Scope", format_int(prog_dates["Base Program"].nunique()))
    a2.metric("Batches in Scope", format_int(prog_dates["SFDC Code"].nunique()))
    a3.metric("Avg Sales Window", "-" if prog_dates["Sales Window Days"].dropna().empty else f"{prog_dates['Sales Window Days'].mean():.1f} days")
    a4.metric("Avg Enroll / Day", "-" if prog_dates["Likely Enrollments per Day"].dropna().empty else f"{prog_dates['Likely Enrollments per Day'].mean():.2f}")

    st.markdown("### Timeline visibility")
    timeline_choice = st.radio("Timeline grouping", ["Program", "Institute", "Inside Sales SM"], horizontal=True)

    gantt_view = prog_dates[prog_dates["SSD (T)"].notna() & prog_dates["SED (T)"].notna()].copy()
    if timeline_choice == "Program":
        gantt_view["Timeline Label"] = gantt_view["SFDC Code"].astype(str)
    elif timeline_choice == "Institute":
        gantt_view["Timeline Label"] = gantt_view["Institute"].astype(str) + " | " + gantt_view["SFDC Code"].astype(str)
    else:
        gantt_view["Timeline Label"] = gantt_view["Inside Sales SM"].astype(str) + " | " + gantt_view["SFDC Code"].astype(str)

    fig = safe_timeline(
        gantt_view,
        start_col="SSD (T)",
        end_col="SED (T)",
        y_col="Timeline Label",
        color_col="Target Intensity",
        title="Sales Window Timeline (SSD to SED)",
        hover_cols=["Institute","Base Program","Inside Sales SM","Inside Sales TL","AOP Target","AOP Apps","Sales Window Days","Likely Enrollments per Day"]
    )
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No valid SSD and SED dates available for timeline.")

    st.markdown("### New start vs already running by month")
    month_source = prog_dates[prog_dates["SSD (T)"].notna() & prog_dates["SED (T)"].notna()].copy()
    available_months = []
    if not month_source.empty:
        month_min = month_source["SSD (T)"].min().to_period("M")
        month_max = month_source["SED (T)"].max().to_period("M")
        available_months = [str(p) for p in pd.period_range(month_min, month_max, freq="M")]

    selected_month = st.selectbox("Select month to check starting vs running batches", available_months)
    month_status_scope = pd.DataFrame()
    if selected_month:
        selected_month_start = pd.Period(selected_month, freq="M").to_timestamp()
        month_status_scope = build_month_status_table(month_source, selected_month_start)

    if not month_status_scope.empty:
        m1, m2, m3, m4 = st.columns(4)
        new_cnt = month_status_scope[month_status_scope["Status in Selected Month"] == "New Start"]["SFDC Code"].nunique()
        running_cnt = month_status_scope[month_status_scope["Status in Selected Month"] == "Already Running"]["SFDC Code"].nunique()
        m1.metric("New batch starts", format_int(new_cnt))
        m2.metric("Already running", format_int(running_cnt))
        m3.metric("Total active in month", format_int(month_status_scope["SFDC Code"].nunique()))
        m4.metric("AOP target in active month scope", format_int(month_status_scope["AOP Target"].sum()))

        status_summary = month_status_scope.groupby("Status in Selected Month", as_index=False).agg(
            Batches=("SFDC Code","nunique"),
            AOP_Target=("AOP Target","sum"),
            AOP_GSV=("AOP GSV","sum"),
        )
        v1, v2 = st.columns(2)
        with v1:
            st.plotly_chart(px.bar(status_summary, x="Status in Selected Month", y="Batches", title=f"Batch count in {selected_month}"), use_container_width=True)
        with v2:
            st.plotly_chart(px.bar(status_summary, x="Status in Selected Month", y="AOP_Target", title=f"AOP target load in {selected_month}"), use_container_width=True)

        timeline_month = month_status_scope.copy()
        timeline_month["Month Status Label"] = timeline_month["SFDC Code"].astype(str) + " | " + timeline_month["Status in Selected Month"].astype(str)
        fig_month = safe_timeline(
            timeline_month,
            start_col="SSD (T)",
            end_col="SED (T)",
            y_col="Month Status Label",
            color_col="Status in Selected Month",
            title=f"Batch activity view for {selected_month}",
            hover_cols=["Program Name","Institute","Inside Sales SM","AOP Target","Sales Window Days","Likely Enrollments per Day"]
        )
        if fig_month is not None:
            st.plotly_chart(fig_month, use_container_width=True)

        st.dataframe(
            month_status_scope[[
                "Status in Selected Month","Program Name","Institute","Inside Sales SM","Inside Sales TL","SFDC Code",
                "SSD (T)","SED (T)","AO (T)","AOP Target","AOP Apps","AOP GSV","Likely Enrollments per Day"
            ]].sort_values(["Status in Selected Month","SSD (T)","Program Name"]),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No valid program dates found for the selected month.")

    st.markdown("### SSD / SED month visibility")
    month_scope = prog_dates.copy()
    ssd_options = sorted([m for m in month_scope["SSD Month"].dropna().unique().tolist() if m != "NaT"])
    sed_options = sorted([m for m in month_scope["SED Month"].dropna().unique().tolist() if m != "NaT"])

    ms1, ms2, ms3 = st.columns(3)
    with ms1:
        selected_ssd = st.multiselect("Select SSD month", ssd_options)
    with ms2:
        selected_sed = st.multiselect("Select SED month", sed_options)
    with ms3:
        outcome_view = st.selectbox("Outcome view", ["Program Name", "Institute", "Inside Sales SM"])

    month_filtered = month_scope.copy()
    if selected_ssd:
        month_filtered = month_filtered[month_filtered["SSD Month"].isin(selected_ssd)]
    if selected_sed:
        month_filtered = month_filtered[month_filtered["SED Month"].isin(selected_sed)]

    outcome_map = {"Program Name": "Program Name", "Institute": "Institute", "Inside Sales SM": "Inside Sales SM"}
    outcome_col = outcome_map[outcome_view]

    mf1, mf2, mf3, mf4 = st.columns(4)
    mf1.metric("Matched Batches", format_int(month_filtered["SFDC Code"].nunique()))
    mf2.metric("Matched Base Programs", format_int(month_filtered["Base Program"].nunique()))
    mf3.metric("Matched AOP Target", format_int(month_filtered["AOP Target"].sum()))
    mf4.metric("Matched AOP GSV", format_cr(month_filtered["AOP GSV"].sum()))

    visibility = month_filtered.groupby(outcome_col, as_index=False).agg(
        Batches=("SFDC Code", "nunique"),
        Base_Programs=("Base Program", "nunique"),
        AOP_Target=("AOP Target", "sum"),
        AOP_Apps=("AOP Apps", "sum"),
        AOP_GSV=("AOP GSV", "sum"),
        Avg_Sales_Window=("Sales Window Days", "mean"),
        Avg_Enroll_per_Day=("Likely Enrollments per Day", "mean"),
    ).sort_values(["AOP_GSV", "AOP_Target"], ascending=[False, False])

    v1, v2 = st.columns(2)
    with v1:
        st.plotly_chart(px.bar(visibility.head(20), x=outcome_col, y="AOP_GSV", title=f"{outcome_view} wise GSV for selected SSD/SED months"), use_container_width=True)
    with v2:
        st.plotly_chart(px.bar(visibility.head(20), x=outcome_col, y="AOP_Target", title=f"{outcome_view} wise AOP Target for selected SSD/SED months"), use_container_width=True)
    st.dataframe(visibility, use_container_width=True, hide_index=True)

    st.markdown("### Detailed program view")
    prog_options = sorted(prog_dates["Base Program"].dropna().astype(str).unique().tolist())
    if prog_options:
        prog_focus = st.selectbox("Choose Base Program for detailed date view", prog_options)
        prog_focus_scope = prog_dates[
            (prog_dates["Base Program"].astype(str) == prog_focus) &
            (prog_dates["SSD (T)"].notna()) &
            (prog_dates["SED (T)"].notna())
        ].copy().sort_values("SSD (T)")

        fig2 = safe_timeline(
            prog_focus_scope,
            start_col="SSD (T)",
            end_col="SED (T)",
            y_col="SFDC Code",
            color_col="Target Intensity",
            title=f"Batch Timeline - {prog_focus}",
            hover_cols=["Institute","Inside Sales SM","AOP Target","Likely Enrollments per Day","AO (T)"]
        )
        if fig2 is not None:
            left, right = st.columns(2)
            with left:
                st.plotly_chart(fig2, use_container_width=True)
            with right:
                st.plotly_chart(
                    px.bar(prog_focus_scope, x="SFDC Code", y="Likely Enrollments per Day", color="Target Intensity", title=f"Likely Enrollments per Day - {prog_focus}"),
                    use_container_width=True
                )
        else:
            st.info("No valid timeline rows available for the selected base program.")

        st.dataframe(
            prog_focus_scope[[
                "Institute","Program Name","SFDC Code","Inside Sales SM","Inside Sales TL",
                "SSD (T)","SED (T)","AO (T)","SSD Month","SED Month","Sales Window Days","AOP Target","AOP Apps","AOP GSV",
                "Likely Enrollments per Day","Likely Applications per Day","Likely GSV per Day","Target Intensity"
            ]],
            use_container_width=True,
            hide_index=True
        )

with tab4:
    st.subheader("Program Fee")

    fee_scope = filtered_raw.copy()
    fee_scope = fee_scope[fee_scope["Fees"].notna()].copy()

    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric("Batches with fee", format_int(fee_scope["SFDC Code"].nunique()))
    f2.metric("Base programs", format_int(fee_scope["Base Program"].nunique()))
    f3.metric("Average fee", "-" if fee_scope["Fees"].dropna().empty else format_inr(fee_scope["Fees"].mean()))
    f4.metric("Median fee", "-" if fee_scope["Fees"].dropna().empty else format_inr(fee_scope["Fees"].median()))
    f5.metric("Highest fee", "-" if fee_scope["Fees"].dropna().empty else format_inr(fee_scope["Fees"].max()))

    st.markdown("### Fee distribution")
    c1, c2 = st.columns(2)
    with c1:
        band_summary = fee_scope.groupby("Fee Band", as_index=False).agg(
            Batches=("SFDC Code","nunique"),
            AOP_Target=("AOP Target","sum"),
            AOP_GSV=("AOP GSV","sum")
        )
        order = ["<50K","50K-1L","1L-2L","2L-3L","3L-5L","5L+","Unknown"]
        band_summary["Fee Band"] = pd.Categorical(band_summary["Fee Band"], categories=order, ordered=True)
        band_summary = band_summary.sort_values("Fee Band")
        st.plotly_chart(px.bar(band_summary, x="Fee Band", y="Batches", title="Batch count by fee band"), use_container_width=True)
    with c2:
        st.plotly_chart(px.histogram(fee_scope, x="Fees", nbins=20, title="Program fee distribution"), use_container_width=True)

    st.markdown("### Fee vs commercial load")
    s1, s2 = st.columns(2)
    with s1:
        scatter_cols = [c for c in ["SFDC Code","Base Program","Institute","Inside Sales SM","Fees","AOP Target","AOP GSV","No_of_Batches"] if c in fee_scope.columns]
        scatter_df = fee_scope[scatter_cols].copy()
        rename_map = {}
        if "AOP Target" in scatter_df.columns:
            rename_map["AOP Target"] = "AOP_Target"
        if "AOP GSV" in scatter_df.columns:
            rename_map["AOP GSV"] = "AOP_GSV"
        scatter_df = scatter_df.rename(columns=rename_map)
        st.plotly_chart(
            px.scatter(
                scatter_df, x="Fees", y="AOP_Target", size="AOP_GSV", color="Institute",
                hover_data=["SFDC Code","Base Program","Inside Sales SM","No_of_Batches"],
                title="Fee vs AOP target"
            ),
            use_container_width=True
        )
    with s2:
        st.plotly_chart(
            px.scatter(
                scatter_df, x="Fees", y="AOP_GSV", size="AOP_Target", color="Inside Sales SM",
                hover_data=["SFDC Code","Base Program","Institute"],
                title="Fee vs AOP GSV"
            ),
            use_container_width=True
        )

    st.markdown("### Fee by institute and sales manager")
    institute_fee = fee_scope.groupby("Institute", as_index=False).agg(
        Batches=("SFDC Code","nunique"),
        Avg_Fee=("Fees","mean"),
        Median_Fee=("Fees","median"),
        AOP_Target=("AOP Target","sum"),
        AOP_GSV=("AOP GSV","sum"),
    ).sort_values("AOP_GSV", ascending=False)

    sm_fee = fee_scope.groupby("Inside Sales SM", as_index=False).agg(
        Batches=("SFDC Code","nunique"),
        Avg_Fee=("Fees","mean"),
        Median_Fee=("Fees","median"),
        AOP_Target=("AOP Target","sum"),
        AOP_GSV=("AOP GSV","sum"),
    ).sort_values("AOP_GSV", ascending=False)

    i1, i2 = st.columns(2)
    with i1:
        st.plotly_chart(px.bar(institute_fee.head(15), x="Institute", y="Avg_Fee", title="Average fee by institute"), use_container_width=True)
    with i2:
        st.plotly_chart(px.bar(sm_fee.head(15), x="Inside Sales SM", y="Avg_Fee", title="Average fee by sales manager"), use_container_width=True)

    st.markdown("### High fee vs low fee programs")
    p1, p2 = st.columns(2)
    fee_sort_col = None
    if "AOP GSV" in fee_scope.columns:
        fee_sort_col = "AOP GSV"
    elif "AOP_GSV" in fee_scope.columns:
        fee_sort_col = "AOP_GSV"

    if fee_sort_col:
        highest_fee = fee_scope.sort_values(
            ["Fees", fee_sort_col],
            ascending=[False, False]
        ).head(20)
        lowest_fee = fee_scope.sort_values(
            ["Fees", fee_sort_col],
            ascending=[True, False]
        ).head(20)
    else:
        highest_fee = fee_scope.sort_values(
            ["Fees"],
            ascending=[False]
        ).head(20)
        lowest_fee = fee_scope.sort_values(
            ["Fees"],
            ascending=[True]
        ).head(20)

    with p1:
        st.plotly_chart(px.bar(highest_fee, x="SFDC Code", y="Fees", color="Institute", title="Highest fee batches"), use_container_width=True)
    with p2:
        st.plotly_chart(px.bar(lowest_fee, x="SFDC Code", y="Fees", color="Institute", title="Lowest fee batches"), use_container_width=True)

    st.markdown("### Base program fee view")
    base_fee = fee_scope.groupby(["Base Program","Institute","Inside Sales SM"], as_index=False).agg(
        Batches=("SFDC Code","nunique"),
        Avg_Fee=("Fees","mean"),
        Min_Fee=("Fees","min"),
        Max_Fee=("Fees","max"),
        AOP_Target=("AOP Target","sum"),
        AOP_Apps=("AOP Apps","sum"),
        AOP_GSV=("AOP GSV","sum"),
    ).sort_values(["AOP_GSV","Avg_Fee"], ascending=[False, False])

    base_fee["Fee Spread"] = base_fee["Max_Fee"] - base_fee["Min_Fee"]
    st.dataframe(base_fee, use_container_width=True, hide_index=True)

    st.markdown("### Detailed fee analysis")
    detail_choice = st.selectbox("Detailed fee view by", ["Base Program", "Institute", "Inside Sales SM", "Category"])
    detail_map = {
        "Base Program": "Base Program",
        "Institute": "Institute",
        "Inside Sales SM": "Inside Sales SM",
        "Category": "Category",
    }
    detail_col = detail_map[detail_choice]

    detail_df = fee_scope.groupby(detail_col, as_index=False).agg(
        Batches=("SFDC Code","nunique"),
        Avg_Fee=("Fees","mean"),
        Median_Fee=("Fees","median"),
        Min_Fee=("Fees","min"),
        Max_Fee=("Fees","max"),
        AOP_Target=("AOP_Target","sum"),
        AOP_Apps=("AOP_Apps","sum"),
        AOP_GSV=("AOP_GSV","sum"),
    ).sort_values(["AOP_GSV","Avg_Fee"], ascending=[False, False])

    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(px.bar(detail_df.head(20), x=detail_col, y="Avg_Fee", title=f"Average fee by {detail_choice}"), use_container_width=True)
    with d2:
        st.plotly_chart(px.bar(detail_df.head(20), x=detail_col, y="AOP_GSV", title=f"AOP GSV by {detail_choice}"), use_container_width=True)
    st.dataframe(detail_df, use_container_width=True, hide_index=True)

    st.markdown("### Auto observations")
    if not fee_scope.empty:
        top_fee = fee_scope.sort_values("Fees", ascending=False).iloc[0]
        top_gsv_fee = fee_scope.sort_values("AOP_GSV", ascending=False).iloc[0]
        wide_spread = base_fee.sort_values("Fee Spread", ascending=False).iloc[0] if not base_fee.empty else None

        o1, o2 = st.columns(2)
        with o1:
            st.info(f"Highest fee batch is **{top_fee['SFDC Code']}** at **₹ {top_fee['Fees']:,.0f}** under **{top_fee['Institute']}**.")
            st.info(f"Highest GSV-linked batch is **{top_gsv_fee['SFDC Code']}** with **₹ {top_gsv_fee['Fees']:,.0f}** fee and **{top_gsv_fee['AOP_GSV']:.2f} Cr** AOP GSV.")
        with o2:
            if wide_spread is not None:
                st.warning(f"Largest fee spread appears in **{wide_spread['Base Program']}**, where min-max fee gap is **₹ {wide_spread['Fee Spread']:,.0f}** across batches.")

    st.download_button(
        "Download program fee analysis",
        data=fee_scope.to_csv(index=False).encode("utf-8"),
        file_name="program_fee_analysis.csv",
        mime="text/csv"
    )


with tab5:
    st.subheader("Advisor")

    cfa, cfb, cfc = st.columns(3)
    with cfa:
        sm_pick = st.multiselect("Advisor SM", sorted(advisor_long["SM"].dropna().astype(str).unique().tolist()) if "SM" in advisor_long.columns else [])
    with cfb:
        advisor_pick = st.multiselect("Advisor Name", sorted(advisor_long["Advisor"].dropna().astype(str).unique().tolist()))
    with cfc:
        advisor_month_pick = st.multiselect("Advisor Month", sorted(advisor_long["MonthLabel"].dropna().astype(str).unique().tolist()))

    advisor_scope = advisor_long.copy()
    if sm_pick and "SM" in advisor_scope.columns:
        advisor_scope = advisor_scope[advisor_scope["SM"].isin(sm_pick)]
    if advisor_pick:
        advisor_scope = advisor_scope[advisor_scope["Advisor"].isin(advisor_pick)]
    if advisor_month_pick:
        advisor_scope = advisor_scope[advisor_scope["MonthLabel"].isin(advisor_month_pick)]

    if advisor_scope.empty:
        st.info("No advisor records available for selected filters.")
    else:
        monthly_aop = filtered.groupby("MonthLabel", as_index=False).agg(
            AOP_Enrollments=("Enrollments", "sum"),
            AOP_Applications=("Applications", "sum"),
            AOP_GSV=("GSV_Cr", "sum")
        )
        monthly_advisor = advisor_scope.groupby("MonthLabel", as_index=False).agg(
            Advisors=("Advisor", "nunique"),
            Advisor_Plan=("Advisor Plan", "sum")
        )
        coverage = monthly_advisor.merge(monthly_aop, on="MonthLabel", how="left")
        coverage["Advisor Plan vs AOP Enrollments"] = np.where(
            coverage["AOP_Enrollments"] > 0,
            coverage["Advisor_Plan"] / coverage["AOP_Enrollments"],
            np.nan
        )

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Advisors", format_int(advisor_scope["Advisor"].nunique()))
        k2.metric("SMs", format_int(advisor_scope["SM"].nunique()) if "SM" in advisor_scope.columns else "0")
        k3.metric("Advisor Plan", format_int(advisor_scope["Advisor Plan"].sum()))
        k4.metric("Avg Plan / Advisor-Month", f"{advisor_scope['Advisor Plan'].mean():.2f}")
        k5.metric("Months Covered", format_int(advisor_scope["MonthLabel"].nunique()))
        k6.metric("Active Records", format_int(len(advisor_scope)))

        st.markdown("### Monthly advisor plan vs AOP enrollments")
        ch1, ch2 = st.columns(2)
        with ch1:
            fig = px.bar(coverage, x="MonthLabel", y="Advisor_Plan", title="Advisor Plan by Month")
            st.plotly_chart(fig, use_container_width=True)
        with ch2:
            fig = px.line(coverage, x="MonthLabel", y="Advisor Plan vs AOP Enrollments", markers=True, title="Advisor Plan vs AOP Enrollment Ratio")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Advisor ↔ Program load mapping (SM and Month)")
        if "SM" in advisor_scope.columns:
            aop_sm_month = filtered.groupby(["Inside Sales SM", "MonthLabel"], as_index=False).agg(
                AOP_Enrollments=("Enrollments", "sum"),
                AOP_Applications=("Applications", "sum"),
                AOP_GSV=("GSV_Cr", "sum"),
                Programs=("Base Program", "nunique"),
                Batches=("SFDC Code", "nunique"),
            )
            aop_sm_month = aop_sm_month.rename(columns={"Inside Sales SM": "SM"})

            advisor_sm_month = advisor_scope.groupby(["SM", "MonthLabel"], as_index=False).agg(
                Advisors=("Advisor", "nunique"),
                Advisor_Plan=("Advisor Plan", "sum"),
                Avg_Advisor_Plan=("Advisor Plan", "mean"),
            )

            sm_mapping = advisor_sm_month.merge(aop_sm_month, on=["SM", "MonthLabel"], how="left")
            sm_mapping["Enrollments per Advisor"] = np.where(sm_mapping["Advisors"] > 0, sm_mapping["AOP_Enrollments"] / sm_mapping["Advisors"], np.nan)
            sm_mapping["Applications per Advisor"] = np.where(sm_mapping["Advisors"] > 0, sm_mapping["AOP_Applications"] / sm_mapping["Advisors"], np.nan)
            sm_mapping["GSV per Advisor"] = np.where(sm_mapping["Advisors"] > 0, sm_mapping["AOP_GSV"] / sm_mapping["Advisors"], np.nan)
            sm_mapping["Advisor Plan vs Enrollments"] = np.where(sm_mapping["AOP_Enrollments"] > 0, sm_mapping["Advisor_Plan"] / sm_mapping["AOP_Enrollments"], np.nan)
            sm_mapping["Advisor Plan vs Applications"] = np.where(sm_mapping["AOP_Applications"] > 0, sm_mapping["Advisor_Plan"] / sm_mapping["AOP_Applications"], np.nan)
            sm_mapping["GSV per Planned Unit"] = np.where(sm_mapping["Advisor_Plan"] > 0, sm_mapping["AOP_GSV"] / sm_mapping["Advisor_Plan"], np.nan)

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Mapped SM-Month Rows", format_int(len(sm_mapping)))
            m2.metric("Mapped Advisors", format_int(sm_mapping["Advisors"].sum()))
            m3.metric("Mapped Enrollments", format_int(sm_mapping["AOP_Enrollments"].sum()))
            m4.metric("Mapped Applications", format_int(sm_mapping["AOP_Applications"].sum()))
            m5.metric("Mapped GSV", format_cr(sm_mapping["AOP_GSV"].sum()))

            map1, map2 = st.columns(2)
            with map1:
                fig = px.bar(
                    sm_mapping.sort_values("AOP_Enrollments", ascending=False).head(20),
                    x="SM", y="Enrollments per Advisor", color="MonthLabel",
                    title="Enrollments per Advisor by SM-Month"
                )
                st.plotly_chart(fig, use_container_width=True)
            with map2:
                fig = px.bar(
                    sm_mapping.sort_values("AOP_GSV", ascending=False).head(20),
                    x="SM", y="GSV per Advisor", color="MonthLabel",
                    title="GSV per Advisor by SM-Month"
                )
                st.plotly_chart(fig, use_container_width=True)

            st.dataframe(sm_mapping.sort_values(["MonthLabel", "AOP_GSV"], ascending=[True, False]), use_container_width=True, hide_index=True)

            st.markdown("### Advisor mapped deep dive")
            sm_map_options = sorted(sm_mapping["SM"].dropna().astype(str).unique().tolist())
            if sm_map_options:
                chosen_sm = st.selectbox("Choose SM for mapped program load", sm_map_options)
                sm_deep = sm_mapping[sm_mapping["SM"].astype(str) == chosen_sm].copy()
                sm_program = filtered[filtered["Inside Sales SM"].astype(str) == chosen_sm].groupby(
                    ["MonthLabel", "Base Program"], as_index=False
                ).agg(
                    Enrollments=("Enrollments", "sum"),
                    Applications=("Applications", "sum"),
                    GSV_Cr=("GSV_Cr", "sum"),
                    Batches=("SFDC Code", "nunique"),
                ).sort_values(["MonthLabel", "GSV_Cr"], ascending=[True, False])

                dp1, dp2 = st.columns(2)
                with dp1:
                    fig = px.line(sm_deep.sort_values("MonthLabel"), x="MonthLabel", y="Enrollments per Advisor", markers=True, title=f"Enrollments per Advisor - {chosen_sm}")
                    st.plotly_chart(fig, use_container_width=True)
                with dp2:
                    fig = px.line(sm_deep.sort_values("MonthLabel"), x="MonthLabel", y="GSV per Advisor", markers=True, title=f"GSV per Advisor - {chosen_sm}")
                    st.plotly_chart(fig, use_container_width=True)

                st.dataframe(sm_program, use_container_width=True, hide_index=True)

                if not sm_deep.empty:
                    top_month = sm_deep.sort_values("GSV per Advisor", ascending=False).iloc[0]
                    st.info(
                        f"For **{chosen_sm}**, the strongest mapped month is **{top_month['MonthLabel']}**, "
                        f"with **{top_month['GSV per Advisor']:.2f} Cr GSV per advisor**, "
                        f"**{top_month['Enrollments per Advisor']:.2f} enrollments per advisor**, and "
                        f"**{int(top_month['Programs'])}** programs in load."
                    )
        else:
            st.info("Advisor ↔ Program load mapping needs an SM column in the advisor file.")

        st.markdown("### Advisor summary")
        group_cols = [c for c in ["SM", "Advisor"] if c in advisor_scope.columns]
        advisor_summary = advisor_scope.groupby(group_cols, as_index=False).agg(
            DOJ=("DOJ", "min") if "DOJ" in advisor_scope.columns else ("Advisor Plan", "size"),
            Months_Covered=("MonthLabel", "nunique"),
            Total_Advisor_Plan=("Advisor Plan", "sum"),
            Avg_Monthly_Plan=("Advisor Plan", "mean"),
            Max_Monthly_Plan=("Advisor Plan", "max"),
        ).sort_values(["Total_Advisor_Plan", "Avg_Monthly_Plan"], ascending=[False, False])

        d1, d2 = st.columns(2)
        with d1:
            fig = px.bar(advisor_summary.head(20), x="Advisor", y="Total_Advisor_Plan", color="SM" if "SM" in advisor_summary.columns else None, title="Top Advisors by Total Plan")
            st.plotly_chart(fig, use_container_width=True)
        with d2:
            if "SM" in advisor_scope.columns:
                sm_summary_adv = advisor_scope.groupby("SM", as_index=False)["Advisor Plan"].sum().sort_values("Advisor Plan", ascending=False)
                fig = px.bar(sm_summary_adv, x="SM", y="Advisor Plan", title="Total Advisor Plan by SM")
                st.plotly_chart(fig, use_container_width=True)

        st.dataframe(advisor_summary, use_container_width=True, hide_index=True)

        st.markdown("### Advisor monthly detail")
        detail_cols = [c for c in ["SM", "Advisor", "DOJ", "Month", "MonthLabel", "Advisor Plan", "Advisor Load Band", "Is Active by Month"] if c in advisor_scope.columns]
        advisor_detail = advisor_scope[detail_cols].copy().sort_values(["Month", "Advisor"])
        st.dataframe(advisor_detail, use_container_width=True, hide_index=True)

        st.markdown("### Deep dive")
        deep_options = ["Advisor"] + (["SM"] if "SM" in advisor_scope.columns else [])
        deep_view = st.selectbox("Advisor deep dive by", deep_options)
        deep_pick = st.selectbox(f"Choose {deep_view}", sorted(advisor_scope[deep_view].dropna().astype(str).unique().tolist()))
        deep_scope = advisor_scope[advisor_scope[deep_view].astype(str) == deep_pick].copy()

        dd1, dd2, dd3, dd4 = st.columns(4)
        dd1.metric("Months Covered", format_int(deep_scope["MonthLabel"].nunique()))
        dd2.metric("Total Plan", format_int(deep_scope["Advisor Plan"].sum()))
        dd3.metric("Avg Monthly Plan", f"{deep_scope['Advisor Plan'].mean():.2f}")
        dd4.metric("Max Monthly Plan", f"{deep_scope['Advisor Plan'].max():.2f}")

        dx1, dx2 = st.columns(2)
        with dx1:
            fig = px.line(deep_scope.sort_values("Month"), x="MonthLabel", y="Advisor Plan", markers=True, title=f"Monthly advisor plan - {deep_pick}")
            st.plotly_chart(fig, use_container_width=True)
        with dx2:
            fig = px.bar(deep_scope.sort_values("Month"), x="MonthLabel", y="Advisor Plan", color="Advisor Load Band", title=f"Advisor load band trend - {deep_pick}")
            st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "Download Advisor analysis",
            data=advisor_detail.to_csv(index=False).encode("utf-8"),
            file_name="advisor_analysis.csv",
            mime="text/csv"
        )

st.markdown("---")
st.markdown("Updated: Program Fee sort logic fixed and Advisor ↔ Program load mapping retained.")
