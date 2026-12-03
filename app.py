"""StintIQ - an interactive, data-aware F1 analytics showcase."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model3_strategy_simulator import (
    CIRCUIT_DEFAULTS,
    CLIFF_PRIORS,
    CircuitProfile,
    StrategySimulator,
    driver_pace_delta,
)


# ---------------------------------------------------------------------------
# App setup and visual system
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "lap_data_raw.csv"
MODEL_PATH = ROOT / "lap_data_model_ready.csv"
MODELS_DIR = ROOT / "models"
MODEL_DEV_DIR = ROOT / "Model Development"
MODEL5_DIR = ROOT / "model5_outputs"

M2_EVAL_PATH = MODELS_DIR / "model2_evaluation.json"
M2_SUMMARY_PATH = MODELS_DIR / "model2_data_summary.json"
M2_CURVES_PATH = MODELS_DIR / "model2_degradation_curves.csv"
M2_CLIFF_PATH = MODELS_DIR / "model2_cliff_estimates.csv"
M2_HOLDOUT_PATH = MODELS_DIR / "model2_holdout_predictions.csv"

M4_META_PATH = MODEL_DEV_DIR / "models" / "model4_metadata.json"
M4_OOF_PATH = MODEL_DEV_DIR / "model4_hazard_oof.csv"
M4_STATUS_PATH = MODEL_DEV_DIR / "lap_status_table.csv"

M5_METRICS_PATH = MODEL5_DIR / "model5_2026_top10_position_metrics.csv"
M5_PROBS_PATH = MODEL5_DIR / "model5_2026_top10_position_probabilities_backtest.csv"
M5_FEATURES_PATH = MODEL5_DIR / "model5_2026_race_features_and_labels.csv"

RED = "#E10600"
INK = "#171923"
MUTED = "#697386"
GRID = "#E8EAF0"
COMPOUND_COLORS = {
    "SOFT": "#E53935",
    "MEDIUM": "#E5A600",
    "HARD": "#7A8797",
    "INTERMEDIATE": "#2E9B75",
    "WET": "#2878C8",
}
TEAM_COLORS = {
    "Red Bull Racing": "#3671C6",
    "Red Bull": "#3671C6",
    "Ferrari": "#E8002D",
    "McLaren": "#FF8000",
    "Mercedes": "#27F4D2",
    "Aston Martin": "#229971",
    "Alpine": "#0093CC",
    "Alpine F1 Team": "#0093CC",
    "Williams": "#64C4FF",
    "Racing Bulls": "#6692FF",
    "RB F1 Team": "#6692FF",
    "Haas F1 Team": "#B6BABD",
    "Kick Sauber": "#52E252",
    "Audi": "#00A19B",
    "Cadillac": "#B7A36A",
    "Cadillac F1 Team": "#B7A36A",
}

st.set_page_config(
    page_title="StintIQ | F1 race analytics",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: #F5F6F8; color: #171923; }
      [data-testid="stHeader"] { background: rgba(245,246,248,.9); }
      [data-testid="stSidebar"] { background: #171923; border-right: 1px solid #292C37; }
      [data-testid="stSidebar"] * { color: #F4F5F7; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label { color: #D9DCE5; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #B8BDCA; }
      [data-testid="stSidebar"] hr { border-color: #343744; }
      [data-testid="stMetric"] { background: #FFFFFF; padding: 18px 20px; border: 1px solid #E7E9EF; border-radius: 14px; box-shadow: 0 3px 12px rgba(23,25,35,.035); }
      [data-testid="stMetricLabel"] { color: #697386; }
      [data-testid="stMetricValue"] { font-family: 'Space Grotesk', sans-serif; color: #171923; }
      div[data-testid="stPlotlyChart"] { background: #FFFFFF; border: 1px solid #E7E9EF; border-radius: 14px; padding: 8px; }
      div[data-testid="stDataFrame"] { border: 1px solid #E7E9EF; border-radius: 12px; overflow: hidden; }
      .hero { background: linear-gradient(115deg, #171923 0%, #252936 65%, #333744 100%); color: #FFFFFF; border-radius: 20px; padding: 30px 34px; margin: 2px 0 22px; position: relative; overflow: hidden; }
      .hero:after { content: ''; position: absolute; right: -40px; top: -90px; width: 320px; height: 320px; border: 1px solid rgba(255,255,255,.10); border-radius: 50%; box-shadow: 0 0 0 28px rgba(255,255,255,.025), 0 0 0 58px rgba(255,255,255,.02); }
      .hero-kicker { color: #FF6B64; text-transform: uppercase; letter-spacing: .16em; font-size: .72rem; font-weight: 700; margin-bottom: 9px; }
      .hero h1 { font-family: 'Space Grotesk', sans-serif; font-size: clamp(2rem, 4vw, 3rem); line-height: 1.05; margin: 0 0 10px; color: #FFFFFF; }
      .hero p { margin: 0; color: #C5C9D3; font-size: 1rem; max-width: 760px; }
      .hero-tag { display: inline-block; margin-top: 18px; padding: 6px 10px; border: 1px solid rgba(255,255,255,.22); border-radius: 99px; color: #E3E5EB; font-size: .72rem; letter-spacing: .06em; text-transform: uppercase; }
      .section-title { font-family: 'Space Grotesk', sans-serif; font-size: 1.18rem; font-weight: 700; color: #171923; margin: 20px 0 4px; }
      .section-copy { color: #697386; font-size: .9rem; margin: 0 0 12px; }
      .surface { background: #FFFFFF; border: 1px solid #E7E9EF; border-radius: 14px; padding: 18px 20px; }
      .status-pill { display: inline-block; border-radius: 99px; padding: 5px 10px; font-weight: 700; font-size: .72rem; letter-spacing: .03em; }
      .status-complete { background: #E9F7F1; color: #15734E; }
      .status-active { background: #FFF0EF; color: #B51B14; }
      .status-explore { background: #FFF5D9; color: #8B6200; }
      .status-planned { background: #EEF1F5; color: #566174; }
      .muted { color: #697386; }
      .small-label { color: #8A91A0; text-transform: uppercase; letter-spacing: .1em; font-size: .68rem; font-weight: 700; }
      .stButton > button, .stDownloadButton > button { border-radius: 10px; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data access: use files in this repository and tolerate missing snapshots.
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read_csv(path_string: str, modified_ns: int) -> pd.DataFrame:
    del modified_ns  # Included in the cache key so a changed local file reloads.
    return pd.read_csv(path_string, low_memory=False)


@st.cache_data(show_spinner=False)
def _read_json(path_string: str, modified_ns: int) -> dict[str, Any]:
    del modified_ns
    return json.loads(Path(path_string).read_text(encoding="utf-8"))


def load_csv(path: Path) -> tuple[pd.DataFrame | None, str | None]:
    if not path.exists():
        return None, None
    try:
        frame = _read_csv(str(path), path.stat().st_mtime_ns)
        return frame, None
    except Exception as exc:  # A broken optional snapshot should not hide the app.
        return None, f"Could not read {path.name}: {exc}"


def load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.exists():
        return None, None
    try:
        payload = _read_json(str(path), path.stat().st_mtime_ns)
        return payload, None
    except Exception as exc:
        return None, f"Could not read {path.name}: {exc}"


def prepare_raw_laps(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    if frame is None:
        return None
    result = frame.copy()
    if "LapTimeSeconds" in result.columns:
        result["LapTimeSeconds"] = pd.to_numeric(result["LapTimeSeconds"], errors="coerce")
    elif "LapTime" in result.columns:
        result["LapTimeSeconds"] = pd.to_timedelta(result["LapTime"], errors="coerce").dt.total_seconds()
    if "LapTimeSeconds" not in result.columns:
        return result

    result = result[result["LapTimeSeconds"].gt(0)].copy()
    if "IsAccurate" in result.columns:
        accurate = result["IsAccurate"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
        result = result[accurate].copy()
    if "TrackStatus" in result.columns:
        result = result[result["TrackStatus"].astype(str).str.strip().eq("1")].copy()
    for pit_column in ("PitInTime", "PitOutTime"):
        if pit_column in result.columns:
            has_pit_time = result[pit_column].notna() & result[pit_column].astype(str).str.strip().ne("")
            result = result[~has_pit_time].copy()

    if {"EventName", "LapTimeSeconds"}.issubset(result.columns):
        reference = result.groupby("EventName")["LapTimeSeconds"].transform("min")
        result["lap_time_delta"] = result["LapTimeSeconds"] - reference
    return result


def numeric_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


raw_df, raw_error = load_csv(RAW_PATH)
model_df, model_error = load_csv(MODEL_PATH)
raw_laps = prepare_raw_laps(raw_df)

m2_eval, _ = load_json(M2_EVAL_PATH)
m2_summary, _ = load_json(M2_SUMMARY_PATH)
m2_curves, _ = load_csv(M2_CURVES_PATH)
m2_cliffs, _ = load_csv(M2_CLIFF_PATH)
m2_holdout, _ = load_csv(M2_HOLDOUT_PATH)

m4_meta, _ = load_json(M4_META_PATH)
m4_oof, _ = load_csv(M4_OOF_PATH)
m4_status, _ = load_csv(M4_STATUS_PATH)

m5_metrics, _ = load_csv(M5_METRICS_PATH)
m5_probs, _ = load_csv(M5_PROBS_PATH)
m5_features, _ = load_csv(M5_FEATURES_PATH)

if model_df is not None:
    model_df = numeric_columns(
        model_df,
        [
            "TyreLife",
            "LapNumber",
            "Stint",
            "lap_time_delta",
            "EstimatedFuelKg",
            "AirTemp",
            "Humidity",
            "TimeGapAhead",
            "lag_1_delta",
            "lag_2_delta",
            "rolling_mean_3_delta",
        ],
    )
    if "EventName" in model_df.columns:
        model_df["EventName"] = model_df["EventName"].astype(str)


def display_event(value: Any) -> str:
    return str(value).replace("_", " ").strip()


def options_for(frame: pd.DataFrame | None, column: str) -> list[str]:
    if frame is None or column not in frame.columns:
        return []
    return sorted(frame[column].dropna().astype(str).unique().tolist())


def frame_for_exploration() -> pd.DataFrame | None:
    if model_df is not None and "lap_time_delta" in model_df.columns:
        return model_df
    if raw_laps is not None and "lap_time_delta" in raw_laps.columns:
        return raw_laps
    return None


@st.cache_resource(show_spinner=False)
def get_strategy_simulator() -> StrategySimulator:
    return StrategySimulator()


def team_color_map(frame: pd.DataFrame, drivers: list[str]) -> dict[str, str]:
    colors: dict[str, str] = {}
    if "Team" not in frame.columns or "Driver" not in frame.columns:
        return colors
    for driver in drivers:
        team = frame.loc[frame["Driver"].astype(str).eq(driver), "Team"].dropna()
        if not team.empty:
            colors[driver] = TEAM_COLORS.get(str(team.iloc[0]), "#697386")
    return colors


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    cleaned = hex_color.lstrip("#")
    return f"rgba({int(cleaned[0:2], 16)},{int(cleaned[2:4], 16)},{int(cleaned[4:6], 16)},{alpha})"


def style_figure(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font=dict(family="DM Sans, sans-serif", color=INK, size=12),
        title=dict(font=dict(family="Space Grotesk, sans-serif", size=16, color=INK)),
        margin=dict(l=24, r=18, t=54, b=28),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor=INK, font_color="white"),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def hero(kicker: str, title: str, subtitle: str, tag: str | None = None) -> None:
    tag_markup = f'<span class="hero-tag">{tag}</span>' if tag else ""
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">{kicker}</div><h1>{title}</h1><p>{subtitle}</p>{tag_markup}</div>',
        unsafe_allow_html=True,
    )


def section(title: str, copy: str | None = None) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if copy:
        st.markdown(f'<div class="section-copy">{copy}</div>', unsafe_allow_html=True)


def show_data_notice() -> None:
    if raw_error or model_error:
        for message in (raw_error, model_error):
            if message:
                st.warning(message)
    if model_df is None and raw_laps is None:
        st.warning("No lap dataset was found. Add `lap_data_model_ready.csv` or `lap_data_raw.csv` beside `app.py` to enable the analysis pages.")


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div style='font-family:Space Grotesk,sans-serif;font-size:1.6rem;font-weight:700;color:white'>STINT<span style='color:#FF514A'>IQ</span></div>", unsafe_allow_html=True)
    st.markdown("<div class='small-label' style='color:#858B99;margin:2px 0 16px'>Formula 1 race analytics</div>", unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "Workspace",
        [
            "Overview",
            "Race Explorer",
            "Telemetry",
            "Stint Lab",
            "Strategy Simulator",
            "Model 01 · Lap Pace",
            "Model 02 · Tire Degradation",
            "Model 04 · SC / VSC Risk",
            "Model 05 · Race Outcomes",
            "Roadmap & Files",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    if model_df is not None:
        st.markdown(f"<div class='small-label'>LOCAL DATA</div><div style='font-size:.9rem;margin:6px 0 12px'>{len(model_df):,} engineered laps</div>", unsafe_allow_html=True)
    elif raw_laps is not None:
        st.markdown(f"<div class='small-label'>LOCAL DATA</div><div style='font-size:.9rem;margin:6px 0 12px'>{len(raw_laps):,} usable raw laps</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='small-label'>LOCAL DATA</div><div style='font-size:.9rem;margin:6px 0 12px'>No lap CSV loaded</div>", unsafe_allow_html=True)

    loaded_models = sum([
        model_df is not None,
        m2_eval is not None or m2_curves is not None,
        True,  # Model 3 simulator is imported directly.
        m4_meta is not None or m4_oof is not None,
        m5_metrics is not None or m5_probs is not None,
    ])
    st.markdown(
        f"<div style='font-size:.75rem;color:#858B99;line-height:1.5'>5-model analytics suite<br>{loaded_models}/5 model views backed by local artifacts.</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
if page == "Overview":
    hero(
        "Race intelligence, built from public data",
        "Read the race. Understand the stint.",
        "StintIQ unifies lap-level pace modeling, tire degradation curves, Safety Car / VSC hazard estimation, Monte Carlo pit strategy simulation, and probabilistic race outcome forecasting in one interactive workspace.",
        "Full 5-model suite",
    )
    show_data_notice()

    events = options_for(model_df if model_df is not None else raw_laps, "EventName")
    drivers = options_for(model_df if model_df is not None else raw_laps, "Driver")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Model-ready laps", f"{len(model_df):,}" if model_df is not None else "—")
    metric_cols[1].metric("Raw lap records", f"{len(raw_df):,}" if raw_df is not None else "—")
    metric_cols[2].metric("Grand Prix covered", f"{len(events)}" if events else "—")
    metric_cols[3].metric("Drivers in data", f"{len(drivers)}" if drivers else "—")

    left, right = st.columns([1.25, 1])
    with left:
        section("Coverage at a glance", "Lap counts by event in the selected local snapshot.")
        source = model_df if model_df is not None else raw_laps
        if source is not None and {"EventName", "Driver"}.issubset(source.columns):
            coverage = source.groupby("EventName").size().rename("Laps").reset_index()
            coverage["Grand Prix"] = coverage["EventName"].map(display_event)
            coverage = coverage.sort_values("Laps", ascending=True)
            fig = px.bar(coverage, x="Laps", y="Grand Prix", orientation="h", color_discrete_sequence=[RED], text="Laps")
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_layout(showlegend=False, xaxis_title="Lap records", yaxis_title="", height=max(340, len(coverage) * 23), margin=dict(l=12, r=44, t=20, b=30))
            st.plotly_chart(style_figure(fig, max(340, len(coverage) * 23)), use_container_width=True)
        else:
            st.info("Event coverage will appear when a lap dataset is available.")

    with right:
        section("Model suite status", "All five StintIQ models are implemented and backed by repository artifacts.")
        m2_mae_txt = f"CatBoost MAE {m2_eval['model2_median_mae_sec']:.3f}s · {m2_eval['q10_q90_coverage_pct']:.1f}% q10–q90" if m2_eval else "CatBoost tire degradation & curves"
        m4_ll_txt = f"LOEO log-loss {m4_meta['loeo_logloss']:.3f} · Brier {m4_meta['loeo_brier']:.3f}" if m4_meta else "Calibrated SC/VSC hazard model"
        m5_mae_txt = f"Avg Top-10 MAE {m5_metrics['ModelPositionMAE'].mean():.2f} pos across {len(m5_metrics)} races" if m5_metrics is not None else "2026 rolling-origin Top-10 probabilities"
        status_rows = [
            ("M1", "Lap pace", "CatBoost MultiQuantile · MAE 0.372s, R² 0.853", "complete", "COMPLETE"),
            ("M2", "Tire degradation", m2_mae_txt, "complete", "COMPLETE"),
            ("M3", "Strategy simulator", "Monte Carlo 1–2 stop optimizer + 5-race backtest", "active", "LIVE SIM"),
            ("M4", "SC / VSC risk", m4_ll_txt, "complete", "COMPLETE"),
            ("M5", "Race outcomes", m5_mae_txt, "complete", "COMPLETE"),
        ]
        for code, name, state, css, badge in status_rows:
            st.markdown(
                f"<div class='surface' style='padding:12px 14px;margin:8px 0;display:flex;align-items:center;gap:12px'>"
                f"<span style='font-family:Space Grotesk,sans-serif;font-weight:700;color:{RED};min-width:28px'>{code}</span>"
                f"<span style='font-weight:700;min-width:132px'>{name}</span><span class='muted' style='font-size:.82rem;flex:1'>{state}</span>"
                f"<span class='status-pill status-{css}'>{badge}</span></div>",
                unsafe_allow_html=True,
            )

    section("How StintIQ works end to end", "Environment models (M1, M2, M4) feed the Monte Carlo Strategy Simulator (M3), alongside pre-race outcome forecasting (M5).")
    flow = st.columns(5)
    flow_items = [
        ("01", "Collect", "FastF1 + OpenF1 race data"),
        ("02", "Prepare", "Clean laps, fuel & stint features"),
        ("03", "Estimate", "Pace (M1), tire wear (M2), SC/VSC (M4)"),
        ("04", "Simulate", "Propagate uncertainty in M3"),
        ("05", "Forecast", "Rank Top-10 race outcomes (M5)"),
    ]
    for col, (number, title, desc) in zip(flow, flow_items):
        with col:
            st.markdown(f"<div class='surface' style='height:126px'><div class='small-label'>{number}</div><div style='font-weight:700;margin:8px 0 3px'>{title}</div><div class='muted' style='font-size:.82rem'>{desc}</div></div>", unsafe_allow_html=True)

    st.caption("All metrics and charts across this workspace are loaded directly from the CSV, JSON, and model artifacts present in the StintIQ repository.")


# ---------------------------------------------------------------------------
# Race Explorer
# ---------------------------------------------------------------------------
elif page == "Race Explorer":
    hero("Explore the data", "Race Explorer", "Filter a Grand Prix, follow driver pace across laps and compare tire compounds using the data already in the repository.", "Historical data")
    show_data_notice()
    explore_df = frame_for_exploration()
    if explore_df is None or "EventName" not in explore_df.columns:
        st.info("Race Explorer needs a lap dataset with an event column.")
    else:
        events = options_for(explore_df, "EventName") or ["No event data"]
        selected_event = st.selectbox("Grand Prix", events, format_func=display_event)
        event_df = explore_df[explore_df["EventName"].astype(str).eq(selected_event)].copy()

        filter_cols = st.columns([1.25, 1, 1])
        available_drivers = options_for(event_df, "Driver")
        with filter_cols[0]:
            selected_drivers = st.multiselect("Drivers", available_drivers, default=available_drivers[: min(5, len(available_drivers))])
        compounds = options_for(event_df, "Compound")
        with filter_cols[1]:
            selected_compounds = st.multiselect("Compounds", compounds, default=compounds)
        with filter_cols[2]:
            lap_values = pd.to_numeric(event_df.get("LapNumber", pd.Series(dtype=float)), errors="coerce").dropna()
            if not lap_values.empty:
                low, high = int(lap_values.min()), int(lap_values.max())
                lap_range = st.slider("Lap range", min_value=low, max_value=max(low, high), value=(low, max(low, high)))
            else:
                lap_range = None

        filtered = event_df.copy()
        if "Driver" in filtered.columns:
            filtered = filtered[filtered["Driver"].astype(str).isin(selected_drivers)]
        if "Compound" in filtered.columns and selected_compounds:
            filtered = filtered[filtered["Compound"].astype(str).isin(selected_compounds)]
        elif "Compound" in filtered.columns and not selected_compounds:
            filtered = filtered.iloc[0:0]
        if lap_range and "LapNumber" in filtered.columns:
            filtered = filtered[filtered["LapNumber"].between(lap_range[0], lap_range[1])]

        metric_cols = st.columns(4)
        metric_cols[0].metric("Laps in view", f"{len(filtered):,}")
        metric_cols[1].metric("Drivers", f"{filtered['Driver'].nunique()}" if "Driver" in filtered.columns else "—")
        metric_cols[2].metric("Tire compounds", f"{filtered['Compound'].nunique()}" if "Compound" in filtered.columns else "—")
        best_delta = pd.to_numeric(filtered.get("lap_time_delta", pd.Series(dtype=float)), errors="coerce").min()
        metric_cols[3].metric("Fastest relative pace", f"{best_delta:.3f}s" if pd.notna(best_delta) else "—")

        section("Pace by lap", "Pace delta is seconds off the event reference; a smaller value is faster.")
        if filtered.empty:
            st.info("No laps match these filters. Widen the lap range or select more drivers and compounds.")
        elif {"LapNumber", "lap_time_delta", "Driver"}.issubset(filtered.columns):
            color_map = team_color_map(filtered, selected_drivers)
            fig = px.line(
                filtered.sort_values("LapNumber"), x="LapNumber", y="lap_time_delta", color="Driver",
                color_discrete_map=color_map or None, markers=False,
                hover_data=[c for c in ["Team", "Compound", "TyreLife", "LapTimeSeconds"] if c in filtered.columns],
                labels={"LapNumber": "Lap", "lap_time_delta": "Pace delta (s)", "Driver": "Driver"},
            )
            fig.update_yaxes(autorange="reversed", title="Pace delta (s) · lower is faster")
            fig.update_layout(xaxis_title="Lap number", height=430)
            st.plotly_chart(style_figure(fig, 430), use_container_width=True)
        else:
            st.info("This snapshot does not contain the columns needed to plot lap pace.")

        tire_tab, compound_tab = st.tabs(["Tire age and pace", "Compound use"])
        with tire_tab:
            section("Tire age and pace", "Observed laps only; see Model 02 for fuel-corrected quantile degradation curves.")
            if {"TyreLife", "lap_time_delta", "Compound"}.issubset(filtered.columns):
                fig_tire = px.scatter(
                    filtered, x="TyreLife", y="lap_time_delta", color="Compound",
                    color_discrete_map=COMPOUND_COLORS, opacity=.58,
                    hover_data=[c for c in ["Driver", "LapNumber", "Team"] if c in filtered.columns],
                    labels={"TyreLife": "Tire age (laps)", "lap_time_delta": "Pace delta (s)"},
                )
                fig_tire.update_layout(height=330, xaxis_title="Tire age (laps)", yaxis_title="Pace delta (s)")
                st.plotly_chart(style_figure(fig_tire, 330), use_container_width=True)
            else:
                st.info("Tire age or compound columns are not present in this snapshot.")
        with compound_tab:
            section("Compound use", "Lap records in the selected view.")
            if {"Driver", "Compound"}.issubset(filtered.columns):
                compound_counts = filtered.groupby(["Driver", "Compound"]).size().rename("Laps").reset_index()
                fig_compound = px.bar(compound_counts, x="Driver", y="Laps", color="Compound", barmode="stack", color_discrete_map=COMPOUND_COLORS)
                fig_compound.update_layout(height=330, xaxis_title="Driver", yaxis_title="Laps")
                st.plotly_chart(style_figure(fig_compound, 330), use_container_width=True)
            else:
                st.info("Driver and compound columns are required for this chart.")

        with st.expander("View filtered lap records"):
            display_columns = [c for c in ["LapNumber", "Driver", "Team", "Compound", "TyreLife", "LapTimeSeconds", "lap_time_delta", "AirTemp", "TrackTemp", "Humidity"] if c in filtered.columns]
            sort_columns = [c for c in ["LapNumber", "Driver"] if c in display_columns]
            lap_table = filtered[display_columns]
            if sort_columns:
                lap_table = lap_table.sort_values(sort_columns)
            st.dataframe(lap_table, use_container_width=True, hide_index=True)
            st.download_button("Download filtered laps", filtered.to_csv(index=False).encode("utf-8"), file_name=f"stintiq_{selected_event}_laps.csv", mime="text/csv")


# ---------------------------------------------------------------------------
# Telemetry: speed-trap and sector measurements present in the raw CSV.
# ---------------------------------------------------------------------------
elif page == "Telemetry":
    hero("FastF1 data view", "Telemetry & sectors", "Compare recorded speed traps and sector pace for a selected event. The local CSV contains lap-level speed measurements; distance-indexed telemetry remains in the research notebooks.", "Raw lap fields")
    show_data_notice()
    if raw_laps is None:
        st.info("Telemetry view needs `lap_data_raw.csv` beside the app.")
    else:
        speed_columns = [column for column in ["SpeedI1", "SpeedI2", "SpeedFL", "SpeedST"] if column in raw_laps.columns]
        sector_columns = [column for column in ["Sector1Time", "Sector2Time", "Sector3Time"] if column in raw_laps.columns]
        if not speed_columns and not sector_columns:
            st.info("No speed-trap or sector-time columns were found in the raw lap file.")
        else:
            tele_events = options_for(raw_laps, "EventName")
            if not tele_events:
                st.info("The raw lap file does not contain event labels.")
            else:
                selected_event = st.selectbox("Grand Prix", tele_events, key="telemetry_event", format_func=display_event)
                event_data = raw_laps[raw_laps["EventName"].astype(str).eq(selected_event)].copy()
                drivers = options_for(event_data, "Driver")
                selected_drivers = st.multiselect("Drivers", drivers, default=drivers[: min(8, len(drivers))], key="telemetry_drivers")
                if "Driver" in event_data.columns:
                    event_data = event_data[event_data["Driver"].astype(str).isin(selected_drivers)]

                for column in speed_columns:
                    event_data[column] = pd.to_numeric(event_data[column], errors="coerce")
                for column in sector_columns:
                    event_data[f"{column}_seconds"] = pd.to_timedelta(event_data[column], errors="coerce").dt.total_seconds()

                metric_cols = st.columns(2)
                metric_cols[0].metric("Laps in view", f"{len(event_data):,}")
                speed_values = event_data[speed_columns].max().dropna() if speed_columns else pd.Series(dtype=float)
                metric_cols[1].metric("Top recorded speed", f"{speed_values.max():.0f} km/h" if not speed_values.empty else "—")

                speed_tab, sector_tab = st.tabs(["Speed traps", "Sector times"])
                with speed_tab:
                    section("Speed-trap comparison", "Average recorded speed by driver and measurement point.")
                    if speed_columns and not event_data.empty:
                        speed_summary = event_data.groupby("Driver")[speed_columns].mean().reset_index().melt(id_vars="Driver", var_name="Measurement", value_name="Speed (km/h)")
                        speed_summary["Measurement"] = speed_summary["Measurement"].replace({"SpeedI1": "Intermediate 1", "SpeedI2": "Intermediate 2", "SpeedFL": "Finish line", "SpeedST": "Start / finish trap"})
                        fig = px.bar(speed_summary, x="Driver", y="Speed (km/h)", color="Measurement", barmode="group", labels={"Driver": "Driver"})
                        fig.update_layout(height=390, yaxis_title="Average speed (km/h)")
                        st.plotly_chart(style_figure(fig, 390), use_container_width=True)
                    else:
                        st.info("No speed-trap readings are available for these filters.")
                with sector_tab:
                    section("Sector pace", "Mean sector duration for the selected drivers.")
                    parsed_sectors = [f"{column}_seconds" for column in sector_columns]
                    if parsed_sectors and not event_data.empty:
                        sector_summary = event_data.groupby("Driver")[parsed_sectors].mean().reset_index().melt(id_vars="Driver", var_name="Sector", value_name="Time (s)")
                        sector_summary["Sector"] = sector_summary["Sector"].replace({"Sector1Time_seconds": "Sector 1", "Sector2Time_seconds": "Sector 2", "Sector3Time_seconds": "Sector 3"})
                        fig = px.bar(sector_summary, x="Driver", y="Time (s)", color="Sector", barmode="group", color_discrete_sequence=["#E10600", "#4B69A8", "#919AAA"])
                        fig.update_layout(height=390, yaxis_title="Average sector time (s)")
                        st.plotly_chart(style_figure(fig, 390), use_container_width=True)
                    else:
                        st.info("No sector timing fields are available for these filters.")

                st.info("Speed-trap and sector summaries are derived from the local raw CSV. Full speed, throttle, brake, gear and distance traces are demonstrated in `FastF1_basics.ipynb`; those channels are not stored as a dataset for this app.")


# ---------------------------------------------------------------------------
# Stint Lab: historical scenario exploration.
# ---------------------------------------------------------------------------
elif page == "Stint Lab":
    hero("Compare observed stints", "Stint Lab", "Explore how historical pace varies with tire age, compound and driver. Every value here is calculated from observed rows in the local dataset.", "Descriptive analysis")
    show_data_notice()
    stint_data = frame_for_exploration()
    required = {"EventName", "Compound", "TyreLife", "lap_time_delta"}
    if stint_data is None or not required.issubset(stint_data.columns):
        st.info("Stint Lab needs event, compound, tire age and pace-delta columns. The current raw snapshot can still be browsed in Race Explorer.")
    else:
        col_a, col_b, col_c = st.columns([1.15, 1, 1])
        events = options_for(stint_data, "EventName") or ["No event data"]
        with col_a:
            selected_event = st.selectbox("Grand Prix", events, key="stint_event", format_func=display_event)
        event_data = stint_data[stint_data["EventName"].astype(str).eq(selected_event)].copy()
        with col_b:
            available_drivers = options_for(event_data, "Driver")
            selected_driver = st.selectbox("Driver", ["All drivers"] + available_drivers, key="stint_driver") if available_drivers else "All drivers"
        with col_c:
            window = st.selectbox("Comparison window", [1, 2, 3], index=1, format_func=lambda n: f"±{n} tire laps")

        if selected_driver != "All drivers" and "Driver" in event_data.columns:
            event_data = event_data[event_data["Driver"].astype(str).eq(selected_driver)]
        event_data = numeric_columns(event_data, ["TyreLife", "lap_time_delta"])
        event_data = event_data.dropna(subset=["TyreLife", "lap_time_delta", "Compound"])
        compounds = options_for(event_data, "Compound")
        if event_data.empty:
            st.info("There are no rows for this selection.")
        else:
            min_age = max(1, int(np.floor(event_data["TyreLife"].min())))
            max_age = max(min_age, int(np.ceil(event_data["TyreLife"].max())))
            target_age = st.slider("Tire age to inspect", min_value=min_age, max_value=max_age, value=min(max(min_age + 8, min_age), max_age), key="stint_target_age")
            band = event_data[event_data["TyreLife"].between(target_age - window, target_age + window)]
            comparison = band.groupby("Compound").agg(
                MedianDelta=("lap_time_delta", "median"),
                Laps=("lap_time_delta", "size"),
                MedianTyreAge=("TyreLife", "median"),
            ).reindex(compounds).dropna(subset=["MedianDelta"]).reset_index()

            top = st.columns(3)
            top[0].metric("Selected tire age", f"{target_age} laps")
            top[1].metric("Observed laps in window", f"{len(band):,}")
            if not comparison.empty:
                quickest = comparison.sort_values("MedianDelta").iloc[0]
                top[2].metric("Lowest median delta", f"{quickest['MedianDelta']:.3f}s", str(quickest["Compound"]))
            else:
                top[2].metric("Lowest median delta", "—")

            profile_tab, compound_tab = st.tabs(["Observed degradation profile", "Compound comparison"])
            with profile_tab:
                section("Observed degradation profile", "Median pace delta by tire age. Each point summarizes the selected event and driver scope.")
                curve = event_data.groupby(["Compound", "TyreLife"], as_index=False).agg(
                    MedianDelta=("lap_time_delta", "median"), Laps=("lap_time_delta", "size")
                )
                fig = px.line(curve, x="TyreLife", y="MedianDelta", color="Compound", markers=True, color_discrete_map=COMPOUND_COLORS, hover_data=["Laps"], labels={"TyreLife": "Tire age (laps)", "MedianDelta": "Median pace delta (s)"})
                fig.add_vline(x=target_age, line_dash="dot", line_color=RED, annotation_text=f"Age {target_age}", annotation_position="top")
                fig.update_layout(height=390, xaxis_title="Tire age (laps)", yaxis_title="Median pace delta (s)")
                st.plotly_chart(style_figure(fig, 390), use_container_width=True)
            with compound_tab:
                section("Compound comparison", f"Median pace in a ±{window}-lap window around tire age {target_age}.")
                if comparison.empty:
                    st.info("No compound has observations in this tire-age window. Try another age.")
                else:
                    fig = px.bar(comparison.sort_values("MedianDelta"), x="MedianDelta", y="Compound", orientation="h", color="Compound", color_discrete_map=COMPOUND_COLORS, text="MedianDelta", hover_data=["Laps", "MedianTyreAge"])
                    fig.update_traces(texttemplate="%{text:.3f}s", textposition="outside", cliponaxis=False)
                    fig.update_layout(showlegend=False, height=330, xaxis_title="Median pace delta (s)", yaxis_title="")
                    st.plotly_chart(style_figure(fig, 330), use_container_width=True)
                    st.dataframe(comparison.rename(columns={"MedianDelta": "Median Δ (s)", "MedianTyreAge": "Median tire age", "Laps": "Laps"}).round(3), use_container_width=True, hide_index=True)

            st.info("This is a historical comparison of observed laps. For fuel-corrected quantile degradation curves, see Model 02 · Tire Degradation.")


# ---------------------------------------------------------------------------
# Strategy Simulator (Model 03)
# ---------------------------------------------------------------------------
elif page == "Strategy Simulator":
    hero(
        "Model 03 · Decision support",
        "Strategy Simulator",
        "Compare dry one-stop and two-stop plans with Model 1 pace benchmarks, Model 2 tire-degradation uncertainty, pit-stop variation, and Model 4 Safety Car / VSC risk.",
        "Monte Carlo optimizer",
    )
    if model_df is None:
        st.warning("Model 1 pace benchmarks are unavailable. Add lap_data_model_ready.csv to calculate driver pace deltas.")
    if raw_df is None:
        st.warning("Raw event laps are unavailable. Circuit defaults will be used until lap_data_raw.csv is available.")

    raw_source = raw_df if raw_df is not None else RAW_PATH
    driver_source = model_df if model_df is not None else raw_df
    driver_options = options_for(driver_source, "Driver")
    if not driver_options:
        driver_options = ["NOR"]
    default_driver = "NOR" if "NOR" in driver_options else driver_options[0]
    default_driver_index = driver_options.index(default_driver)
    circuit_options = list(CIRCUIT_DEFAULTS)
    default_circuit = "Bahrain" if "Bahrain" in circuit_options else circuit_options[0]

    with st.form("model3_strategy_form"):
        circuit_col, driver_col = st.columns(2)
        with circuit_col:
            selected_circuit = st.selectbox("Circuit", circuit_options, index=circuit_options.index(default_circuit), key="m3_circuit")
        with driver_col:
            selected_driver = st.selectbox("Driver", driver_options, index=default_driver_index, key="m3_driver")

        circuit_reference = CircuitProfile.from_raw_data(raw_source, selected_circuit)
        control_cols = st.columns([1.15, 1, 1.3])
        with control_cols[0]:
            stop_choice = st.radio("Maximum pit stops", ["1 stop only", "Up to 2 stops"], index=1, horizontal=True, key="m3_stops")
        with control_cols[1]:
            n_sims = st.slider("Monte Carlo runs", min_value=500, max_value=2000, value=1000, step=250, key="m3_iterations")
        with control_cols[2]:
            track_temp = st.slider(
                "Track temperature (°C)", min_value=15.0, max_value=50.0,
                value=float(np.clip(circuit_reference.track_temp, 15.0, 50.0)), step=0.5,
                key=f"m3_track_temp_{selected_circuit}",
            )
        run_simulation = st.form_submit_button("Run Simulation", type="primary", use_container_width=True)

    if run_simulation:
        team = None
        team_source = model_df if model_df is not None else raw_df
        if team_source is not None and {"Driver", "Team"}.issubset(team_source.columns):
            teams = team_source.loc[team_source["Driver"].astype(str).str.upper().eq(selected_driver.upper()), "Team"].dropna()
            if not teams.empty:
                team = str(teams.mode().iloc[0])
        pace_delta = driver_pace_delta(
            model_df if model_df is not None else pd.DataFrame(),
            selected_driver,
            team=team,
        )
        profile = CircuitProfile.from_raw_data(raw_source, selected_circuit)
        profile.track_temp = float(track_temp)
        profile.driver_delta_seconds = pace_delta
        max_stops = 1 if stop_choice == "1 stop only" else 2
        simulator = get_strategy_simulator()
        try:
            with st.spinner("Simulating candidate strategies across shared race scenarios…"):
                started = time.perf_counter()
                plans = simulator.optimize(
                    profile,
                    max_stops=max_stops,
                    n_sims=int(n_sims),
                    top_k=3,
                    driver=selected_driver,
                    team=team or "UNK",
                )
                elapsed = time.perf_counter() - started
            st.session_state["model3_last_run"] = {
                "circuit": selected_circuit,
                "driver": selected_driver,
                "profile": profile,
                "plans": plans,
                "n_sims": int(n_sims),
                "elapsed": elapsed,
                "m2_catboost": simulator.deg_bridge.has_catboost,
                "m4_joblib": simulator.hazard_bridge.has_joblib,
            }
        except Exception as exc:
            st.error(f"Strategy simulation could not complete: {exc}")

    last_run = st.session_state.get("model3_last_run")
    if last_run:
        plans = last_run["plans"]
        profile = last_run["profile"]
        section(
            f"{last_run['circuit']} · {last_run['driver']}",
            f"{last_run['n_sims']:,} shared Monte Carlo scenarios · completed in {last_run['elapsed']:.2f}s",
        )
        card_cols = st.columns(3)
        for col, plan in zip(card_cols, plans):
            with col:
                st.markdown(f"<div class='surface' style='height:100%'><div class='small-label'>{plan['label']}</div><div style='font-weight:700;margin:8px 0 12px'>{plan['strategy_summary']}</div></div>", unsafe_allow_html=True)
                st.metric("Expected race time", f"{plan['mean_time']:,.1f}s")
                st.metric("Downside · q90", f"{plan['q90_time']:,.1f}s", f"{plan['q90_time'] - plan['mean_time']:+.1f}s from mean")
                st.metric("Race-time σ", f"{plan['std_time']:.2f}s")
                st.metric("SC/VSC pit opportunity", f"{plan['sc_benefit_pct']:.1f}%")
                if plan["has_cliff_warning"]:
                    st.warning("Tire cliff warning: at least one stint exceeds its Model 2 cliff lap.")
                else:
                    st.success("All stints are within the empirical tire limits.")

        st.caption(
            "Model 1 driver delta is estimated from the selected driver's event-balanced historical pace-delta benchmark. "
            + ("Model 2 CatBoost artifact loaded." if last_run["m2_catboost"] else "Model 2 parametric fallback active (CatBoost is not installed in this runtime).")
            + (" Model 4 hazard artifact loaded." if last_run["m4_joblib"] else " Model 4 constant-hazard fallback active because its artifact could not be loaded.")
        )

        colors_by_plan = [RED, "#3766A5", "#238A78"]
        section("Strategy timeline", "Stint lengths and compound changes; red markers show stints beyond their cliff threshold.")
        gantt = go.Figure()
        for plan_index, plan in enumerate(plans):
            for stint in plan["strategy"].stints:
                compound = stint.compound.upper()
                gantt.add_trace(go.Bar(
                    x=[stint.length],
                    y=[plan["label"]],
                    base=[stint.start_lap - 1],
                    orientation="h",
                    name=compound,
                    legendgroup=compound,
                    showlegend=not any(
                        trace.name == compound and trace.showlegend for trace in gantt.data
                    ),
                    marker=dict(color=COMPOUND_COLORS.get(compound, colors_by_plan[plan_index]), line=dict(color="white", width=1)),
                    text=[f"{compound[0]} · {stint.length}L"],
                    textposition="inside",
                    hovertemplate=f"{compound}<br>Lap {stint.start_lap}–{stint.end_lap}<extra>{plan['label']}</extra>",
                ))
                if stint.exceeds_cliff:
                    gantt.add_trace(go.Scatter(
                        x=[stint.start_lap - 1 + stint.cliff_lap], y=[plan["label"]],
                        mode="markers", marker=dict(symbol="x", size=12, color=RED, line=dict(width=2)),
                        name="Cliff exceeded", legendgroup="cliff", showlegend=not any(t.name == "Cliff exceeded" for t in gantt.data),
                        hovertemplate=f"{compound} cliff at tire age {stint.cliff_lap}<extra></extra>",
                    ))
        gantt.update_layout(barmode="overlay", height=300, xaxis_title="Race lap", yaxis_title="", xaxis=dict(range=[0, profile.total_laps + 1]), legend_title="Compound")
        st.plotly_chart(style_figure(gantt, 300), use_container_width=True)

        section("Cumulative time delta fan chart", "Plan B and Plan C are compared with Plan A using matched Monte Carlo scenarios.")
        baseline_samples = plans[0]["lap_time_samples"]
        cumulative_baseline = np.cumsum(baseline_samples, axis=1)
        lap_axis = np.arange(1, profile.total_laps + 1)
        fan = go.Figure()
        for plan_index, plan in enumerate(plans):
            deltas = np.cumsum(plan["lap_time_samples"], axis=1) - cumulative_baseline
            q10, median, q90 = np.percentile(deltas, [10, 50, 90], axis=0)
            color = colors_by_plan[plan_index]
            fan.add_trace(go.Scatter(x=lap_axis, y=q90, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fan.add_trace(go.Scatter(x=lap_axis, y=q10, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=hex_to_rgba(color, 0.13), name=f"{plan['label']} · q10–q90", hovertemplate="Lap %{x}<br>Δ %{y:.1f}s<extra></extra>"))
            fan.add_trace(go.Scatter(x=lap_axis, y=median, mode="lines", line=dict(color=color, width=2.5), name=f"{plan['label']} · median", hovertemplate="Lap %{x}<br>Median Δ %{y:.1f}s<extra></extra>"))
        fan.add_hline(y=0, line_dash="dot", line_color="#697386")
        fan.update_layout(height=390, xaxis_title="Race lap", yaxis_title="Cumulative time delta vs Plan A (s)")
        st.plotly_chart(style_figure(fan, 390), use_container_width=True)

        section("Plan A tire degradation curves", "Model 2 q10/q50/q90 pace-loss trajectories reset at each new stint.")
        pace_curve = go.Figure()
        for stint in plans[0]["stint_trajectories"]:
            compound = stint["compound"]
            color = COMPOUND_COLORS.get(compound, RED)
            age = stint["age"]
            pace_curve.add_trace(go.Scatter(x=age, y=stint["q90"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            pace_curve.add_trace(go.Scatter(x=age, y=stint["q10"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor=hex_to_rgba(color, 0.12), name=f"Stint {stint['stint_number']} {compound} · q10–q90"))
            pace_curve.add_trace(go.Scatter(x=age, y=stint["q50"], mode="lines+markers", line=dict(color=color, width=2.5), name=f"Stint {stint['stint_number']} {compound} · q50"))
            cliff = CLIFF_PRIORS.get(compound, 22)
            if cliff <= int(age[-1]):
                pace_curve.add_vline(x=cliff, line_dash="dot", line_color=RED, opacity=0.65, annotation_text=f"{compound} cliff L{cliff}", annotation_position="top")
        pace_curve.update_layout(height=380, xaxis_title="Tire age within stint (laps)", yaxis_title="Predicted pace loss Δdeg (s)")
        st.plotly_chart(style_figure(pace_curve, 380), use_container_width=True)
    else:
        st.info("Choose a circuit and driver, then run the simulation to see the strategy plans and charts.")


# ---------------------------------------------------------------------------
# Model 01: Lap Pace
# ---------------------------------------------------------------------------
elif page == "Model 01 · Lap Pace":
    hero(
        "Model 01 · Environment model",
        "Lap pace regression",
        "A cross-event pace-delta benchmark with group holdout validation and quantile uncertainty. Results below are recorded from `Model Development/Model1_LapTime.ipynb`.",
        "Notebook benchmark",
    )

    metric_cols = st.columns(4)
    metric_cols[0].metric("CatBoost MAE", "0.372 s", "median quantile")
    metric_cols[1].metric("RMSE", "0.593 s")
    metric_cols[2].metric("R²", "0.853")
    metric_cols[3].metric("Lift over AR(1)", "+8.9%", "MAE reduction")

    st.markdown("<div class='surface' style='border-left:4px solid #E10600;margin:10px 0 18px'><strong>What is being predicted?</strong><br><span class='muted'>The notebook models pace delta: lap time minus the event reference. This makes pace deviations comparable across short and long circuits.</span></div>", unsafe_allow_html=True)

    benchmark = pd.DataFrame([
        {"Model": "CatBoost · MultiQuantile", "MAE (s)": 0.372085, "RMSE (s)": 0.592579, "R²": 0.853108},
        {"Model": "XGBoost", "MAE (s)": 0.390731, "RMSE (s)": 0.591545, "R²": 0.853620},
        {"Model": "Random Forest", "MAE (s)": 0.396390, "RMSE (s)": 0.600958, "R²": 0.848925},
        {"Model": "AR(1) persistence", "MAE (s)": 0.408367, "RMSE (s)": 0.670505, "R²": 0.811935},
        {"Model": "Lasso", "MAE (s)": 0.411691, "RMSE (s)": 0.626141, "R²": 0.835998},
        {"Model": "Elastic Net", "MAE (s)": 0.413925, "RMSE (s)": 0.622217, "R²": 0.838047},
        {"Model": "Ridge", "MAE (s)": 0.431180, "RMSE (s)": 0.628249, "R²": 0.834892},
    ]).sort_values("MAE (s)", ascending=True)

    benchmark_tab, validation_tab = st.tabs(["Benchmark results", "Validation design"])
    with benchmark_tab:
        section("Held-out benchmark", "Lower MAE is better. The notebook uses event-grouped training and test sets.")
        colors = [RED if "CatBoost" in name else "#A7AFBD" for name in benchmark["Model"]]
        fig = go.Figure(go.Bar(x=benchmark["MAE (s)"], y=benchmark["Model"], orientation="h", marker_color=colors, text=benchmark["MAE (s)"], texttemplate="%{text:.3f}s", textposition="outside", cliponaxis=False))
        fig.add_vline(x=.30, line_dash="dash", line_color="#2E9B75", annotation_text="Engineering goal · 0.30s", annotation_position="top")
        fig.update_layout(showlegend=False, height=370, xaxis_title="Mean absolute error (seconds)", yaxis_title="")
        st.plotly_chart(style_figure(fig, 370), use_container_width=True)
    with validation_tab:
        section("Validation design", "Entire events are held out to evaluate transfer to unseen circuits.")
        st.markdown("""
        <div class='surface'>
          <div class='small-label'>Group holdout · notebook run</div>
          <div style='display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:14px'>
            <div><div style='font-size:1.5rem;font-weight:700'>12</div><div class='muted'>training events</div></div>
            <div><div style='font-size:1.5rem;font-weight:700'>5</div><div class='muted'>held-out events</div></div>
            <div><div style='font-size:1.5rem;font-weight:700'>10,524</div><div class='muted'>training laps</div></div>
            <div><div style='font-size:1.5rem;font-weight:700'>4,669</div><div class='muted'>test laps</div></div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<div style='margin-top:12px'><strong>Reported held-out events</strong><br><span class='muted'>Australia · Austria · Belgium · Japan · Singapore</span></div>", unsafe_allow_html=True)

    section("Uncertainty check", "The q10–q90 interval targets 80% coverage; the notebook reports 72.9% on the test set.")
    coverage_col, note_col = st.columns([.38, 1])
    coverage_col.metric("Empirical interval coverage", "72.9%", "7.1 percentage points below nominal")
    with note_col:
        st.warning("The interval is slightly under-covering in the recorded evaluation. In Model 3, driver-level historical pace deltas from `lap_data_model_ready.csv` supply the baseline pace benchmark.")

    with st.expander("Full benchmark table"):
        st.dataframe(benchmark.round(3), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Model 02: Tire Degradation
# ---------------------------------------------------------------------------
elif page == "Model 02 · Tire Degradation":
    hero(
        "Model 02 · Environment model",
        "Tire degradation & cliff analysis",
        "Fuel-corrected quantile pace-loss modeling across compounds and circuits, feeding uncertainty trajectories directly into the Strategy Simulator.",
        "CatBoost MultiQuantile + Curves",
    )

    if m2_eval is None and m2_curves is None:
        st.warning("Model 2 artifacts were not found in `models/`. Run `Model Development/model2_tire_deg.ipynb` to generate them.")
    else:
        metric_cols = st.columns(4)
        if m2_eval:
            metric_cols[0].metric("Model 2 Median MAE", f"{m2_eval['model2_median_mae_sec']:.3f} s", f"{m2_eval['model2_median_mae_sec'] - m2_eval['zero_tire_effect_mae_sec']:+.3f}s vs zero-deg")
            metric_cols[1].metric("Median RMSE", f"{m2_eval['model2_median_rmse_sec']:.3f} s")
            metric_cols[2].metric("q10–q90 coverage", f"{m2_eval['q10_q90_coverage_pct']:.1f}%", "target 80.0%")
        else:
            metric_cols[0].metric("Model 2 Median MAE", "—")
            metric_cols[1].metric("Median RMSE", "—")
            metric_cols[2].metric("q10–q90 coverage", "—")
        if m2_summary:
            metric_cols[3].metric("Modeled stints", f"{m2_summary['stints']:,}", f"{m2_summary['after_event_outlier_guardrail']:,} laps · {m2_summary['circuits']} circuits")
        else:
            metric_cols[3].metric("Modeled stints", "—")

        curves_tab, bench_tab, cliff_tab = st.tabs(["Degradation curves", "Per-compound benchmark", "Cliff & holdout diagnostics"])

        with curves_tab:
            section("Predicted tire pace loss by circuit", "q10 / q50 / q90 pace loss relative to tire age 5 across dry compounds.")
            if m2_curves is not None and not m2_curves.empty:
                circuits = options_for(m2_curves, "CircuitName")
                ctrl_a, ctrl_b = st.columns([1, 1.4])
                with ctrl_a:
                    default_idx = circuits.index("Bahrain") if "Bahrain" in circuits else 0
                    selected_circuit = st.selectbox("Circuit", circuits, index=default_idx, key="m2_circuit")
                circuit_curves = m2_curves[m2_curves["CircuitName"].astype(str).eq(selected_circuit)].copy()
                avail_compounds = options_for(circuit_curves, "Compound")
                with ctrl_b:
                    selected_compounds = st.multiselect("Compounds", avail_compounds, default=avail_compounds, key="m2_compounds")
                circuit_curves = circuit_curves[circuit_curves["Compound"].astype(str).isin(selected_compounds)].sort_values(["Compound", "TyreLife"])

                if not circuit_curves.empty:
                    fig = go.Figure()
                    for comp in selected_compounds:
                        sub = circuit_curves[circuit_curves["Compound"].astype(str).eq(comp)]
                        if sub.empty:
                            continue
                        color = COMPOUND_COLORS.get(comp, RED)
                        fig.add_trace(go.Scatter(x=sub["TyreLife"], y=sub["PaceLossQ90Sec"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                        fig.add_trace(go.Scatter(
                            x=sub["TyreLife"], y=sub["PaceLossQ10Sec"], mode="lines", line=dict(width=0),
                            fill="tonexty", fillcolor=hex_to_rgba(color, 0.12),
                            name=f"{comp} · q10–q90", hoverinfo="skip",
                        ))
                        fig.add_trace(go.Scatter(
                            x=sub["TyreLife"], y=sub["PaceLossQ50Sec"], mode="lines+markers",
                            line=dict(color=color, width=2.5), marker=dict(size=4),
                            name=f"{comp} · q50",
                            hovertemplate=f"{comp}<br>Age %{{x}}L<br>q50: %{{y:+.3f}}s<extra></extra>",
                        ))
                    fig.add_hline(y=0, line_dash="dot", line_color=MUTED)
                    fig.update_layout(height=410, xaxis_title="Tire age (laps)", yaxis_title="Predicted pace loss vs age 5 (s)")
                    st.plotly_chart(style_figure(fig, 410), use_container_width=True)

                    summary_tbl = circuit_curves.groupby("Compound", as_index=False).agg(
                        TrackTempC=("TrackTempReferenceC", "first"),
                        Stints=("NStints", "first"),
                        Laps=("NLaps", "first"),
                        MaxObservedAge=("ObservedAgeMax", "first"),
                        MaxQ50LossSec=("PaceLossQ50Sec", "max"),
                    )
                    st.dataframe(summary_tbl.round(3), use_container_width=True, hide_index=True)
                else:
                    st.info("Select at least one compound to display degradation curves.")
            else:
                st.info("`models/model2_degradation_curves.csv` is not available.")

        with bench_tab:
            section("Stint-holdout benchmark by compound", "Model 2 outperforms both zero-effect and linear/quadratic baselines across every dry compound.")
            if m2_eval and "per_compound" in m2_eval:
                rows = []
                for comp, stats in m2_eval["per_compound"].items():
                    rows.append({
                        "Compound": comp,
                        "Test laps": stats["test_laps"],
                        "Test stints": stats["test_stints"],
                        "Zero-effect MAE (s)": stats["zero_tire_effect_mae_sec"],
                        "Linear/Quad MAE (s)": stats["linear_quadratic_tire_mae_sec"],
                        "Model 2 MAE (s)": stats["model2_median_mae_sec"],
                        "q10–q90 Coverage (%)": stats["q10_q90_coverage_pct"],
                    })
                comp_df = pd.DataFrame(rows)
                melted = comp_df.melt(
                    id_vars="Compound",
                    value_vars=["Zero-effect MAE (s)", "Linear/Quad MAE (s)", "Model 2 MAE (s)"],
                    var_name="Estimator",
                    value_name="MAE (s)",
                )
                fig_bench = px.bar(
                    melted, x="Compound", y="MAE (s)", color="Estimator", barmode="group",
                    color_discrete_sequence=["#A7AFBD", "#4B69A8", RED], text_auto=".3f",
                )
                fig_bench.update_layout(height=360, yaxis_title="Held-out MAE (s)")
                st.plotly_chart(style_figure(fig_bench, 360), use_container_width=True)
                st.dataframe(comp_df.round(3), use_container_width=True, hide_index=True)
                if m2_eval.get("warning"):
                    st.caption(m2_eval["warning"])
            else:
                st.info("Per-compound metrics are unavailable.")

        with cliff_tab:
            section("Empirical cliff detection", "Segmented BIC and bootstrap checks on the 17-event dataset.")
            if m2_cliffs is not None and not m2_cliffs.empty:
                st.dataframe(m2_cliffs.round(3), use_container_width=True, hide_index=True)
                st.info("No statistically reliable universal cliff breakpoint was detected via BIC/bootstrap on the 17-race sample, so Model 3 pairs Model 2 degradation curves with conservative empirical cliff priors for warning flags.")
            if m2_holdout is not None and not m2_holdout.empty:
                section("Holdout residual accuracy", "Observed tire residual vs Model 2 median prediction on held-out stints.")
                sample = m2_holdout.sample(min(1500, len(m2_holdout)), random_state=42)
                fig_sc = px.scatter(
                    sample, x="PredictedQ50Sec", y="ActualTireResidualSec", color="Compound",
                    color_discrete_map=COMPOUND_COLORS, opacity=0.45,
                    hover_data=["CircuitName", "Driver", "TyreLife"],
                    labels={"PredictedQ50Sec": "Predicted q50 (s)", "ActualTireResidualSec": "Actual residual (s)"},
                )
                lo = float(min(sample["PredictedQ50Sec"].min(), sample["ActualTireResidualSec"].min()))
                hi = float(max(sample["PredictedQ50Sec"].max(), sample["ActualTireResidualSec"].max()))
                fig_sc.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dot", color=INK), name="Perfect fit"))
                fig_sc.update_layout(height=370)
                st.plotly_chart(style_figure(fig_sc, 370), use_container_width=True)


# ---------------------------------------------------------------------------
# Model 04: Safety Car / VSC Risk
# ---------------------------------------------------------------------------
elif page == "Model 04 · SC / VSC Risk":
    hero(
        "Model 04 · Environment model",
        "Safety Car & VSC hazard risk",
        "Discrete-time lap hazard estimation for race neutralizations using calibrated regularized logistic regression, serialized as `model4_sc_vsc.joblib` and integrated into the Strategy Simulator.",
        "Calibrated hazard model",
    )

    if m4_meta is None and m4_oof is None:
        st.warning("Model 4 artifacts were not found under `Model Development/`.")
    else:
        metric_cols = st.columns(4)
        if m4_meta:
            metric_cols[0].metric("Primary model", str(m4_meta.get("primary_model", "LR")))
            metric_cols[1].metric("LOEO Log-Loss", f"{m4_meta['loeo_logloss']:.3f}", f"Brier {m4_meta['loeo_brier']:.4f}")
            metric_cols[2].metric("LOEO Brier Skill", f"{m4_meta['loeo_bss']:+.4f}")
            metric_cols[3].metric("Labeled at-risk laps", f"{m4_meta['n_at_risk_laps']:,}", f"{m4_meta['n_onsets']} onsets · {m4_meta['n_events']} events")
        else:
            for col in metric_cols:
                col.metric("Metric", "—")

        hazard_tab, params_tab = st.tabs(["Out-of-fold hazard curves", "Neutralization parameters & features"])

        with hazard_tab:
            section("Leave-one-event-out hazard & remaining-race risk", "Per-lap neutralization onset probability and cumulative remaining-race risk across evaluated races.")
            if m4_oof is not None and not m4_oof.empty:
                oof_events = options_for(m4_oof, "EventName")
                selected_oof_event = st.selectbox("Evaluated event", oof_events, format_func=display_event, key="m4_event")
                ev = m4_oof[m4_oof["EventName"].astype(str).eq(selected_oof_event)].sort_values("LapNumber")

                col_left, col_right = st.columns(2)
                with col_left:
                    fig_h = go.Figure()
                    fig_h.add_trace(go.Scatter(
                        x=ev["LapNumber"], y=ev["hazard_oof"] * 100.0, mode="lines+markers",
                        line=dict(color=RED, width=2.5), marker=dict(size=4), name="Per-lap hazard (%)",
                    ))
                    onsets = ev[ev["y_any"] == 1]["LapNumber"].tolist()
                    for lap in onsets:
                        fig_h.add_vline(x=lap, line_dash="dash", line_color="#171923", annotation_text=f"Onset L{int(lap)}", annotation_position="top")
                    fig_h.update_layout(height=360, title="Per-lap hazard rate (%)", xaxis_title="Lap number", yaxis_title="Hazard probability (%)")
                    st.plotly_chart(style_figure(fig_h, 360), use_container_width=True)

                with col_right:
                    fig_r = go.Figure()
                    fig_r.add_trace(go.Scatter(
                        x=ev["LapNumber"], y=ev["p_event_remaining_oof"] * 100.0, mode="lines",
                        fill="tozeroy", fillcolor=hex_to_rgba("#3766A5", 0.14),
                        line=dict(color="#3766A5", width=2.5), name="P(event in remaining laps)",
                    ))
                    for lap in onsets:
                        fig_r.add_vline(x=lap, line_dash="dash", line_color="#171923")
                    fig_r.update_layout(height=360, title="Probability of ≥1 neutralization remaining", xaxis_title="Lap number", yaxis_title="Remaining-race probability (%)")
                    st.plotly_chart(style_figure(fig_r, 360), use_container_width=True)

                if m4_status is not None and not m4_status.empty:
                    ev_status = m4_status[m4_status["EventName"].astype(str).eq(selected_oof_event)]
                    if not ev_status.empty:
                        with st.expander("View lap status table for this event"):
                            st.dataframe(ev_status, use_container_width=True, hide_index=True)
            else:
                st.info("`Model Development/model4_hazard_oof.csv` is not available.")

        with params_tab:
            if m4_meta:
                col_a, col_b = st.columns(2)
                with col_a:
                    section("Neutralization dynamics", "Empirical duration and pace-ratio parameters exported to Model 3.")
                    vsc_durations = m4_meta.get("duration_vsc", [])
                    vsc_pace = (m4_meta.get("pace_ratio") or {}).get("VSC") or {}
                    p_sc = float(m4_meta.get("p_sc_given_event", 0.2)) * 100.0
                    st.markdown(
                        f"""
                        <div class='surface'>
                          <div class='small-label'>Exported simulator parameters</div>
                          <div style='display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:12px'>
                            <div><div style='font-size:1.35rem;font-weight:700'>{np.mean(vsc_durations):.1f} laps</div><div class='muted'>Mean VSC duration ({len(vsc_durations)} spells)</div></div>
                            <div><div style='font-size:1.35rem;font-weight:700'>{p_sc:.0f}% / {100 - p_sc:.0f}%</div><div class='muted'>SC vs VSC prior split</div></div>
                            <div><div style='font-size:1.35rem;font-weight:700'>{vsc_pace.get('median', 1.07):.3f}×</div><div class='muted'>Median VSC lap-time ratio</div></div>
                            <div><div style='font-size:1.35rem;font-weight:700'>{vsc_pace.get('q10', 1.0):.2f}–{vsc_pace.get('q90', 1.29):.2f}×</div><div class='muted'>q10–q90 VSC pace ratio</div></div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with col_b:
                    section("Engineered feature groups", f"{len(m4_meta.get('features', []))} total pre-lap features across 6 groups.")
                    fg = m4_meta.get("feature_groups", {})
                    fg_rows = [{"Group": grp.title(), "Count": len(cols), "Features": ", ".join(cols)} for grp, cols in fg.items()]
                    st.dataframe(pd.DataFrame(fg_rows), use_container_width=True, hide_index=True)

                st.warning(
                    "Honest sample-size note: reliable track-status labeling currently covers 3 events (171 at-risk laps, 6 VSC onsets). "
                    "Strong L2 regularization (C = 0.003) keeps the calibrated hazard conservative and well-behaved inside Model 3 Monte Carlo rollouts."
                )


# ---------------------------------------------------------------------------
# Model 05: Race Outcomes
# ---------------------------------------------------------------------------
elif page == "Model 05 · Race Outcomes":
    hero(
        "Model 05 · Race outcome forecasting",
        "Top-10 finish position probabilities",
        "Rolling-origin 2026 season backtest predicting full P1–P22 finish distributions, win probabilities, and podium probabilities for Top-10 qualifiers.",
        "2026 rolling backtest",
    )

    if m5_metrics is None or m5_probs is None:
        st.warning("Model 5 outputs were not found in `model5_outputs/`.")
    else:
        avg_mae = m5_metrics["ModelPositionMAE"].mean()
        avg_grid_mae = m5_metrics["GridPositionMAE"].mean()
        avg_rps = m5_metrics["ModelRPS"].mean()
        avg_grid_rps = m5_metrics["GridRPS"].mean()
        avg_ll = m5_metrics["ModelPositionLogLoss"].mean()
        avg_grid_ll = m5_metrics["GridPositionLogLoss"].mean()

        metric_cols = st.columns(4)
        metric_cols[0].metric("Avg Position MAE", f"{avg_mae:.2f} pos", f"{avg_mae - avg_grid_mae:+.2f} vs grid-only", delta_color="inverse")
        metric_cols[1].metric("Avg Ranked Prob. Score", f"{avg_rps:.4f}", f"{avg_rps - avg_grid_rps:+.4f} vs grid-only", delta_color="inverse")
        metric_cols[2].metric("Avg Position Log-Loss", f"{avg_ll:.3f}", f"{avg_ll - avg_grid_ll:+.3f} vs grid-only", delta_color="inverse")
        metric_cols[3].metric("Backtested races", f"{len(m5_metrics)}", f"Rounds {int(m5_metrics['RoundNumber'].min())}–{int(m5_metrics['RoundNumber'].max())}")

        race_tab, backtest_tab = st.tabs(["Race probability explorer", "Season backtest vs grid baseline"])

        with race_tab:
            race_order = m5_metrics.sort_values("RoundNumber")
            race_labels = [f"R{int(r.RoundNumber):02d} · {r.EventName}" for r in race_order.itertuples()]
            race_map = dict(zip(race_labels, race_order["EventName"]))
            selected_label = st.selectbox("Select 2026 Grand Prix", race_labels, index=len(race_labels) - 1, key="m5_race")
            selected_event = race_map[selected_label]

            race_df = m5_probs[m5_probs["EventName"].eq(selected_event)].sort_values("WinProbabilityPct", ascending=False).copy()
            race_meta = m5_metrics[m5_metrics["EventName"].eq(selected_event)].iloc[0]

            sub_metrics = st.columns(3)
            sub_metrics[0].metric("Race Position MAE", f"{race_meta['ModelPositionMAE']:.2f}", f"{race_meta['ModelPositionMAE'] - race_meta['GridPositionMAE']:+.2f} vs grid", delta_color="inverse")
            sub_metrics[1].metric("Race RPS", f"{race_meta['ModelRPS']:.4f}", f"{race_meta['ModelRPS'] - race_meta['GridRPS']:+.4f} vs grid", delta_color="inverse")
            sub_metrics[2].metric("Prior training races", f"{int(race_meta['TrainingRaces'])}")

            section("Win & podium probabilities", "Predicted pre-race odds for Top-10 starters, with actual race finish shown in hover details.")
            wp_df = race_df.melt(
                id_vars=["Driver", "StartingGridPosition", "ActualFinishPosition", "ExpectedFinishPosition"],
                value_vars=["WinProbabilityPct", "PodiumProbabilityPct"],
                var_name="Outcome",
                value_name="Probability (%)",
            )
            wp_df["Outcome"] = wp_df["Outcome"].replace({"WinProbabilityPct": "Win (P1)", "PodiumProbabilityPct": "Podium (Top 3)"})
            fig_wp = px.bar(
                wp_df, x="Driver", y="Probability (%)", color="Outcome", barmode="group",
                color_discrete_sequence=[RED, "#3766A5"],
                hover_data=["StartingGridPosition", "ExpectedFinishPosition", "ActualFinishPosition"],
            )
            fig_wp.update_layout(height=360, xaxis_title="Driver (sorted by win probability)", yaxis_title="Probability (%)")
            st.plotly_chart(style_figure(fig_wp, 360), use_container_width=True)

            section("Full finishing-position distribution (P1–P22)", "Heatmap of predicted probabilities across every finishing slot for the Top-10 starters.")
            pos_cols = [f"P{i}" for i in range(1, 23) if f"P{i}" in race_df.columns]
            heat_df = race_df.sort_values("StartingGridPosition")
            y_labels = [f"G{int(r.StartingGridPosition)} · {r.Driver} (Fin P{int(r.ActualFinishPosition)})" for r in heat_df.itertuples()]
            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=heat_df[pos_cols].values,
                    x=pos_cols,
                    y=y_labels,
                    colorscale=[[0.0, "#F5F6F8"], [0.35, "#FFD2CF"], [1.0, RED]],
                    hovertemplate="%{y}<br>Finish %{x}: %{z:.1f}%<extra></extra>",
                    colorbar=dict(title="Prob (%)"),
                )
            )
            fig_heat.update_layout(height=390, yaxis=dict(autorange="reversed"), xaxis_title="Finishing position")
            st.plotly_chart(style_figure(fig_heat, 390), use_container_width=True)

            summary_cols = ["Driver", "StartingGridPosition", "ExpectedFinishPosition", "ActualFinishPosition", "WinProbabilityPct", "PodiumProbabilityPct"]
            st.dataframe(
                race_df[summary_cols].rename(columns={
                    "StartingGridPosition": "Grid",
                    "ExpectedFinishPosition": "Expected Finish",
                    "ActualFinishPosition": "Actual Finish",
                    "WinProbabilityPct": "Win (%)",
                    "PodiumProbabilityPct": "Podium (%)",
                }).round(2),
                use_container_width=True,
                hide_index=True,
            )

        with backtest_tab:
            section("Rolling-origin backtest across the 2026 season", "Each round is evaluated out-of-sample using only earlier races for training.")
            m5_sorted = m5_metrics.sort_values("RoundNumber")
            col_1, col_2 = st.columns(2)
            with col_1:
                fig_mae = go.Figure()
                fig_mae.add_trace(go.Scatter(x=m5_sorted["EventName"], y=m5_sorted["ModelPositionMAE"], mode="lines+markers", name="Model 5 MAE", line=dict(color=RED, width=2.5)))
                fig_mae.add_trace(go.Scatter(x=m5_sorted["EventName"], y=m5_sorted["GridPositionMAE"], mode="lines+markers", name="Grid-only MAE", line=dict(color="#8A91A0", width=2, dash="dash")))
                fig_mae.update_layout(height=360, title="Position MAE (lower is better)", yaxis_title="MAE (positions)")
                fig_mae.update_xaxes(tickangle=-35)
                st.plotly_chart(style_figure(fig_mae, 360), use_container_width=True)
            with col_2:
                fig_rps = go.Figure()
                fig_rps.add_trace(go.Scatter(x=m5_sorted["EventName"], y=m5_sorted["ModelRPS"], mode="lines+markers", name="Model 5 RPS", line=dict(color="#238A78", width=2.5)))
                fig_rps.add_trace(go.Scatter(x=m5_sorted["EventName"], y=m5_sorted["GridRPS"], mode="lines+markers", name="Grid-only RPS", line=dict(color="#8A91A0", width=2, dash="dash")))
                fig_rps.update_layout(height=360, title="Ranked Probability Score (lower is better)", yaxis_title="RPS")
                fig_rps.update_xaxes(tickangle=-35)
                st.plotly_chart(style_figure(fig_rps, 360), use_container_width=True)

            with st.expander("View full per-race backtest metrics"):
                st.dataframe(m5_sorted.round(4), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Roadmap and repository map
# ---------------------------------------------------------------------------
elif page == "Roadmap & Files":
    hero("Project map", "From telemetry to strategy", "Browse the complete five-model StintIQ architecture and the files currently supporting this workspace.", "Project inventory")

    section("Model architecture", "All five planned models have been implemented and verified across the repository.")
    roadmap = [
        ("01", "Lap pace", "CatBoost MultiQuantile pace-delta benchmark (MAE 0.372s, R² 0.853) with event-grouped holdout validation.", "complete", "COMPLETE"),
        ("02", "Tire degradation", "Fuel-corrected CatBoost quantile pace-loss curves (MAE 0.621s, 81.0% coverage) + serialized .cbm artifact.", "complete", "COMPLETE"),
        ("04", "Safety Car / VSC risk", "Calibrated discrete-time LR hazard model (LOEO log-loss 0.156) + serialized .joblib artifact.", "complete", "COMPLETE"),
        ("03", "Strategy simulator", "Monte Carlo 1–2 stop optimizer integrating M1, M2, and M4 with 5-event backtest validation.", "active", "LIVE SIM"),
        ("05", "Race outcomes", "2026 rolling-origin Top-10 finish distribution model beating grid-only MAE, RPS, and log-loss.", "complete", "COMPLETE"),
    ]
    cols = st.columns(5)
    for col, (number, name, desc, state, label) in zip(cols, roadmap):
        with col:
            st.markdown(f"<div class='surface' style='height:215px'><div class='small-label'>MODEL {number}</div><div style='font-weight:700;font-size:1.02rem;margin:8px 0'>{name}</div><div class='muted' style='font-size:.82rem;line-height:1.45'>{desc}</div><div style='margin-top:12px'><span class='status-pill status-{state}'>{label}</span></div></div>", unsafe_allow_html=True)

    section("Repository files", "The inventory is generated from files currently present in this project folder.")
    descriptions = {
        "app.py": "This Streamlit application covering all 5 StintIQ models and interactive explorers.",
        "README.md": "Project purpose, FastF1 setup, and analytics workflow.",
        "requirements.txt": "Python dependencies for running the StintIQ app and notebooks.",
        "StintIQ_Technical_Document.pdf": "System architecture, model specifications, evaluation, and roadmap.",
        "FastF1_basics.ipynb": "FastF1 session loading, lap timing, telemetry, and circuit-map exploration.",
        "update_fastf1_api.ipynb": "FastF1 and OpenF1 data refresh notebook.",
        "model3_strategy_simulator.py": "Model 3 Monte Carlo strategy engine integrating M1 pace, M2 tire uncertainty, and M4 SC/VSC hazard.",
        "model3_backtest.py": "Five-event 2026 strategy validation against recorded winner and podium tire choices.",
        "build_model3_notebook.py": "Script used to generate the Model 3 strategy simulation notebook.",
        "Model Development/Model1_LapTime.ipynb": "Model 1 pace-delta research, feature engineering, grouped validation, and benchmarks.",
        "Model Development/model2_tire_deg.ipynb": "Model 2 fuel-corrected tire degradation and cliff detection notebook.",
        "Model Development/model3_strategy_sim.ipynb": "Model 3 interactive strategy simulation and backtest notebook.",
        "Model Development/model4_sc_vsc.py": "Model 4 Safety Car / VSC discrete-time hazard module.",
        "Model Development/model4....f1.ipynb": "Model 4 neutralization hazard modeling and LOEO calibration notebook.",
        "Model Development/Model5_RaceWinner_2026.ipynb": "Model 5 2026 rolling-origin Top-10 finish probability notebook.",
        "models/stintiq_model2_catboost.cbm": "Trained Model 2 CatBoost MultiQuantile tire degradation artifact.",
        "models/model2_degradation_curves.csv": "Precomputed Model 2 q10/q50/q90 degradation curves across 17 circuits.",
        "models/model2_evaluation.json": "Model 2 stint-holdout MAE, RMSE, and coverage metrics.",
        "Model Development/models/model4_sc_vsc.joblib": "Serialized Model 4 SC/VSC hazard predictor used by Model 3.",
        "Model Development/models/model4_metadata.json": "Model 4 LOEO evaluation metrics, feature groups, and VSC dynamics.",
        "model5_outputs/model5_2026_top10_position_metrics.csv": "Model 5 per-race backtest MAE, Log-Loss, and RPS vs grid baseline.",
        "model5_outputs/model5_2026_top10_position_probabilities_backtest.csv": "Model 5 full P1–P22 finish probabilities for Rounds 6–20.",
        "lap_data_raw.csv": "Raw merged lap timing, tire, weather, and OpenF1 fields.",
        "lap_data_model_ready.csv": "Engineered lap-level features and pace-delta target used by Model 1.",
        "tire_deg_model_ready.csv": "Engineered stint-level dataset for Model 2 tire degradation.",
        "Report_Assets/minorReport.pdf": "Project technical report PDF.",
        "output/StintIQ_Presentation_Final.pptx": "Final StintIQ presentation slide deck.",
        ".streamlit/config.toml": "Local Streamlit server and theme settings.",
    }
    inventory: list[dict[str, Any]] = []
    for relative, role in descriptions.items():
        path = ROOT / relative
        if path.exists() and path.is_file():
            inventory.append({
                "File": relative,
                "Role": role,
                "Size": f"{path.stat().st_size / 1024:,.0f} KB",
                "Type": path.suffix.lstrip(".").upper() or "FILE",
            })
    cache_files = sorted((ROOT / "cache").glob("openf1_*.csv")) if (ROOT / "cache").exists() else []
    for path in cache_files:
        relative = path.relative_to(ROOT).as_posix()
        inventory.append({"File": relative, "Role": "Cached OpenF1 race snapshot available for local reference.", "Size": f"{path.stat().st_size / 1024:,.0f} KB", "Type": "CSV"})

    if inventory:
        inventory_df = pd.DataFrame(inventory)
        st.dataframe(inventory_df, use_container_width=True, hide_index=True, height=min(520, 38 * (len(inventory) + 1)))
        file_choices = [item["File"] for item in inventory if (ROOT / item["File"]).is_file()]
        selected_file = st.selectbox("Download a project reference", file_choices)
        selected_path = ROOT / selected_file
        mime = (
            "application/pdf" if selected_path.suffix.lower() == ".pdf"
            else "application/json" if selected_path.suffix.lower() == ".json"
            else "text/plain" if selected_path.suffix.lower() in {".md", ".py", ".toml", ".txt"}
            else "application/octet-stream"
        )
        st.download_button("Download selected file", selected_path.read_bytes(), file_name=selected_path.name, mime=mime)
    else:
        st.info("No project files were found for the inventory.")

    st.caption(f"Cached OpenF1 CSV snapshots found: {len(cache_files)}. Cache files are listed individually above when present.")
