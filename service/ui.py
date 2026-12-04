"""Streamlit interface over the same computations as the API.

streamlit run service/ui.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import mmm_design as md
from service.core import (
    MAX_CHANNELS,
    FlightingRequest,
    IndexRequest,
    PriorIn,
    run_flighting,
    run_index,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {
    "Robyn simulated weekly": (
        "data/external/robyn/dt_simulated_weekly.csv",
        ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"],
        ["competitor_sales_B", "newsletter"],
    ),
    "Meridian national example": (
        "data/external/meridian/national_media.csv",
        [f"Channel{i}_spend" for i in range(4)],
        ["competitor_activity_score_control", "sentiment_score_control"],
    ),
    "PyMC-Marketing example": (
        "data/external/pymc_marketing/mmm_example.csv",
        ["x1", "x2"],
        ["event_1", "event_2"],
    ),
}

st.set_page_config(page_title="mmm-design", layout="wide")
st.title("mmm-design")
st.caption(
    f"Version {md.__version__}. How informative is your spend history for a "
    "marketing mix model, and what should a channel run next? "
    "[Documentation](https://alberto-denicolo.github.io/mmm-design/)"
)


def prior_inputs(key):
    c1, c2, c3 = st.columns(3)
    alpha = c1.slider("carryover, prior mean", 0.05, 0.9, 0.5, key=f"{key}_a")
    alpha_sd = c1.slider("carryover, prior sd", 0.01, 0.25, 0.12, key=f"{key}_asd")
    shape = c2.slider("Hill shape, prior median", 0.5, 4.0, 2.0, key=f"{key}_s")
    shape_sd = c2.slider("Hill shape, log sd", 0.05, 1.0, 0.3, key=f"{key}_ssd")
    ratio = c3.slider("operating point, prior median", 0.2, 3.0, 1.0, key=f"{key}_r")
    ratio_sd = c3.slider("operating point, log sd", 0.05, 1.0, 0.35, key=f"{key}_rsd")
    return PriorIn(
        alpha=(alpha, alpha_sd), shape=(shape, shape_sd), ratio=(ratio, ratio_sd)
    )


tab_index, tab_plan = st.tabs(["Diagnose a history", "Plan a calendar"])

with tab_index:
    source = st.radio("Data", ["Example dataset", "Upload a CSV"], horizontal=True)
    if source == "Example dataset":
        name = st.selectbox("Dataset", list(EXAMPLES))
        path, default_channels, default_controls = EXAMPLES[name]
        data = pd.read_csv(ROOT / path)
    else:
        upload = st.file_uploader("CSV with one row per week", type="csv")
        data = pd.read_csv(upload) if upload else None
        default_channels, default_controls = [], []
    if data is not None:
        numeric = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
        channels = st.multiselect(
            "Spend columns", numeric, [c for c in default_channels if c in numeric]
        )
        controls = st.multiselect(
            "Control columns (optional)",
            numeric,
            [c for c in default_controls if c in numeric],
        )
        prior = prior_inputs("index")
        quality = st.radio("Quality", ["fast", "standard"], horizontal=True)
        if len(channels) > MAX_CHANNELS:
            st.error(f"At most {MAX_CHANNELS} channels.")
        elif channels and st.button("Compute the index", type="primary"):
            req = IndexRequest(
                spend={c: data[c].astype(float).tolist() for c in channels},
                controls={c: data[c].astype(float).tolist() for c in controls} or None,
                prior=prior,
                quality=quality,
            )
            with st.spinner("Optimising a calendar for every channel"):
                res = run_index(req)
            table = pd.DataFrame(
                {
                    "channel": [c.channel for c in res.channels],
                    "index": [c.index for c in res.channels],
                    "sd shrinks by a factor": [c.sd_ratio for c in res.channels],
                }
            )
            st.dataframe(table.round(2), hide_index=True)
            st.caption(
                "The index is how many times smaller the Cramer-Rao variance of the "
                "channel's marginal ROAS would be with the best calendar of the same "
                "budget. It does not depend on effect sizes or noise."
            )
            for c in res.channels:
                hist = data[c.channel].to_numpy(dtype=float)
                st.line_chart(
                    pd.DataFrame(
                        {
                            "history": hist / hist.mean(),
                            "best calendar": c.best_calendar,
                        }
                    ),
                    height=180,
                )
                st.caption(f"{c.channel}: spend as a multiple of its mean")

with tab_plan:
    n_weeks = st.slider("Weeks", 12, 156, 52)
    cap = st.slider("Largest weekly spend, multiple of the mean", 1.2, 5.0, 2.0)
    prior = prior_inputs("plan")
    if st.button("Recommend a calendar", type="primary"):
        with st.spinner("Optimising"):
            res = run_flighting(
                FlightingRequest(n_weeks=n_weeks, prior=prior, spend_cap=cap)
            )
        cal = np.asarray(res.calendar)
        st.line_chart(pd.DataFrame({"recommended spend / mean": cal}), height=220)
        st.download_button(
            "Download as CSV",
            pd.DataFrame({"week": np.arange(1, n_weeks + 1), "spend_over_mean": cal})
            .to_csv(index=False)
            .encode(),
            "calendar.csv",
        )
