"""Identifiability index of every national dataset, computed with mmm-design.

Settings come from the project vars, smaller than the paper's, so that a
build stays within a few minutes; the paper's numbers come from
scripts/identifiability_index.py.
"""

import pandas as pd


def model(dbt, session):
    dbt.config(materialized="table")
    import mmm_design as md

    spend = dbt.ref("int_spend").df()
    controls = dbt.ref("int_controls").df()
    spend = spend[spend.geo == "national"]
    rows = []
    for dataset, block in spend.groupby("dataset"):
        wide = block.pivot(index="week", columns="channel", values="spend").sort_index()
        ctrl = controls[(controls.dataset == dataset) & (controls.geo == "national")]
        ctrl_wide = None
        if len(ctrl):
            ctrl_wide = ctrl.pivot(index="week", columns="control", values="value")
            ctrl_wide = ctrl_wide.loc[wide.index]
        result = md.identifiability_index(
            wide,
            controls=ctrl_wide,
            draws_design=int(dbt.config.get("index_draws_design", 16)),
            draws_evaluation=int(dbt.config.get("index_draws_evaluation", 64)),
            iterations=int(dbt.config.get("index_iterations", 100)),
            restarts=0,
            seed=0,
        )
        frame = result.to_frame()
        frame.insert(0, "dataset", dataset)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)
