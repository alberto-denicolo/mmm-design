"""Candidate spend calendars of the design study, read from earlier results.

Only NumPy and pandas, so that every environment (NumPyro, PyMC, Meridian)
can load the same calendars. Calendars are stored in units of their mean and
returned in spend units.
"""

from pathlib import Path

import numpy as np


def load_design_calendars(design, root, extra_csv=None):
    """Calendars named as in the design study, in spend units.

    ``design`` is the design config: it gives the CSV of calendars
    (``calendars_from``), the mean spend ``x_bar`` and the calendars to shrink
    towards the mean (``shrunk_calendars``, ``amplitudes``). ``extra_csv``, if
    it exists, adds further calendars (for example the Laplace-optimal ones).
    """
    import pandas as pd

    root = Path(root)
    x_bar = design["x_bar"]
    table = pd.read_csv(root / design["calendars_from"], index_col="week")
    calendars = {name: x_bar * table[name].to_numpy() for name in table.columns}
    for name in design["shrunk_calendars"]:
        for a in design["amplitudes"]:
            x = calendars[name]
            calendars[f"{name}, amplitude {a:g}"] = x_bar + a * (x - x_bar)
    if extra_csv is not None and (root / extra_csv).exists():
        extra = pd.read_csv(root / extra_csv, index_col="week")
        for name in extra.columns:
            calendars.setdefault(name, x_bar * extra[name].to_numpy())
    return {name: np.asarray(x, dtype=float) for name, x in calendars.items()}
