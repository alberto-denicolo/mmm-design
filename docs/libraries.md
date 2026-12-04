# PyMC-Marketing and Meridian

The functions take spend as a pandas DataFrame with one column per channel and
one row per week, so the data of an existing model can be passed directly.

## PyMC-Marketing

```python
from pymc_marketing.mmm import MMM
import mmm_design as md

# mmm: a PyMC-Marketing MMM, X: the data frame it was built with
spend = X[mmm.channel_columns]
controls = X[mmm.control_columns] if mmm.control_columns else None
md.identifiability_index(spend, controls=controls).to_frame()
```

PyMC-Marketing's default adstock is geometric and normalised, and its default
saturation is logistic, not Hill; the index is computed in the Hill model and
is a statement about the spend, not about a fitted PyMC-Marketing model.

## Meridian

```python
import mmm_design as md

# national data: one row per week
spend = df[[f"{c}_spend" for c in channels]]
md.identifiability_index(spend, controls=df[control_columns]).to_frame()
```

Meridian's model reviewer also scores channels after the fit. Its check on the
width of the posterior ROI multiplies the width ratio by the channel's share
of spend, so channels with a small share are rarely flagged; the index looks
only at the spend and can be read before fitting. The research note on the
identifiability index compares the two on Meridian's example data.

For geo-level designs see `mmm_design.geo` and the geo research notes.
