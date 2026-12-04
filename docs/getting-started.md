# Getting started

## Install

```bash
pip install "mmm-design[jax]"
```

The core package needs NumPy, SciPy and PyYAML; the design functions need JAX,
which the `jax` extra installs. Python 3.11 or later.

## How informative is a spend history?

```python
import numpy as np
import pandas as pd
import mmm_design as md

rng = np.random.default_rng(0)
weeks = 104
spend = pd.DataFrame(
    {
        "tv": 10 + 2 * rng.normal(size=weeks),  # steady
        "search": np.where(np.arange(weeks) % 16 < 6, 25.0, 2.0),  # on and off
    }
)

info = md.fisher_information(
    spend,
    alpha=[0.5, 0.3],
    shape=2.0,
    ratio=1.0,
    contribution=[20.0, 10.0],
    noise_sd=5.0,
)
info.roas_relative_sd  # Cramer-Rao sd of each marginal ROAS over its value
```

`alpha` is the carryover, `shape` the Hill exponent and `ratio` the mean
adstock over the half-saturation point (1 means the channel runs at half its
saturation level). `contribution` is the weekly sales due to the channel at
its mean spend and `noise_sd` the sd of weekly sales noise; they only scale
the result.

## Is the history the problem, or the model?

```python
index = md.identifiability_index(spend)
index.to_frame()
```

The index of a channel is the factor by which the Cramer-Rao variance of its
marginal ROAS would fall if its history were replaced by the best calendar
with the same budget and spend range, averaged over a prior on carryover and
saturation (`md.MODERATE_PRIOR` by default). It does not depend on effect
sizes or noise. A large index means a different calendar would help more than
a different model; `index.best_calendars` holds those calendars.

## What should a channel run next?

```python
plan = md.optimal_flighting(52, prior=md.MODERATE_PRIOR, spend_cap=2.0)
plan.calendar  # weekly spend as a multiple of the mean
```

The calendar keeps the budget (mean 1) and stays between zero and
`spend_cap` times the mean. With `md.ChannelPrior.point(alpha, shape, ratio)`
the design is local; with a wider prior it is robust to what is not known.

## What does precision cost?

```python
price = md.price_of_information(
    target_relative_sd=0.45,
    n_weeks=104,
    alpha=0.5,
    shape=2.0,
    ratio=1.0,
    contribution=20.0,
    noise_sd=5.0,
)
price.amplitude, price.weekly_revenue_loss
```

The weekly revenue loss is a fraction of the channel's weekly contribution;
it is negative where the channel sits on the convex part of its curve, where
variation pays for itself.
