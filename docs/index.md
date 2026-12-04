# mmm-design

How much variation in media spend does a marketing mix model need to learn the
return on advertising, what should that variation look like, and what does it
cost? `mmm-design` answers these questions for the model that most open-source
MMMs share: geometric adstock, Hill saturation, and trend, seasonality and
controls as nuisance terms.

```bash
pip install "mmm-design[jax]"
```

Four functions cover the main uses.

| Function | Question |
| --- | --- |
| `fisher_information` | How precisely can this spend history pin down each channel's marginal ROAS? |
| `identifiability_index` | How far is each channel's history from the best calendar with the same budget? |
| `optimal_flighting` | Which calendar should a channel run next, given what is known about carryover and saturation? |
| `price_of_information` | How much revenue does it cost to reach a given precision? |

All of them work on spend alone, before any model is fitted, and take spend as
an array or as a pandas DataFrame with one column per channel, such as the
data of a PyMC-Marketing or Meridian model ([how](libraries.md)).

The library comes out of three papers on the information content of spend
calendars, Bayesian design for MMMs and geo experiments for hierarchical MMMs;
the research notes record how every result was produced.

!!! note "Status"
    Version 0.1. The public API may change before 1.0; see the
    [changelog](changelog.md).
