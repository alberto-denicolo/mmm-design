# Changelog

The project follows [semantic versioning](https://semver.org/): until 1.0 a
minor release may change the public API, a patch release does not.

## 0.1.0 (unreleased)

First public release.

- `fisher_information`: Fisher information and Cramer-Rao bound on the
  long-run marginal ROAS of every channel for a spend history, in the
  multichannel Hill model with geometric adstock.
- `optimal_flighting`: the calendar of one channel that minimises the prior
  mean of the log relative variance of its marginal ROAS, for a given budget
  and spend range.
- `identifiability_index`: how much less informative each channel's history
  is than the best calendar with the same budget; free of effect sizes and
  noise.
- `price_of_information`: weekly revenue lost by the cheapest slow sinusoidal
  calendar that reaches a target precision.
- `ChannelPrior`, `MODERATE_PRIOR`, `VAGUE_PRIOR` for the priors these
  functions average over.
- Research modules behind the papers: `spectral`, `finite`, `multichannel`,
  `price`, `bayes`, `sbc`, `lift`, `geo`, `geo_model`.
