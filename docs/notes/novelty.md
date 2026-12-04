# Novelty check

Date: 2026-11-24. Scope: full check for the first paper (information and
optimal spend calendars) and for the paper on Bayesian design and
calibration; first pass only for the paper on geo experiments. Sources: web search, arXiv,
publisher and repository pages. zbMATH Open and its API could not be reached
from the research environment, and MathSciNet was not available, so textbooks
of the 1970s-80s on input design were checked only through reference lists and
excerpts. This is the main residual risk.

## Paper 1: information and optimal spend calendars

**Decision: partially known. Reposition, do not change the core.**

Theorem numbers refer to the current draft.

### What is already known

| Work | What it does | Relation to this paper |
| --- | --- | --- |
| Mehra (1974); Pronzato (2008); Bombois, Gevers, Hildebrand and Solari (2011) | Optimal input design for system identification, in the frequency domain; optimal inputs with finitely many sinusoids | Our design-measure formulation and the finite-support property are classical there |
| Hjalmarsson (2009), example on the static gain | FIR model without offset: a constant input estimates the static gain with variance independent of model order, "concealing" irrelevant dynamics | Ancestor of our slow-variation theorem; no intercept, no claim of optimality |
| Bombois, Scorletti, Gevers, Van den Hof and Hildebrand (2006) | Least costly identification experiment: cheapest experiment, with cost measured by time or by performance degradation from the excitation, meeting an accuracy requirement | Dual of our price-of-information frontier; cost there is never negative |
| González, Classens, Rojas, Oomen and Hjalmarsson (2025) | Closed-form single sinusoid for a continuous-time first-order system; optimal frequency 1/(sqrt(2) a) for the time constant; no offset | Same flavour of result for a different target |
| Söderström and Stoica (1989) | Textbook problems on optimal input for gain estimation | Seen only in excerpt; must be checked in a library copy |

### What we did not find, and therefore claim (with this caveat)

1. The target of an MMM, the long-run ROAS, equals the gain at frequency zero
   (`c = v(0)`), while the intercept removes frequency zero. Consequences:
   infimum 1/V not attained, unique optimum at the lowest admissible frequency
   for any closed design region.
2. Closed form of the single-frequency criterion,
   `Psi = (D(omega) / ((1 - alpha)^2 cos(omega/2)))^2 / V`, independent of the
   effect size, and the efficiency loss factor it implies.
3. Exact 1/T correction of the expected information, lying entirely along the
   ROAS direction.
4. Chebyshev property of `{1, S, dS/dK, dS/ds}` for the Hill curve: four
   distinct adstock levels always suffice.
5. The target dependence: for the carryover alone the optimum is interior, in
   closed form, the discrete-time analogue of González et al.
6. Media-specific constraints: non-negative spend, on/off flights, trend and
   Fourier seasonality as nuisance at finite T, and an S-shaped response in
   which variation can be free.

### Consequences

- Introduction and related work rewritten around the input-design literature.
- The weight of the contribution moves to finite-T calendars with explicit
  nuisance terms and to the revenue cost of variation; otherwise a referee
  from system identification will see the main result as a short exercise.
- Before submission: check Söderström and Stoica and Goodwin and Payne (1977)
  in a library for a c-optimal static-gain result with offset.
- Fallback: if that result exists, the paper becomes one on multichannel
  information and the price of information with S-shaped response.

## Paper 2: Bayesian design and calibration

**Decision: new as a whole; two planned parts must be repositioned.**

Second pass on 2026-11-24.

- Bayesian design for MMMs: Luu (2026, MSc thesis, University of Helsinki),
  expected-information-gain design of four weeks of spend for four channels on
  a PyMC MMM, synthetic data, nested Monte Carlo, COBYLA. Narrow and numerical;
  the closest prior work, to be cited. A practitioner report on sequential
  decisions with MMMs mentions optimal design and expected information gain
  (ResearchGate, not accessible from here; check before citing).
- Lift-test duration: Meridian's CalibrationBuilder already turns experiment
  results into ROI priors with spend, recency and duration adjustments, the
  duration factor scaling estimates from experiments that do not capture the
  full adstock effect. The planned study of bias against test length must
  therefore compare with that adjustment and give the exact bias as a function
  of length and carryover, not just show that the bias exists.
  Done (`docs/methods/lift_tests.md`): Meridian's documented factor is the
  share of a single pulse captured in D weeks; for a constant-spend test the
  share is 1 - alpha^(c+1)(1 - alpha^D)/(D(1 - alpha)), whose shortfall
  decays like 1/D. Searched on 2026-12-01 ("lift test duration carryover
  adstock underestimation incrementality experiment"): practitioner
  documentation only (PyMC-Marketing's static lift likelihood, CausalPy's
  interrupted time series lift test), no closed form. Related empirical work:
  Johnson, Lewis and Nubbemeyer (2017) measure carryover after 432 display
  campaigns from post-campaign windows and find it small for the median
  campaign, with many campaigns that the geometric model does not fit; this
  limits how far the geometric capture fraction can be trusted for online
  display.
- Identifiability diagnostic: Meridian has a post-model "channel calibration
  score" (implausible ROI, high-variance ROI, potential bias) that recommends
  which channels to calibrate. It is heuristic. The planned design-based index
  (Cramér-Rao bound under the historical calendar against the optimal one)
  must be compared with it.
  Done (`docs/methods/identifiability_index.md`). The index is the inverse of
  a pseudo-Bayesian c-efficiency of the historical calendar, a standard notion
  of optimal design (Pukelsheim 2006): what is new is its use on MMM spend
  histories, the scale invariance that makes it free of effect sizes and
  noise, and the comparison with Meridian's score. Reading Meridian 2.2.1's
  source (`meridian/analysis/review/checks.py`): the high-variance check
  multiplies the posterior-to-prior width ratio by the channel's spend share,
  so a channel with a quarter of the budget fails only if its posterior is
  four times wider than the prior. Searched on 2026-12-01 ("marketing mix
  model identifiability diagnostic spend variation Fisher information design
  efficiency historical data"): no Fisher-information or design-efficiency
  diagnostic for MMM histories. Closest: a Towards Data Science article
  (R. O'Sullivan, 2026-10-07, "How Wrong Is Your Marketing Mix Model?") that,
  from its summary, tests whether changing when one spends rather than how
  much recovers information missing from the history; the page could not be
  fetched from here, so it is not cited and must be read before submission.
- Calibration of MMM software: vendor benchmarks compare recovery and run time
  of PyMC-Marketing and Meridian (PyMC Labs blog); no simulation-based
  calibration study across libraries was found. Searched again on 2026-11-25
  ("simulation-based calibration marketing mix model PyMC-Marketing
  Meridian"): only simulation case studies of calibration with lift tests
  and parameter-recovery comparisons, no SBC. Methods we use and do not claim:
  SBC (Talts et al.), the log-likelihood as test quantity (Modrák et al.
  2023), simultaneous ECDF bands (Säilynoja et al. 2022).
- Data-derived scaling: that a prior stated on scaled data depends on the
  data is known in general (Gelman et al. 2008, on centred and scaled
  inputs). Not found: a measurement of what the default scaling of
  PyMC-Marketing and Meridian does to calibration (searched 2026-11-29,
  "PyMC-Marketing target scaling priors depend on data FixedScaling"; only a
  user discussion on per-channel scaling distorting contributions).
- Calibration with experiments: ROAS priors (Zhang et al. 2024), lift-test
  likelihoods (PyMC-Marketing), structural estimation from geo-experiments
  (Heusch 2026), model selection with experimental ROAS (Chen and Lim 2026).
- Computation of the expected information gain (added with the fully
  Bayesian criterion): nested Monte Carlo (Ryan 2003), Laplace approximation
  of the posterior (Long et al. 2013), Laplace-based importance sampling in the
  inner loop (Beck et al. 2018), convergence of nested estimators (Rainforth
  et al. 2018), nuisance parameters (Bartuska et al. 2025). All known; we use
  them and do not claim them. The Student-t version of the Laplace proposal
  and the Richardson step are routine. What we did not find: the
  small-amplitude behaviour of the Cramér-Rao and Laplace criteria for a
  saturating dynamic response, and the resulting reversals between the two
  criteria; this is what the section claims.

## Paper 3: geo experiments (first pass)

**Provisional decision: not yet decidable.**

- Meridian GeoX designs geo assignment (stratified sampling), duration and
  budget for statistical power, with TBR analysis; it does not allocate the
  amplitude of variation across regions in a hierarchical model.
- Vaver and Koehler (2011, 2012), Kerman et al. (2017): classic geo designs.
- Switchback experiments with carryover (Bojinov, Simchi-Levi and Zhao):
  binary treatments, randomization inference.
- Not yet searched: optimal allocation of experimental units under partial
  pooling (hierarchical / multilevel optimal design).

## References

All entries are in `docs/literature/refs.bib`, with links.

## Paper 3: geo experiments for hierarchical MMMs (checked 2026-12-02)

Question: with a fixed experimental budget, in which regions and by how much
should spend vary when region effects are partially pooled?

- Meridian GeoX (Ye, Sinn, Li, Jiao 2026; design methodology page): stratified
  random assignment of regions to treatment and control (k-means strata),
  candidate designs ranked by minimum detectable effect and budget,
  counterfactuals by TBR, synthetic control or synthetic DiD; results turned
  into Meridian priors. The documentation does not describe how the number of
  treated regions or the size of the spend change is chosen, and the design
  does not model pooling across regions.
- Google geo experiments (Vaver and Koehler 2011; Wang and Vaver 2017, TBR);
  Trimmed Match design (Chen, Longfils, Remy, arXiv 2105.07060); Supergeo
  design (arXiv 2301.12044): matching and power for a single lift, no
  hierarchy.
- Owen and Launay (arXiv 1612.00503): multibrand geo experiments, pooling
  across brands, designs where brands share regions. Closest in spirit; the
  pooling is across brands, not a design of amplitudes across regions.
- Wang and Koehler (2017): geo-level hierarchical MMM, no design.
- Random coefficient regression design (Prus and Schwabe; Gladitz and Pilz
  1982 via Prus): designs for population or individual parameters, where the
  design is the covariate values of each individual, not a budget split.
- Cluster-randomised trials (Raudenbush 1997): optimal cluster size balances
  within- and between-cluster variance against per-cluster and per-unit
  costs. Our amplitude rule (sampling variance per region = tau^2) is the
  same balance, reached without a fixed cost because information is
  quadratic in the spend change.
- Sigmoidal programming (Udell and Boyd 2014): hard in general.

Decision: partly known. The balance principle is classical; what is new is
the threshold structure from quadratic information and linear cost (count
about tau B / sqrt(v), one region below kappa = 1), the contrast with
quadratic cost, the bound and certificate for heterogeneous regions, and the
finding that in a Hill model with unknown shared shape the theory understates
the number of regions.

## PyMC-Marketing contribution (checked 2026-12-04)

Searched the issues and pull requests of pymc-labs/pymc-marketing for
identifiability, experimental design, Fisher information, spend variation,
flighting and lift test duration.

- Issue 2355 and pull request 2356 (open, not merged; review reports failing
  tests): `ExperimentDesigner` ranks national lift tests (channel, spend
  change, duration) from a fitted MMM by Bayesian assurance and a weighted
  heuristic score; it reports an adstock ramp fraction; Fisher information is
  listed for a later version. Complementary: it designs lift tests from a
  posterior; our index judges the spend history before any fit, and the
  capture fraction gives the ramp fraction in closed form.
- Issue 2433 (open, no comments): use lift tests to constrain adstock, among
  other ways by the decay of the lift after the test. Paper 2 now cites it
  where it suggests the same.
- Issue 996 (open): suggested spend actions that minimise parameter
  uncertainty, framed as optimal experimental design, with the short-term
  cost of unusual spend. This is what `optimal_flighting` and
  `price_of_information` do in the Hill model.

Decision: open a new issue for the identifiability diagnostic (not covered),
linking 2355, 2433 and 996, and offer a notebook first.
