# Literature table

Thirty-three works, grouped by role in the project. For each: main result,
assumptions, and what it does not quantify (the gap this project can fill).
BibTeX keys match `docs/literature/refs.bib`.

"Read" records how much of the source was checked when the table was drafted:
*full* (whole text or page), *sections* (structure and key passages),
*abstract* (abstract or summary page only). Rows marked *abstract* must be
re-checked against the full text before anything from them goes into a paper.

## 1. Core MMM papers (read in full)

| Key | Main result | Assumptions | Does not quantify | Read |
| --- | --- | --- | --- | --- |
| `jin2017bayesian` | Bayesian MMM with flexible carryover and shape effects; ROAS and mROAS computed from posterior draws. In simulation the model is recovered well with large data, but priors strongly affect the posterior and can bias estimates when samples are small; the optimal media mix inherits high variance from parameter uncertainty. | National weekly data, media treated as exogenous, parametric adstock and saturation, BIC used to choose functional forms on a real dataset. | How much, or which kind of, spend variation would make the likelihood dominate the prior. No design question is posed. | abstract |
| `chan2017challenges` | Catalogue of MMM failure modes: few data points (about 156 weekly observations against many channels), correlated channels, narrow spend range forcing extrapolation, selection bias (targeting, seasonality, funnel effects), unreliable model selection, and well-fitting models that disagree on ROAS. Opportunities: Bayesian priors, category models, geo models, better controls, graphical models, validation. | Qualitative; regression MMM; randomized experiments as the gold standard but too costly to cover many spend levels. | Any measure of how much information a spend history carries, or how correlation and range translate into variance. | sections |
| `dew2024broken` | Nonlinear (saturation) and time-varying effects are often not jointly identifiable from standard MMM data; the confusion is worst when marketing inputs are autocorrelated, as stock variables make them. Evidence that the problem is widespread; a Bayesian nonparametric model; recommendation to run experiments that vary spend so as to identify the model form. | Observational MMM data; flexible nonparametric DGP. | Which spend experiments, of what amplitude, frequency and cost, identify the form. **Closest prior work; read in full.** | abstract |
| `runge2024packaging` | Robyn: ridge regression, geometric and Weibull adstock, Hill saturation, Prophet decomposition of trend and seasonality, Nevergrad multi-objective search over NRMSE, DECOMP.RSSD and MAPE.LIFT. Identification framed as "enough variation" plus causal reading; recommends deliberately changing spend, warns that near-constant spend makes data unsuitable, suggests about two years of weekly data. | Additive model, national time series, identification mainly through calibration with experiments; no panel or hierarchical models. | How much variation is "enough"; Robyn's advice is qualitative. | full |
| `google2026meridian` | Meridian model: geo-level hierarchical regression with time knots for the baseline, adstock over a maximum lag L followed by Hill saturation (order configurable), Normal noise, media coefficients log-normal or Normal around population means; ROI, mROI or contribution reparameterizations. | Exogenous media given controls, independent residuals, baseline geo fixed for identifiability. | A diagnostic of whether adstock and Hill are identified by the given spend; design of spend. | sections |
| `zhang2024calibration` | Reparameterizes the MMM so that ROAS is a parameter, allowing experiment results or expert knowledge to enter as a ROAS prior; in simulation this substantially reduces bias and uncertainty in posterior ROAS. Basis of Meridian's ROI priors. | Bayesian MMM; experiment summarized as a ROAS prior. | How precise or how long an experiment must be; interaction between the prior and carryover parameters. | abstract |
| `pymclabs2026lift` | Lift tests enter PyMC-Marketing as extra likelihood terms: observed Δy is Normal (StudentT and Gamma also available) around the change in the saturation curve between x and x + Δx. With identical spend series, historical data alone cannot separate two channels; lift tests help near the tested spend levels but do not guarantee improvement. | Lift measured on effective spend; **the static likelihood explicitly ignores the adstock time path of the campaign.** | Bias from ignoring adstock during the test as a function of test length; a question this project studies. | full |
| `pymclabs2026roas` | Case study: an unobserved confounder drives both one channel's spend and sales; the uncalibrated MMM is badly biased and misranks channels; four lift-test likelihood terms recover ROAS close to the truth. The baseline has better out-of-sample CRPS, so predictive fit does not validate a causal MMM. | Simulated two-channel DGP, geometric adstock, logistic saturation. | How many tests, at which spend levels, are needed for a given bias reduction. | full |

## 2. Geo data and geo experiments

| Key | Main result | Assumptions | Does not quantify | Read |
| --- | --- | --- | --- | --- |
| `sun2017geo` | Geo-level Bayesian hierarchical MMM gives tighter credible intervals than a national model, thanks to more observations and more useful spend variability; under weak conditions reduces targeting bias; estimates deteriorate as more media variables are imputed from national data. | Sub-national data available; hierarchical pooling of coefficients. | How to *create* geo variation deliberately and how to allocate it across regions. | abstract |
| `vaver2011geo` | Randomized geo experiments: non-overlapping regions assigned to treatment or control and realized with geo-targeted ads; simple, systematic design, easy-to-interpret results. | Geo-targetable channel, independent regions, short-run effect. | Carryover and saturation parameters; integration into an MMM. | abstract |
| `vaver2012periodic` | Rotating test and control assignments over several test periods gives sequential measurements and a pooled estimate with smaller confidence intervals. | As above, with repeated periods. | Connection to MMM parameters; the rotation is an on/off calendar whose information about α is not studied. | abstract |
| `kerman2017tbr` | Time-based regression for geo experiments with few units, including single matched markets: predicts the counterfactual series and estimates the cumulative causal effect. | Stable pre-period relationship between control and treated series. | Dynamic response (adstock) and diminishing returns. | abstract |

## 3. Endogenous spend and limits of observational data

| Key | Main result | Assumptions | Does not quantify | Read |
| --- | --- | --- | --- | --- |
| `chen2018bias` | Selection bias of paid search in MMM, analysed with causal diagrams; bias correction derived from the back-door criterion, with simulations and a case study. | Search query volume observable as a control; DAG of the search environment. | Spend-calendar design; residual bias after calibration. | abstract |
| `lewis2015unfavorable` | Twenty-five large digital ad experiments: returns to advertising are hard to measure, with median ROI confidence intervals over 100 percentage points wide; selection bias cripples observational methods. | Individual-level RCTs; very noisy outcomes. | Aggregate time-series designs; the information-theoretic version of the same point is computed in this project. | abstract |
| `johnson2017carryover` | 432 online display experiments: carryover measured from cumulative lift up to 28 days after each campaign is modest on average and near zero for the median campaign; many campaigns show post-campaign trends that geometric (ad stock) decay cannot fit. | Randomised display campaigns with large samples; daily outcomes; carryover read off post-campaign windows. | How lift tests of a given length bias the calibration of an MMM; the capture fraction of a sustained test. | abstract |

## 4. Pulsing and flighting

| Key | Main result | Assumptions | Does not quantify | Read |
| --- | --- | --- | --- | --- |
| `mahajan1986pulsing` | Analytical comparison of pulsing and even advertising policies for awareness of new products, applied to Zielske's data; Little's comment stresses the S-shaped response assumption. | S-shaped response, awareness dynamics. | Value of pulsing for *learning* the response. | abstract |
| `feinberg1992pulsing` | Structural properties of common continuous-time models rule out finite-frequency pulsing; a relaxed class of models yields periodic pulsing optima. | Continuous-time aggregate response models. | Estimation precision; information value of a pulse frequency. | abstract |
| `dube2005dynamics` | Structural model of advertising competition; estimates a threshold effect (qualitatively S-shaped) in a grocery category; pulsing arises in equilibrium and optimal policies give a moderate profit gain. | Markov-perfect equilibrium, estimated demand, calibrated costs. | Learning or identification value of pulsing. | abstract |

## 5. Methods

| Key | Main result | Assumptions | Does not quantify | Read |
| --- | --- | --- | --- | --- |
| `elfving1952optimum` | For estimating one linear combination of two regression coefficients, the optimal allocation uses only two sources; geometric characterization through what is now called the Elfving set. | Linear model, rank-one information per design point. | Matrix-valued information per point, as at a frequency ω where Re(v v*) has rank 2. | abstract |
| `pukelsheim2006optimal` | Standard reference for approximate design theory: c-optimality (Ch. 2), information matrices, general equivalence theorem, Bayes designs (Ch. 11); the methods have been used for designs on the circle. | Approximate designs, concave criteria. | The MMM setting. | sections |
| `talts2018sbc` | Simulation-based calibration: rank statistics of prior draws within posterior samples are uniform if the inference is correct; diagnoses bias and miscalibration of algorithms. | Exact prior and model simulable. | Nothing MMM-specific; we use it as a tool for calibration checks. | abstract |
| `ryan2003estimating` | Double-loop (nested) Monte Carlo estimator of the expected information gain of a design. | Likelihood computable; prior simulable. | Bias and cost of the inner loop at small inner sample sizes. | reference list only |
| `long2013fast` | Laplace approximation of the posterior inside the expected information gain, to avoid the inner loop. | Posterior close to Gaussian (small noise or much data). | Accuracy when the data barely move the prior. | abstract |
| `beck2018fast` | Laplace-based importance sampling in the inner loop of nested Monte Carlo: far fewer inner draws, no underflow. | As above, but consistent for any proposal with heavy enough tails. | MMM models; Laplace accuracy against MCMC in a design setting. | abstract |
| `rainforth2018nesting` | Convergence conditions and rates of nested Monte Carlo estimators; guidelines for Bayesian design. | General nested expectations. | Nothing MMM-specific. | abstract |
| `bartuska2025laplace` | Expected information gain with nuisance parameters, by Laplace and Laplace importance sampling. | Nuisance parameters with a proper prior. | Linear nuisance with a flat prior, which integrates out exactly (our case). | first page |
| `hoffman2014nuts` | NUTS: Hamiltonian Monte Carlo with automatically chosen path length and step-size adaptation. | Differentiable log density. | Tool only: reference posterior in the Laplace check. | abstract |
| `phan2019numpyro` | NumPyro: Pyro's modelling interface on JAX, with an iterative NUTS compiled end to end. | JAX-traceable models. | Tool only. | abstract |
| `modrak2023sbc` | SBC with data-dependent test quantities; the log-likelihood of the data detects failures that parameter ranks cannot, such as a posterior equal to the prior. | As SBC. | Nothing MMM-specific. | abstract |
| `sailynoja2022graphical` | Simultaneous ECDF confidence bands for discrete uniformity, by simulation or optimisation; a graphical test for SBC ranks. | Independent ranks. | Tool only. | abstract |
| `dean2026pymcmarketing` | Software paper of PyMC-Marketing: MMMs with composable adstock and saturation, HSGP time-varying effects, lift tests in the likelihood. | Bayesian MMM in PyMC; data scaled before fitting. | Calibration of its computation; effect of the data-derived scaling on calibration. | abstract |
| `sailynoja2026posterior` | Posterior SBC: parameters drawn from the posterior given the observed data, so that calibration is checked where it matters for that data set. | As SBC. | Nothing MMM-specific; candidate for checking the libraries on their example datasets. | abstract |
| `gelman2008weakly` | Default weakly informative priors for regression; observes that a prior stated on centred and scaled inputs implicitly depends on the data and changes on the original scale as data arrive. | Logistic and other GLMs. | What data-derived scaling does to the calibration of MMM software (measured in this project). | abstract |

## Reading order suggested

1. `dew2024broken` (closest competitor).
2. `jin2017bayesian` and `chan2017challenges` (the problem statement).
3. `pymclabs2026lift`, `pymclabs2026roas`, `zhang2024calibration` (calibration; motivates the study of lift-test duration).
4. `google2026meridian` and `runge2024packaging` (software we benchmark).
5. `elfving1952optimum` and Pukelsheim Ch. 2 (optimal design).
