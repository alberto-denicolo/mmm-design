"""Request models and the computations shared by the API and the interface."""

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

import mmm_design as md

MAX_WEEKS = 260
MIN_WEEKS = 20
MAX_CHANNELS = 8

# Settings that keep a request within tens of seconds on one CPU; "standard"
# is what the papers use and takes several minutes.
QUALITY = {
    "fast": {
        "draws_design": 8,
        "draws_evaluation": 32,
        "iterations": 60,
        "restarts": 0,
    },
    "standard": {
        "draws_design": 32,
        "draws_evaluation": 200,
        "iterations": 300,
        "restarts": 3,
    },
}


class PriorIn(BaseModel):
    """Prior: carryover (mean, sd); shape and operating point (median, log sd)."""

    alpha: tuple[float, float] = (0.5, 0.12)
    shape: tuple[float, float] = (2.0, 0.3)
    ratio: tuple[float, float] = (1.0, 0.35)

    @field_validator("alpha")
    @classmethod
    def alpha_is_a_beta(cls, v):
        mean, sd = v
        if not 0 < mean < 1 or not 0 < sd < np.sqrt(mean * (1 - mean)):
            raise ValueError(
                "alpha needs 0 < mean < 1 and 0 < sd < sqrt(mean (1 - mean))"
            )
        return v

    @field_validator("shape", "ratio")
    @classmethod
    def positive_median(cls, v):
        if v[0] <= 0 or v[1] <= 0:
            raise ValueError("median and log sd must be positive")
        return v

    def to_prior(self):
        return md.ChannelPrior(self.alpha, self.shape, self.ratio)


class Nuisance(BaseModel):
    trend: bool = True
    n_fourier: int = Field(2, ge=0, le=4)


def _check_series(series, name):
    lengths = {len(v) for v in series.values()}
    if len(lengths) != 1:
        raise ValueError(f"all {name} series must have the same length")
    n = lengths.pop()
    if not MIN_WEEKS <= n <= MAX_WEEKS:
        raise ValueError(f"{name} must have between {MIN_WEEKS} and {MAX_WEEKS} weeks")
    return n


class IndexRequest(Nuisance):
    spend: dict[str, list[float]]
    controls: dict[str, list[float]] | None = None
    prior: PriorIn = PriorIn()
    quality: Literal["fast", "standard"] = "fast"

    @model_validator(mode="after")
    def check(self):
        if not 1 <= len(self.spend) <= MAX_CHANNELS:
            raise ValueError(f"between 1 and {MAX_CHANNELS} channels")
        n = _check_series(self.spend, "spend")
        for name, values in self.spend.items():
            x = np.asarray(values)
            if not np.all(np.isfinite(x)) or x.min() < 0 or x.mean() <= 0:
                raise ValueError(
                    f"spend of {name} must be finite, non-negative, not all zero"
                )
        if self.controls:
            if _check_series(self.controls, "controls") != n:
                raise ValueError("controls must cover the same weeks as spend")
        return self


class ChannelIndex(BaseModel):
    channel: str
    index: float
    sd_ratio: float
    best_calendar: list[float]


class IndexResponse(BaseModel):
    channels: list[ChannelIndex]
    quality: str
    version: str = md.__version__


class FlightingRequest(Nuisance):
    n_weeks: int = Field(52, ge=12, le=156)
    prior: PriorIn = PriorIn()
    spend_cap: float = Field(2.0, gt=1.0, le=5.0)
    quality: Literal["fast", "standard"] = "fast"


class FlightingResponse(BaseModel):
    calendar: list[float]
    expected_log_variance: float
    version: str = md.__version__


class InformationRequest(Nuisance):
    spend: dict[str, list[float]]
    controls: dict[str, list[float]] | None = None
    alpha: float | list[float] = 0.5
    shape: float | list[float] = 2.0
    ratio: float | list[float] = 1.0
    contribution: float | list[float] = 1.0
    noise_sd: float = Field(1.0, gt=0)

    @model_validator(mode="after")
    def check(self):
        IndexRequest(spend=self.spend, controls=self.controls)
        return self


class InformationResponse(BaseModel):
    channels: list[str]
    roas_relative_sd: list[float]
    version: str = md.__version__


def _frame(series):
    return None if not series else np.column_stack([series[k] for k in series])


def run_index(req: IndexRequest) -> IndexResponse:
    names = list(req.spend)
    spend = np.column_stack([req.spend[k] for k in names])
    res = md.identifiability_index(
        spend,
        priors=req.prior.to_prior(),
        controls=_frame(req.controls),
        trend=req.trend,
        n_fourier=req.n_fourier,
        **QUALITY[req.quality],
    )
    channels = [
        ChannelIndex(
            channel=name,
            index=float(res.index[i]),
            sd_ratio=float(res.sd_ratio[i]),
            best_calendar=[float(v) for v in res.best_calendars[f"channel_{i}"]],
        )
        for i, name in enumerate(names)
    ]
    return IndexResponse(channels=channels, quality=req.quality)


def run_flighting(req: FlightingRequest) -> FlightingResponse:
    q = QUALITY[req.quality]
    res = md.optimal_flighting(
        req.n_weeks,
        prior=req.prior.to_prior(),
        spend_cap=req.spend_cap,
        trend=req.trend,
        n_fourier=req.n_fourier,
        draws=q["draws_design"],
        iterations=q["iterations"],
        restarts=q["restarts"],
    )
    return FlightingResponse(
        calendar=[float(v) for v in res.calendar],
        expected_log_variance=float(res.expected_log_variance),
    )


def run_information(req: InformationRequest) -> InformationResponse:
    names = list(req.spend)
    spend = np.column_stack([req.spend[k] for k in names])
    res = md.fisher_information(
        spend,
        alpha=req.alpha,
        shape=req.shape,
        ratio=req.ratio,
        contribution=req.contribution,
        noise_sd=req.noise_sd,
        controls=_frame(req.controls),
        trend=req.trend,
        n_fourier=req.n_fourier,
    )
    return InformationResponse(
        channels=names, roas_relative_sd=[float(v) for v in res.roas_relative_sd]
    )
