"""FastAPI service: identifiability index, recommended calendar, Fisher information.

uvicorn service.api:app --port 8080
"""

from fastapi import FastAPI

import mmm_design as md
from service.core import (
    FlightingRequest,
    FlightingResponse,
    IndexRequest,
    IndexResponse,
    InformationRequest,
    InformationResponse,
    run_flighting,
    run_index,
    run_information,
)

app = FastAPI(
    title="mmm-design",
    version=md.__version__,
    description=(
        "How informative is a spend history for a marketing mix model, and "
        "which calendar should a channel run next. Spend is weekly, one series "
        "per channel; every series is divided by its mean. "
        "Documentation: https://alberto-denicolo.github.io/mmm-design/"
    ),
)


@app.get("/health")
def health():
    return {"status": "ok", "version": md.__version__}


@app.post("/index", response_model=IndexResponse)
def index(req: IndexRequest):
    """Identifiability index of each channel, and its best calendar."""
    return run_index(req)


@app.post("/flighting", response_model=FlightingResponse)
def flighting(req: FlightingRequest):
    """Calendar that is best on average over the prior, as multiples of mean spend."""
    return run_flighting(req)


@app.post("/information", response_model=InformationResponse)
def information(req: InformationRequest):
    """Cramer-Rao relative sd of each channel's marginal ROAS at given parameters."""
    return run_information(req)
