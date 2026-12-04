# Web service

A FastAPI API and a Streamlit interface over `mmm-design`, in one Docker
image.

| Endpoint | Input | Output |
| --- | --- | --- |
| `GET /health` | | status and version |
| `POST /index` | weekly spend per channel, optional controls, prior, quality | identifiability index, sd ratio and best calendar per channel |
| `POST /flighting` | number of weeks, prior, spend cap | recommended calendar as multiples of mean spend |
| `POST /information` | spend, carryover, shape, operating point, contribution, noise | Cramer-Rao relative sd of each marginal ROAS |

Interactive documentation of the API is at `/docs` once it runs. Requests
accept 20 to 260 weeks and up to 8 channels. `quality: "fast"` answers in
seconds; `"standard"` uses the settings of the papers and takes minutes.

Example request:

```json
POST /index
{
  "spend": {"tv": [10.2, 9.8, ...], "search": [20.0, 2.0, ...]},
  "prior": {"alpha": [0.5, 0.12], "shape": [2.0, 0.3], "ratio": [1.0, 0.35]},
  "quality": "fast"
}
```

The interface has two tabs: diagnose a history (an example dataset or an
uploaded CSV, one row per week) and plan a calendar.

## Running

The image is built and tested by the Service workflow on every change, and
published from main to `ghcr.io/alberto-denicolo/mmm-design`. With Docker:

```
docker run -p 8080:8080 ghcr.io/alberto-denicolo/mmm-design            # API
docker run -p 8501:8501 ghcr.io/alberto-denicolo/mmm-design \
    streamlit run service/ui.py --server.port 8501                     # interface
```

Without Docker, from the repository root:

```
uv venv .venv-service --python 3.12
uv pip install --python .venv-service -r envs/service/requirements-lock.txt
uv pip install --python .venv-service --no-deps -e .
.venv-service/bin/uvicorn service.api:app --port 8080
.venv-service/bin/streamlit run service/ui.py
```
