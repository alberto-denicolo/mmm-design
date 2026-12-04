# mmm-design web service: the API by default, the Streamlit interface with
#   docker run -p 8501:8501 IMAGE streamlit run service/ui.py --server.port 8501
FROM python:3.12-slim

# Links the image to the repository on GitHub, so that the workflow token may
# publish it and the package page shows the repository.
LABEL org.opencontainers.image.source="https://github.com/alberto-denicolo/mmm-design" \
      org.opencontainers.image.description="mmm-design web service: API and Streamlit interface" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8080

WORKDIR /app
COPY envs/service/requirements-lock.txt envs/service/requirements-lock.txt
RUN pip install -r envs/service/requirements-lock.txt

COPY pyproject.toml README.md LICENSE ./
COPY src src
RUN pip install --no-deps .

COPY service service
COPY data/external data/external

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8080
# Cloud Run sets PORT; the shell form lets it through.
CMD uvicorn service.api:app --host 0.0.0.0 --port ${PORT}
