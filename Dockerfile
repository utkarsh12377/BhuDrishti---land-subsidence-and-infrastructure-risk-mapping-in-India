# API + website. The heavy processing (HyP3, MintPy, training) runs elsewhere; this image only
# serves exported results from web/data.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BHUDRISHTI_ROOT=/app

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"
COPY configs ./configs
COPY web ./web

RUN useradd --create-home --uid 1000 app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "bhudrishti.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
