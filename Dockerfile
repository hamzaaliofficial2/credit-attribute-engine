# Serving image: FastAPI + delta-rs reads the Delta tables directly, so no JVM is needed here.
# The Spark jobs (load / compute / bench) run where a JDK 17 is available (see CI).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 CREDIT_ATTRS_LAKE=/data/lake CREDIT_ATTRS_CATALOG=/app/catalog/attributes.yaml
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY catalog ./catalog
RUN pip install --no-deps . && pip install deltalake pandas pyarrow pyyaml fastapi uvicorn \
    && useradd --create-home svc
USER svc
EXPOSE 8630
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8630/healthz')"
CMD ["credit-attrs", "serve", "--port", "8630"]
