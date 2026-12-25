# One application instance. Build from the repository root:  docker compose -f deploy/docker-compose.yml build
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-deps -e .
RUN useradd --system --uid 10001 qeeg && mkdir -p data experiments reports && chown -R qeeg /app
USER qeeg
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
# one process per container: run progress and cancellation live in that process, so scale by adding containers
CMD ["uvicorn", "qeeg_pipeline.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "30"]
