FROM python:3.12.12-slim-bookworm AS base
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock ./
ENV PATH="/app/.venv/bin:${PATH}" PYTHONUNBUFFERED=1

FROM base AS web-deps
RUN uv sync --locked --only-group serving --no-cache

FROM web-deps AS serving
COPY mlops_practice/ mlops_practice/
CMD ["uvicorn", "mlops_practice.serving:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]

FROM web-deps AS demo
COPY mlops_practice/demo.py mlops_practice/__init__.py mlops_practice/
COPY mlops_practice/demo_static/ mlops_practice/demo_static/
CMD ["uvicorn", "mlops_practice.demo:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log"]

FROM base AS training
RUN uv sync --locked --no-default-groups --no-install-project --no-cache
COPY mlops_practice/ mlops_practice/
COPY configs/ configs/
ARG GIT_COMMIT
ENV GIT_COMMIT=${GIT_COMMIT}
ENTRYPOINT ["python", "-m", "mlops_practice.train"]
