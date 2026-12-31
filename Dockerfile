FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
# EXTRAS=train pulls in torch, transformers and peft (CPU build by default). Use EXTRAS=train,qlora on a CUDA host.
ARG EXTRAS=train
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --extra-index-url ${TORCH_INDEX} ".[${EXTRAS}]" \
    && useradd -m app && mkdir -p /app/data /app/runs && chown -R app /app/data /app/runs
COPY alembic.ini ./
COPY migrations ./migrations
COPY configs ./configs
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["studio", "serve", "--host", "0.0.0.0", "--port", "8000"]
