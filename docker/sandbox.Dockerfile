FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir pytest ruff pydantic

RUN groupadd --gid 10001 harness \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/sh harness

WORKDIR /workspace
USER 10001:10001
