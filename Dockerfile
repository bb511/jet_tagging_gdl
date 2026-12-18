# syntax=docker/dockerfile:1.6
#
# An image for running this repository on a GPU cluster, with the environment
# poetry.lock pins: Python 3.11 (the data record's loader needs 3.11 or later), torch
# 2.9.1+cu126 from the PyTorch index and lightning 2.6. The torch wheels bring the CUDA
# runtime, so a plain Python base suffices; the driver is the host's. The repository is
# cloned in each container rather than copied in, so the image changes only when the
# lock does.
#
#   docker build --platform linux/amd64 -t <registry>/jet_tagging_gdl:dev .
#   docker push <registry>/jet_tagging_gdl:dev

ARG PYTHON_IMAGE=python:3.11-slim-bookworm
# The version that wrote poetry.lock; an older one may refuse the lock's format.
ARG POETRY_VERSION=2.4.1

############################
# builder
############################
FROM ${PYTHON_IMAGE} AS builder
ARG POETRY_VERSION

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_CREATE=false \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates \
 && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv \
 && pip install --upgrade pip setuptools wheel \
 && pip install "poetry==${POETRY_VERSION}"

WORKDIR /deps
COPY pyproject.toml poetry.lock /deps/

# package-mode is false, so only the dependencies are installed: with the dev group
# (pytest, pre-commit), for the tests, and without the optional group hgq.
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/root/.cache/pypoetry \
    poetry install --no-ansi --no-root

############################
# runtime
############################
FROM ${PYTHON_IMAGE} AS dev

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1

# sqlite3 for reading the Optuna study databases in place. gcc and libc6-dev for torch.compile:
# Triton builds its GPU launcher with a C compiler at first use, and fails without one.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      gcc \
      libc6-dev \
      bash \
      vim \
      less \
      procps \
      htop \
      tmux \
      openssh-client \
      git \
      rsync \
      curl \
      wget \
      sqlite3 \
      ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

WORKDIR /workspace
CMD ["bash"]
