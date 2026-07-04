FROM nvidia/cuda:13.0.0-cudnn-devel-ubuntu24.04

# Prevent interactive prompts during apt install
ENV DEBIAN_FRONTEND=noninteractive

# Install uv (pin minor version for reproducibility)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Configure uv for container environment
ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=manual \
    UV_COMPILE_BYTECODE=1 \
    VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Pin Python version explicitly (uv manages the install)
RUN uv python install 3.13

# Stage 1: Install dependencies only (no project source yet)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Stage 2: Copy source and install project
COPY *.py ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# No default entrypoint — specify command on run:
#   docker run --gpus all freq-attn-mask python main.py
#   docker run --gpus all freq-attn-mask python train_eval.py
