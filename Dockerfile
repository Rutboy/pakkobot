FROM ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv
FROM python:3.15.2-slim-bookworm@sha256:498829c717b1e59fc42f0e7865eafe4e04ca0f70a3769d4ae70ba218df54507c AS dependencies

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_NO_CACHE=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

FROM python:3.15.2-slim-bookworm@sha256:498829c717b1e59fc42f0e7865eafe4e04ca0f70a3769d4ae70ba218df54507c

ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1 \\
    PATH="/app/.venv/bin:${PATH}" \\
    HEALTHCHECK_PATH="/tmp/pakko-polling"

WORKDIR /app

COPY --from=dependencies /app/.venv /app/.venv
COPY pakko ./pakko

RUN groupadd --gid 10001 pakko \\
    && useradd --uid 10001 --gid 10001 --no-create-home pakko \\
    && install -d -o pakko -g pakko /app/data

VOLUME ["/app/data"]

USER 10001:10001
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=3 \\
    CMD ["python", "-m", "pakko.healthcheck"]

CMD ["python", "-m", "pakko.main"]
