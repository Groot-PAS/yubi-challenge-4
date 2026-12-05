FROM python:3.10.16-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

RUN apt-get update \
    && apt-get install -y --no-install-recommends make=4.3-4.1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 voiceguard \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/sh voiceguard

WORKDIR /app

COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --default-timeout=120 --retries=5 --require-hashes --no-deps -r /app/requirements.lock

COPY pyproject.toml Makefile README.md SUBMISSION.md AUDIT_NOTES.md /app/
COPY configs /app/configs
COPY src /app/src
COPY tests /app/tests

RUN mkdir -p /app/data /app/results \
    && chown -R voiceguard:voiceguard /app

USER voiceguard

CMD ["make", "run"]
