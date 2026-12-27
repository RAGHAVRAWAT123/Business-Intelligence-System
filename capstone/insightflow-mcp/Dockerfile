FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --no-cache-dir \
    --timeout 120 --retries 5 \
    torch --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir \
    --timeout 120 --retries 5 \
    -r requirements.txt \
    && useradd --create-home --uid 10001 app \
    && mkdir -p /home/app/.cache/huggingface \
    && chown -R app:app /home/app

COPY --chown=app:app backend ./backend
COPY --chown=app:app frontend ./frontend
COPY --chown=app:app scripts ./scripts

USER app

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
