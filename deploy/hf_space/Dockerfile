FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    ADHARA_SOUL_DIR=/tmp/adhara_soul \
    ADHARA_DEVICE=cpu \
    ADHARA_DTYPE=fp32 \
    ADHARA_PRESET=tiny

WORKDIR /app

COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY neural /app/neural
COPY evaluation /app/evaluation
COPY deploy/hf_space/entrypoint.py /app/entrypoint.py

RUN useradd -m -u 1000 user && \
    mkdir -p /tmp/adhara_soul && \
    chown -R user:user /app /tmp/adhara_soul

USER user
EXPOSE 7860

CMD ["python", "/app/entrypoint.py"]
