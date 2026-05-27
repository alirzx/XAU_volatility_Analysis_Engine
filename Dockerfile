FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV PYTHONPATH=/app

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

COPY configs ./configs
COPY src ./src
COPY main.py README.md setup.py ./

RUN mkdir -p artifacts data/sequences data/splits reports logs

EXPOSE 8000 8501

CMD ["python", "-m", "src.api"]
