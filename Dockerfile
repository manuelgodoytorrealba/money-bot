FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY main.py ./
COPY config ./config
COPY data ./data

RUN pip install --no-cache-dir .

CMD ["python", "main.py"]
