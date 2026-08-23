FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY data ./data
COPY scripts ./scripts
RUN python -m rul_maintenance.train

EXPOSE 8000
CMD ["uvicorn", "rul_maintenance.api:app", "--host", "0.0.0.0", "--port", "8000"]
