.PHONY: install train evaluate test lint serve frontend docker-build docker-up clean

install:
	pip install -e ".[dev]"

train:
	python -m rul_maintenance.train

evaluate:
	python scripts/evaluate_on_test_set.py

test:
	python -m pytest -q

lint:
	python -m ruff check src tests scripts

serve:
	python -m uvicorn rul_maintenance.api:app --reload --port 8000

frontend:
	python -m http.server 8080 --directory frontend

docker-build:
	docker build -t rul-maintenance .

docker-up:
	docker compose up --build

clean:
	rm -rf models/*.joblib models/*.json .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
