PYTHON ?= python
PROJECT := ai_factor_portfolios
VENV ?= .venv

.PHONY: help setup install dev lint format test coverage notebooks data-prototype experiment backtest mlflow ui api run-api clean

help:
	@echo "Available targets:"
	@echo "  setup             Create virtual environment and install project"
	@echo "  install           Install project in editable mode"
	@echo "  dev               Install project with dev extras and pre-commit"
	@echo "  lint              Run ruff, black --check, isort --check"
	@echo "  format            Format code with black and isort"
	@echo "  test              Run pytest suite"
	@echo "  coverage          Run pytest with coverage report"
	@echo "  data-prototype    Download prototype datasets (yfinance, FRED)"
	@echo "  experiment        Launch experiment via Hydra/MLflow (RUN=<config>)"
	@echo "  backtest          Run backtest with Hydra config"
	@echo "  mlflow            Launch MLflow UI"
	@echo "  api               Run FastAPI service"

setup:
	python -m venv $(VENV)
	$(VENV)/bin/pip install -U pip
	$(VENV)/bin/pip install -e .

install:
	$(PYTHON) -m pip install -e .

dev:
	$(PYTHON) -m pip install -e .[dev]
	pre-commit install

lint:
	ruff check src tests
	black --check src tests
	isort --check-only src tests

format:
	black src tests
	isort src tests

test:
	pytest -m "not integration"

coverage:
	pytest --cov=$(PROJECT) --cov-report=term-missing

data-prototype:
	$(PYTHON) -m src.data.ingest_prices --config-name prototype
	$(PYTHON) -m src.data.ingest_factors --config-name prototype

experiment:
	@if [ -z "$(RUN)" ]; then echo "Usage: make experiment RUN=<config>"; exit 1; fi
	$(PYTHON) -m src.models.train --config-name $(RUN)

backtest:
	@if [ -z "$(RUN)" ]; then echo "Usage: make backtest RUN=<config>"; exit 1; fi
	$(PYTHON) -m src.backtest.engine --config-name $(RUN) $(ARGS)

mlflow:
	mlflow ui

api:
	uvicorn src.api.serve:app --reload

clean:
	find . -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf .pytest_cache .coverage mlruns
