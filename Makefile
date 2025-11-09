.PHONY: help install train serve test docker-build docker-up docker-down clean

help:  ## Show this help message
	@echo 'Usage: make [target]'
	@echo ''
	@echo 'Available targets:'
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-15s %s\n", $$1, $$2}'

install:  ## Install dependencies
	pip install -r requirements.txt
	python -m ipykernel install --user --name=titanic-env

train:  ## Train the model
	python scripts/train_model.py

serve:  ## Run the API server locally
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

test:  ## Run tests
	pytest tests/ -v --cov=app --cov=src

lint:  ## Run code quality checks
	black --check app/ src/ scripts/
	flake8 app/ src/ scripts/
	mypy app/ src/ scripts/

format:  ## Format code
	black app/ src/ scripts/

docker-build:  ## Build Docker image
	docker-compose build

docker-up:  ## Start Docker containers
	docker-compose up -d

docker-down:  ## Stop Docker containers
	docker-compose down

docker-logs:  ## View Docker logs
	docker-compose logs -f

clean:  ## Clean temporary files
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	rm -rf build/ dist/ .coverage htmlcov/

notebook:  ## Start Jupyter notebook
	jupyter notebook notebooks/

setup:  ## Initial project setup
	mkdir -p logs data/raw data/processed models/evaluation
	cp .env.example .env 2>/dev/null || echo "No .env.example found"
	@echo "Setup complete! Edit .env if needed, then run 'make install'"

all: install train serve  ## Install, train, and serve

