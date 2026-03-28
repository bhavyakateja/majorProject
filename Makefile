# Makefile for KrishiDrishti AI
# Convenient commands for development and deployment

.PHONY: help install setup clean train evaluate api ui docker test lint format docs

# Default target
.DEFAULT_GOAL := help

# Variables
PYTHON := python
PIP := pip
STREAMLIT := streamlit
UVICORN := uvicorn
DOCKER := docker
DOCKER_COMPOSE := docker-compose

# Colors for output
BLUE := \033[0;34m
GREEN := \033[0;32m
YELLOW := \033[0;33m
RED := \033[0;31m
NC := \033[0m # No Color

# ==================== Help ====================
help: ## Show this help message
	@echo "$(BLUE)KrishiDrishti AI - Available Commands$(NC)"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "$(GREEN)%-20s$(NC) %s\n", $$1, $$2}'

# ==================== Setup ====================
install: ## Install Python dependencies
	@echo "$(BLUE)Installing dependencies...$(NC)"
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "$(GREEN)Dependencies installed successfully!$(NC)"

setup: ## Complete project setup (install + create directories)
	@echo "$(BLUE)Setting up project...$(NC)"
	$(MAKE) install
	mkdir -p data/train data/val data/test
	mkdir -p weights logs reports feedback
	@echo "$(GREEN)Project setup complete!$(NC)"

install-dev: ## Install development dependencies
	@echo "$(BLUE)Installing development dependencies...$(NC)"
	$(PIP) install -r requirements.txt
	$(PIP) install pytest pytest-cov black flake8 isort mkdocs mkdocs-material
	@echo "$(GREEN)Development dependencies installed!$(NC)"

# ==================== Development ====================
train: ## Start model training
	@echo "$(BLUE)Starting training...$(NC)"
	$(PYTHON) training/train.py

train-stage1: ## Run only stage 1 training (linear probing)
	@echo "$(BLUE)Running stage 1 training...$(NC)"
	$(PYTHON) training/train.py --stage 1

train-stage2: ## Run only stage 2 training (fine-tuning)
	@echo "$(BLUE)Running stage 2 training...$(NC)"
	$(PYTHON) training/train.py --stage 2

evaluate: ## Evaluate trained model
	@echo "$(BLUE)Evaluating model...$(NC)"
	$(PYTHON) training/evaluate.py --checkpoint weights/best_model.pth

predict: ## Run inference on single image (requires IMAGE_PATH)
	@echo "$(BLUE)Running prediction...$(NC)"
	$(PYTHON) inference/predictor.py --image $(IMAGE_PATH)

# ==================== Server ====================
api: ## Start FastAPI backend server
	@echo "$(BLUE)Starting API server...$(NC)"
	$(UVICORN) backend.main:app --host 0.0.0.0 --port 8000 --reload

api-prod: ## Start API in production mode
	@echo "$(BLUE)Starting API server (production)...$(NC)"
	$(UVICORN) backend.main:app --host 0.0.0.0 --port 8000 --workers 4

ui: ## Start Streamlit frontend
	@echo "$(BLUE)Starting Streamlit UI...$(NC)"
	$(STREAMLIT) run frontend/app.py

# ==================== Docker ====================
docker-build: ## Build Docker image
	@echo "$(BLUE)Building Docker image...$(NC)"
	$(DOCKER) build -t krishidrishti-ai:latest .
	@echo "$(GREEN)Docker image built successfully!$(NC)"

docker-run: ## Run Docker container
	@echo "$(BLUE)Running Docker container...$(NC)"
	$(DOCKER) run -p 8000:8000 -v $(PWD)/weights:/app/weights krishidrishti-ai:latest

docker-up: ## Start all services with docker-compose
	@echo "$(BLUE)Starting Docker services...$(NC)"
	$(DOCKER_COMPOSE) up -d
	@echo "$(GREEN)Services started!$(NC)"

docker-down: ## Stop all services
	@echo "$(BLUE)Stopping Docker services...$(NC)"
	$(DOCKER_COMPOSE) down
	@echo "$(GREEN)Services stopped!$(NC)"

docker-logs: ## View Docker logs
	$(DOCKER_COMPOSE) logs -f

docker-rebuild: ## Rebuild and restart Docker services
	@echo "$(BLUE)Rebuilding Docker services...$(NC)"
	$(DOCKER_COMPOSE) up -d --build

# ==================== Testing ====================
test: ## Run all tests
	@echo "$(BLUE)Running tests...$(NC)"
	pytest tests/ -v

test-cov: ## Run tests with coverage
	@echo "$(BLUE)Running tests with coverage...$(NC)"
	pytest tests/ -v --cov=. --cov-report=html --cov-report=term
	@echo "$(GREEN)Coverage report generated in htmlcov/$(NC)"

test-model: ## Test model components
	@echo "$(BLUE)Testing model components...$(NC)"
	pytest tests/test_model.py -v

test-api: ## Test API endpoints
	@echo "$(BLUE)Testing API endpoints...$(NC)"
	pytest tests/test_api.py -v

# ==================== Code Quality ====================
lint: ## Run code linting
	@echo "$(BLUE)Running linters...$(NC)"
	flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
	flake8 . --count --exit-zero --max-complexity=10 --max-line-length=100 --statistics

format: ## Format code with black and isort
	@echo "$(BLUE)Formatting code...$(NC)"
	black . --line-length 100
	isort . --profile black
	@echo "$(GREEN)Code formatted!$(NC)"

format-check: ## Check code formatting without making changes
	@echo "$(BLUE)Checking code format...$(NC)"
	black . --check --line-length 100
	isort . --check-only --profile black

type-check: ## Run type checking with mypy
	@echo "$(BLUE)Running type checks...$(NC)"
	mypy . --ignore-missing-imports

# ==================== Documentation ====================
docs: ## Generate documentation
	@echo "$(BLUE)Generating documentation...$(NC)"
	mkdocs build
	@echo "$(GREEN)Documentation generated in site/$(NC)"

docs-serve: ## Serve documentation locally
	@echo "$(BLUE)Serving documentation at http://localhost:8080$(NC)"
	mkdocs serve -a 0.0.0.0:8080

# ==================== Deployment ====================
export-onnx: ## Export model to ONNX format
	@echo "$(BLUE)Exporting model to ONNX...$(NC)"
	$(PYTHON) deployment/export_onnx.py --model weights/best_model.pth --output weights/model.onnx

benchmark: ## Benchmark model inference
	@echo "$(BLUE)Benchmarking model...$(NC)"
	$(PYTHON) deployment/export_onnx.py --benchmark

# ==================== Cleaning ====================
clean: ## Clean temporary files and cache
	@echo "$(BLUE)Cleaning temporary files...$(NC)"
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.orig" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .coverage htmlcov/
	@echo "$(GREEN)Cleaned!$(NC)"

clean-all: clean ## Clean everything including logs and reports
	@echo "$(BLUE)Cleaning all generated files...$(NC)"
	rm -rf logs/* reports/* feedback/*
	@echo "$(GREEN)All cleaned!$(NC)"

clean-data: ## Clean data directories (WARNING: removes all data)
	@echo "$(RED)WARNING: This will delete all data files!$(NC)"
	@read -p "Are you sure? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		rm -rf data/train/* data/val/* data/test/*; \
		echo "$(GREEN)Data cleaned!$(NC)"; \
	fi

clean-weights: ## Clean model weights (WARNING: removes all weights)
	@echo "$(RED)WARNING: This will delete all model weights!$(NC)"
	@read -p "Are you sure? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		rm -rf weights/*; \
		echo "$(GREEN)Weights cleaned!$(NC)"; \
	fi

# ==================== Monitoring ====================
logs: ## View application logs
	tail -f logs/krishidrishti.log

logs-api: ## View API logs
	tail -f logs/api.log

logs-training: ## View training logs
	tail -f logs/training.log

tensorboard: ## Start TensorBoard for monitoring
	@echo "$(BLUE)Starting TensorBoard at http://localhost:6006$(NC)"
	tensorboard --logdir=logs/tensorboard --port=6006

# ==================== Utilities ====================
download-weights: ## Download pre-trained weights
	@echo "$(BLUE)Downloading pre-trained weights...$(NC)"
	# Add your download command here
	# wget https://your-model-url/best_model.pth -O weights/best_model.pth
	@echo "$(GREEN)Weights downloaded!$(NC)"

prepare-dataset: ## Prepare dataset for training
	@echo "$(BLUE)Preparing dataset...$(NC)"
	$(PYTHON) scripts/prepare_dataset.py
	@echo "$(GREEN)Dataset prepared!$(NC)"

analyze-feedback: ## Analyze user feedback
	@echo "$(BLUE)Analyzing feedback...$(NC)"
	$(PYTHON) feedback/feedback_logger.py --analyze

version: ## Show version information
	@echo "KrishiDrishti AI v1.0.0"
	@$(PYTHON) --version
	@echo "PyTorch: $$($(PYTHON) -c 'import torch; print(torch.__version__)')"

# ==================== CI/CD ====================
ci: lint test ## Run CI pipeline (lint + test)
	@echo "$(GREEN)CI pipeline completed!$(NC)"

pre-commit: format lint test ## Run pre-commit checks
	@echo "$(GREEN)Pre-commit checks passed!$(NC)"

# ==================== Quick Commands ====================
dev: ## Start development environment (API + UI)
	@echo "$(BLUE)Starting development environment...$(NC)"
	$(MAKE) -j2 api ui

all: setup train evaluate ## Complete workflow (setup + train + evaluate)
	@echo "$(GREEN)Complete workflow finished!$(NC)"

# ==================== Information ====================
info: ## Show project information
	@echo "$(BLUE)KrishiDrishti AI - Project Information$(NC)"
	@echo "Version: 1.0.0"
	@echo "Python: $$($(PYTHON) --version)"
	@echo "Dependencies: $$(grep -c '^[^#]' requirements.txt) packages"
	@echo "Project structure:"
	@tree -L 2 -I '__pycache__|*.pyc|venv|*.egg-info' .

status: ## Show project status
	@echo "$(BLUE)Project Status$(NC)"
	@echo "Model: $$(test -f weights/best_model.pth && echo '✓ Present' || echo '✗ Missing')"
	@echo "Config: $$(test -f config.yaml && echo '✓ Present' || echo '✗ Missing')"
	@echo "Training data: $$(ls -1 data/train 2>/dev/null | wc -l) classes"
	@echo "Validation data: $$(ls -1 data/val 2>/dev/null | wc -l) classes"
	@echo "Logs: $$(du -sh logs 2>/dev/null | cut -f1)"
	@echo "Reports: $$(ls -1 reports/*.pdf 2>/dev/null | wc -l) PDF reports"
