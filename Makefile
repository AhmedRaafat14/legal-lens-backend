# Makefile for LLM Project Dev Workflow using system Python

VENV_NAME=venv
BIN_PATH=$(VENV_NAME)/bin

.PHONY: help setup install run ui lint format test clean

# Target: help - Display callable targets in Makefile
help:
	@echo "Available commands:"
	@echo "  make setup          Create a virtual environment"
	@echo "  make install        Install dependencies from requirements.txt"
	@echo "  make install-hooks" Install git hooks that runs before commiting to git
	@echo "  make run          	 Run FastAPI app (Uvicorn)"
	@echo "  make ui             Run Streamlit UI"
	@echo "  make up             Run FastAPI app and Streamlit UI"
	@echo "  make lint           Run ruff linter"
	@echo "  make format         Format code using black"
	@echo "  make test           Run tests using pytest"
	@echo "  make test-file      Run a specific test file (usage: make test-file test_weather_tool.py)"
	@echo "  make clean          Cleanup cache and bytecode files"

# Target: setup - Create a virtual environment
setup:
	python3 -m venv $(VENV_NAME)
	@echo "✔️  Virtual environment created. Run 'source ${BIN_PATH}/activate' to activate."

# Target: install - Install dependencies from requirements.txt
install:
	${BIN_PATH}/pip install --upgrade pip
	${BIN_PATH}/pip install -r requirements.txt

# Target: install-hooks - Install git hooks that runs before commiting to git
install-hooks:
	${BIN_PATH}/pre-commit install
	${BIN_PATH}/pre-commit autoupdate

# Target: run - Run FastAPI app (Uvicorn)
run:
	${BIN_PATH}/uvicorn app.main:app --reload --host=0.0.0.0 --port=8001

# Target: ui - Run Streamlit UI
ui:
	${BIN_PATH}/streamlit run app/ui/app.py

# Target: up - Run FastAPI app and Streamlit UI
up: run-bg ui

# Target: run-bg - Run FastAPI app in the background
run-bg:
	${BIN_PATH}/uvicorn app.main:app --reload --host=0.0.0.0 --port=8001 &

# Target: lint - Run ruff linter
lint:
	${BIN_PATH}/ruff check app/ tests/

# Target: format - Format code using black
format:
	${BIN_PATH}/black app/ tests/

# Target: test - Run tests using pytest
test:
	DISABLE_LOGGING=true ${BIN_PATH}/pytest -v tests/

# Target: test-file - Run a specific test file (usage: make test-file test_weather_tool.py)
test-file:
	DISABLE_LOGGING=true ${BIN_PATH}/pytest -v $(shell find tests -name $(filter-out $@,$(MAKECMDGOALS)))

# Target: clean - Cleanup cache and bytecode files
clean:
	find . -type d -name "__pycache__" -exec rm -r {} +
	rm -rf .pytest_cache .mypy_cache

# Special target to handle arguments for test-file
%:
	@:
