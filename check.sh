#!/usr/bin/env bash

set -e

echo "formatting with black..."
black ai_assistant main.py

echo "checking with mypy..."
mypy ai_assistant main.py --exclude "backup|venv|sandbox|migrations|tests"

echo "checking with ruff..."
ruff check ai_assistant main.py --fix
