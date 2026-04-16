.PHONY: install dev lint test train predict explain memory eda

install:
	pip install -e .

dev:
	pip install -e .[dev]

lint:
	ruff check src tests

test:
	pytest

train:
	python scripts/train_model.py

predict:
	python scripts/predict.py

explain:
	python scripts/explain_and_recommend.py

memory:
	python scripts/show_memory.py

eda:
	python scripts/run_eda.py
