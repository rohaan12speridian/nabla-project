.PHONY: help install test experiments clean

help:
	@echo "make install      install nabla and the development extras"
	@echo "make test         run the full test suite"
	@echo "make experiments  reproduce every result in the README"
	@echo "make clean        remove caches and generated results"

install:
	pip install -e ".[dev]"

test:
	python -m pytest tests -v

experiments:
	python experiments/01_mlp_digits.py
	python experiments/02_transformer_addition.py
	python experiments/03_ablations.py
	python experiments/04_optimizers.py

clean:
	rm -rf .pytest_cache **/__pycache__ results/*.json results/*.png results/*.log
