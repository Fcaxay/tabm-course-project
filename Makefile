.PHONY: help install lint format test docs precommit clean prepare train aggregate figures

help:
	@echo "Targets: install lint format test docs precommit prepare train aggregate figures clean"

install:
	python -m pip install -r requirements.txt
	python -m pip install -e ".[dev]"

lint:
	python -m black --check .
	python -m isort --check-only .
	python -m flake8 --jobs=1 src tests scripts setup.py docs/conf.py
	python -m mypy src scripts
	python -m ruff check .
	python -m ruff format --check .

format:
	python -m black .
	python -m isort .

test:
	python -m pytest -q --cov=tabm_project --cov-report=term-missing

docs:
	python -m sphinx -b html docs docs/_build

precommit:
	pre-commit run --all-files

prepare:
	python -m tabm_project.cli prepare --config configs/default.yaml

train:
	python -m tabm_project.cli run-all --config configs/default.yaml

aggregate:
	python scripts/aggregate_results.py --config configs/default.yaml

figures:
	python scripts/make_figures.py --config configs/default.yaml

clean:
	python -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]; [p.unlink(missing_ok=True) for p in pathlib.Path('.').rglob('*.pyc')]"
	python -c "import pathlib, shutil; [shutil.rmtree(pathlib.Path(p), ignore_errors=True) for p in ('.pytest_cache', '.ruff_cache', '.mypy_cache', '.coverage', 'htmlcov', 'build', 'dist')]"
