# Contributing

## Branch and commit

- Keep `main` runnable.
- Create short-lived branches such as `feature/...`, `fix/...`, `docs/...`, or `experiment/...`.
- Use Conventional Commits, for example `feat(train): add early stopping` or `fix(data): handle missing values`.
- Keep one logical change per commit.

## Before opening a pull request

```powershell
black --check src tests scripts setup.py docs/conf.py
isort --check-only src tests scripts setup.py docs/conf.py
flake8 --jobs=1 src tests scripts setup.py docs/conf.py
mypy src scripts
ruff check .
ruff format --check .
pytest -q
```

Use the pull request template in `.github/PULL_REQUEST_TEMPLATE.md` and describe
what changed, how it was verified, and whether results or data splits changed.
You can also install the local hooks once with `pre-commit install` and run
`pre-commit run --all-files` before committing.

## Data and secrets

- Do not commit `data/raw/`, `data/processed/`, `data/cache/`, `.env`, tokens,
  personal data, or model checkpoints.
- Do not tune on the test split. Use the validation split for model selection.
- Keep split files and small metadata JSON files traceable.

## Experiments

- Save one `metrics.json`, `config.json`, and `run_info.json` per run under
  `results/raw/<dataset>/<run_id>/`.
- Rebuild summary tables and figures with `scripts/aggregate_results.py` and
  `scripts/make_figures.py`; do not hand-edit result tables.
