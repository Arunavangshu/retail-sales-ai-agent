# Retail Sales AI Agent

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[Contributing Guide](CONTRIBUTING.md)

End-to-end Store Sales forecasting pipeline with an explainability and recommendation layer.

## What This Project Does

- trains forecasting models (RandomForest or LightGBM) from Kaggle Store Sales data
- builds calendar, promotions, transactions, oil, store context, payday, and earthquake features
- evaluates models with RMSLE and $R^2$
- generates Kaggle submission files
- creates narrative recommendations and persists them in local agent memory

## Data Requirements

Place these files in `data/raw/`:

- `train.csv`
- `test.csv`
- `stores.csv`
- `transactions.csv`
- `oil.csv`
- `holidays_events.csv`
- `sample_submission.csv`

## Repository Layout

- `src/retail_sales_agent/`: core package code
- `configs/`: reusable YAML configs
- `scripts/`: runnable entry scripts
- `tests/`: unit tests
- `artifacts/`: generated outputs (ignored by git except placeholders)
- `memory/`: local recommendation memory log

## Environment Setup

1. Create and activate a Python environment (3.9+).
2. Install dependencies:

```bash
pip install -e .
```

Optional development dependencies:

```bash
pip install -e .[dev]
```

## Runbook

Run EDA:

```bash
python scripts/run_eda.py
```

Train model with default config:

```bash
python scripts/train_model.py
```

Generate predictions/submission:

```bash
python scripts/predict.py
```

Generate recommendations from prediction + feature importance artifacts:

```bash
python scripts/explain_and_recommend.py
```

Inspect memory summary:

```bash
python scripts/show_memory.py
```

Optional diagnostics and experiments:

```bash
python scripts/check_new_features.py
python scripts/run_ablation.py --config configs/base.yaml --sample-frac 0.2
python scripts/tune_and_diagnose.py
```

## Make Targets

```bash
make install
make dev
make lint
make test
make eda
make train
make predict
make explain
make memory
```

## Config Notes

- `configs/base.yaml`: baseline training config
- `configs/fast.yaml`: reduced runtime config
- `configs/lightgbm_tweedie.yaml`: LightGBM Tweedie objective
- `configs/lgbm_tweedie_full_reduced.yaml`: full-data reduced-feature refit setup
- `configs/random_forest.yaml`: RandomForest baseline

## Artifact Policy

Generated files under `artifacts/`, `logs/`, `memory/`, and processed datasets are ignored by git.
This keeps the repository small and reproducible. Regenerate outputs locally by running scripts above.

## GitHub Publish Checklist

1. Verify tests and lint:

```bash
make lint
make test
```

2. Confirm cleanup and status:

```bash
git status
```

3. Commit and push:

```bash
git add .
git commit -m "Clean project artifacts and refresh docs"
git push origin <branch-name>
```

## Notes

- Training uses all rows after pre-open filtering (`date >= store_open_date` where `store_open_date` is first non-zero-sales date per store).
- Feature engineering is shared between training and inference through common loader/feature modules.
- Keep leakage checks strict when adding new features.

## Project Links

- [README](README.md)
- [Contributing](CONTRIBUTING.md)
- [License](LICENSE)
