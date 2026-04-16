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

Run simple end-to-end Agent flow (forecast + explain + recommend + memory):

```bash
retail-agent agent --config configs/lgbm_tweedie_full_reduced.yaml
```

If you want the Agent to retrain before forecasting:

```bash
retail-agent agent --config configs/lgbm_tweedie_full_reduced.yaml --train-first
```

If you want to run without event-based adjustment:

```bash
retail-agent agent --config configs/lgbm_tweedie_full_reduced.yaml --no-enable-event-adjustments
```

## Simple Agent Learning Guide

This project now has a very simple Agent orchestrator in `src/retail_sales_agent/agent/simple_agent.py`.

The Agent is intentionally minimal and built from 5 clear steps:

1. **Forecast sales**
	- Uses the trained model to create predictions and submission artifacts.
	- Method: `forecast_sales()`

2. **Explain trends**
	- Reads prediction details + feature importance.
	- Produces plain-language explanations for why demand may be moving.
	- Method: `explain_trends()`

3. **Recommend pricing & promotions**
	- Generates practical strategy suggestions from forecast patterns.
	- Implemented inside `build_agent_report()` from recommender module.

4. **Apply simple event-based adjustments**
	- Applies small multipliers for holiday/event/makeup-workday/promo-weekend conditions.
	- Writes `submission_event_adjusted.csv` for easy comparison with the base forecast.
	- Method: `apply_event_adjustments()`

5. **Learn over time (memory)**
	- Stores each run's outputs in local memory (`memory/agent_memory.jsonl`).
	- Summarizes repeated recommendation patterns.
	- Method: `learn_from_run()`

You can think of this Agent loop as:

`Perceive (forecast) -> Reason (explain) -> Act (recommend + adjust) -> Learn (memory)`

## Suggested Learning References

1. **Google Agent Whitepaper (practical concepts)**
	- https://www.kaggle.com/whitepaper-agent-companion

2. **OpenAI Prompt Engineering Guide**
	- https://platform.openai.com/docs/guides/prompt-engineering

3. **Microsoft AutoGen (multi-agent patterns)**
	- https://microsoft.github.io/autogen/

4. **LangChain Agent Concepts**
	- https://python.langchain.com/docs/concepts/agents/

5. **ReAct Paper (reasoning + acting pattern)**
	- https://arxiv.org/abs/2210.03629

Learning order recommendation:

1. Understand the simple orchestrator in this repo first.
2. Add one new tool capability (for example, weather/event data fetch).
3. Add evaluation for recommendation quality.
4. Move to multi-agent frameworks only after the single-agent loop is stable.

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
