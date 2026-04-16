# Contributing

Thanks for contributing to this project.

## Prerequisites

- Python 3.9+
- Kaggle Store Sales raw files in `data/raw/`

## Local Setup

1. Create and activate a virtual environment.
2. Install package and dev dependencies:

```bash
pip install -e .
pip install -e .[dev]
```

## Development Workflow

1. Create a branch:

```bash
git checkout -b feature/<short-description>
```

2. Make focused changes.
3. Run checks locally before opening a PR:

```bash
make lint
PYTHONPATH=src pytest -q
```

4. If your change affects training/inference behavior, also run the relevant scripts:

```bash
python scripts/train_model.py
python scripts/predict.py
```

5. Update docs when behavior, configs, or run steps change.

## Code Style

- Keep changes minimal and targeted.
- Prefer clear function names and small, testable units.
- Add concise comments only where logic is non-obvious.
- Avoid introducing unrelated refactors in the same PR.

## Testing Guidelines

- Add or update tests in `tests/` for behavior changes.
- Keep tests deterministic.
- For environment-specific import issues, use:

```bash
PYTHONPATH=src pytest -q
```

## Data and Artifacts

- Do not commit generated files from `artifacts/`, `logs/`, `memory/`, or `data/processed/`.
- Regenerate outputs locally as needed.

## Pull Request Checklist

- [ ] Lint and tests pass locally
- [ ] Docs/README updated if needed
- [ ] No large generated files committed
- [ ] Change is scoped and explained clearly
- [ ] Config changes include rationale in PR description

## Commit Message Suggestions

Use short, descriptive messages, for example:

- `feat: add new temporal feature`
- `fix: correct pre-open filtering logic`
- `docs: refresh run instructions`
