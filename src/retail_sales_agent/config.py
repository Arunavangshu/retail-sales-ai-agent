from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ProjectConfig:
    raw_data_dir: Path
    processed_data_dir: Path
    artifacts_dir: Path
    memory_path: Path
    validation_days: int = 30
    random_state: int = 42
    n_estimators: int = 220
    max_depth: int = 16
    min_samples_leaf: int = 2
    max_train_rows: int | None = None
    model_type: str = "random_forest"
    lgbm_objective: str = "regression"
    lgbm_tweedie_variance_power: float = 1.2
    enable_zero_correction: bool = False
    zero_prob_threshold: float = 0.6
    zero_shrink_factor: float = 0.15
    exclude_categorical_features: tuple[str, ...] = ()
    exclude_numeric_features: tuple[str, ...] = ()


def load_config(config_path: str | Path = "configs/base.yaml") -> ProjectConfig:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    paths = cfg["paths"]
    training = cfg.get("training", {})
    project = cfg.get("project", {})

    return ProjectConfig(
        raw_data_dir=Path(paths["raw_data_dir"]),
        processed_data_dir=Path(paths["processed_data_dir"]),
        artifacts_dir=Path(paths["artifacts_dir"]),
        memory_path=Path(paths["memory_path"]),
        validation_days=int(training.get("validation_days", 30)),
        random_state=int(project.get("random_state", 42)),
        n_estimators=int(training.get("n_estimators", 220)),
        max_depth=int(training.get("max_depth", 16)),
        min_samples_leaf=int(training.get("min_samples_leaf", 2)),
        max_train_rows=(int(training["max_train_rows"]) if training.get("max_train_rows") else None),
        model_type=str(training.get("model_type", "random_forest")),
        lgbm_objective=str(training.get("lgbm_objective", "regression")),
        lgbm_tweedie_variance_power=float(training.get("lgbm_tweedie_variance_power", 1.2)),
        enable_zero_correction=bool(training.get("enable_zero_correction", False)),
        zero_prob_threshold=float(training.get("zero_prob_threshold", 0.6)),
        zero_shrink_factor=float(training.get("zero_shrink_factor", 0.15)),
        exclude_categorical_features=tuple(training.get("exclude_categorical_features", [])),
        exclude_numeric_features=tuple(training.get("exclude_numeric_features", [])),
    )
