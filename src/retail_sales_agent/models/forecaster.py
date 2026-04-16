from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class SalesForecaster:
    def __init__(
        self,
        categorical_features: list[str],
        numeric_features: list[str],
        model_type: str = "random_forest",
        random_state: int = 42,
        n_estimators: int = 220,
        max_depth: int | None = 16,
        min_samples_leaf: int = 2,
        alpha: float = 0.0005,
        l1_ratio: float = 0.15,
        verbose: int = 0,
        lgbm_objective: str = "regression",
        lgbm_tweedie_variance_power: float = 1.2,
        enable_zero_correction: bool = False,
        zero_prob_threshold: float = 0.6,
        zero_shrink_factor: float = 0.15,
    ) -> None:
        self.categorical_features = categorical_features
        self.numeric_features = numeric_features
        self.model_type = model_type
        self.enable_zero_correction = enable_zero_correction
        self.zero_prob_threshold = zero_prob_threshold
        self.zero_shrink_factor = zero_shrink_factor
        self.zero_classifier: LogisticRegression | None = None

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    categorical_features,
                ),
                ("num", "passthrough", numeric_features),
            ]
        )

        if model_type == "random_forest":
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
                n_jobs=-1,
                verbose=verbose,
            )
        elif model_type == "extra_trees":
            model = ExtraTreesRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
                n_jobs=-1,
                verbose=verbose,
            )
        elif model_type == "elastic_net":
            model = ElasticNet(
                alpha=alpha,
                l1_ratio=l1_ratio,
                random_state=random_state,
                max_iter=4000,
            )
        elif model_type == "lightgbm":
            try:
                from lightgbm import LGBMRegressor
            except ImportError as exc:
                raise ImportError("lightgbm is required for model_type='lightgbm'. Install it with pip.") from exc

            model = LGBMRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_child_samples=min_samples_leaf,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective=lgbm_objective,
                tweedie_variance_power=lgbm_tweedie_variance_power,
                random_state=random_state,
                n_jobs=-1,
                verbosity=verbose,
            )
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        self.pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])

    def fit(self, frame: pd.DataFrame, target: str = "sales") -> None:
        x = frame[self.categorical_features + self.numeric_features]
        y = np.clip(frame[target].values, 0, None)
        self.pipeline.fit(x, y)

        if self.enable_zero_correction:
            y_zero = (np.asarray(frame[target].values) <= 0).astype(int)
            if np.unique(y_zero).size > 1:
                preprocessor = self.pipeline.named_steps["preprocessor"]
                x_transformed = preprocessor.transform(x)
                self.zero_classifier = LogisticRegression(
                    max_iter=400,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=42,
                )
                self.zero_classifier.fit(x_transformed, y_zero)
            else:
                self.zero_classifier = None

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.categorical_features + self.numeric_features]
        preds = self.pipeline.predict(x)

        if self.enable_zero_correction and self.zero_classifier is not None:
            preprocessor = self.pipeline.named_steps["preprocessor"]
            x_transformed = preprocessor.transform(x)
            zero_prob = self.zero_classifier.predict_proba(x_transformed)[:, 1]
            high_zero_prob = zero_prob >= self.zero_prob_threshold
            preds = np.where(high_zero_prob, preds * self.zero_shrink_factor, preds)

        return np.clip(preds, 0, None)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "categorical_features": self.categorical_features,
                "numeric_features": self.numeric_features,
                "model_type": self.model_type,
                "enable_zero_correction": self.enable_zero_correction,
                "zero_prob_threshold": self.zero_prob_threshold,
                "zero_shrink_factor": self.zero_shrink_factor,
                "zero_classifier": self.zero_classifier,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "SalesForecaster":
        payload = joblib.load(path)
        obj = cls(
            categorical_features=payload["categorical_features"],
            numeric_features=payload["numeric_features"],
            model_type=payload.get("model_type", "random_forest"),
            enable_zero_correction=payload.get("enable_zero_correction", False),
            zero_prob_threshold=payload.get("zero_prob_threshold", 0.6),
            zero_shrink_factor=payload.get("zero_shrink_factor", 0.15),
        )
        obj.pipeline = payload["pipeline"]
        obj.zero_classifier = payload.get("zero_classifier")
        return obj

    def feature_importance(self) -> pd.DataFrame:
        preprocessor = self.pipeline.named_steps["preprocessor"]
        model = self.pipeline.named_steps["model"]

        feature_names = preprocessor.get_feature_names_out()
        if hasattr(model, "feature_importances_"):
            importance = model.feature_importances_
        elif hasattr(model, "coef_"):
            coef = model.coef_
            importance = np.abs(np.ravel(coef))
        else:
            raise ValueError("Model does not expose feature_importances_ or coef_ for importance extraction")

        out = pd.DataFrame({"feature": feature_names, "importance": importance})
        out = out.sort_values("importance", ascending=False).reset_index(drop=True)
        return out
