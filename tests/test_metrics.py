import numpy as np

from retail_sales_agent.evaluation.metrics import rmsle


def test_rmsle_perfect_prediction_is_zero() -> None:
    y_true = np.array([1.0, 2.0, 5.0])
    y_pred = np.array([1.0, 2.0, 5.0])
    assert rmsle(y_true, y_pred) == 0.0


def test_rmsle_handles_negative_predictions() -> None:
    y_true = np.array([0.0, 10.0])
    y_pred = np.array([-5.0, 10.0])
    assert rmsle(y_true, y_pred) >= 0.0
