"""Entrypoint for training the forecasting model.

This script is intentionally small so the full training logic stays in the
package pipeline module. Use it for local runs and CI commands.
"""

from retail_sales_agent.pipeline.train import run_training


if __name__ == "__main__":
    # Runs training using the default configuration unless overridden inside
    # the pipeline implementation.
    metrics = run_training()
    print("Training metrics:", metrics)
