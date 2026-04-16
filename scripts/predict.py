"""Entrypoint for batch inference and submission generation."""

from retail_sales_agent.pipeline.predict import run_inference


if __name__ == "__main__":
    # Loads the persisted model artifact and writes a Kaggle-compatible
    # submission CSV to the artifacts directory.
    submission_path = run_inference()
    print("Saved submission:", submission_path)
