"""Entrypoint for generating EDA tables, plots, and markdown report."""

from retail_sales_agent.analysis.eda import run_full_eda


if __name__ == "__main__":
    # Executes the complete EDA flow and prints output file paths so users can
    # quickly open generated artifacts.
    outputs = run_full_eda()
    for k, v in outputs.items():
        print(f"{k}: {v}")
