import pandas as pd
import matplotlib.pyplot as plt

from src.config import REPORTS_DIR, PLOTS_DIR


def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def plot_metric(df, metric, title, filename):
    plot_df = df.dropna(subset=[metric]).copy()
    if plot_df.empty:
        print(f"No valid values found for {metric}, skipping plot.")
        return

    plt.figure(figsize=(12, 6))
    plt.bar(plot_df["model_name"], plot_df[metric])
    plt.title(title)
    plt.xlabel("Model")
    plt.ylabel(metric.replace("_", " ").title())
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename)
    plt.close()


def main():
    summary_files = sorted(REPORTS_DIR.glob("*_summary.json"))

    if not summary_files:
        print("No summary files found.")
        return

    rows = []
    for file in summary_files:
        series = pd.read_json(file, typ="series")
        rows.append(series)

    final_df = pd.DataFrame(rows)

    numeric_cols = [
        "test_loss",
        "test_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]

    for col in numeric_cols:
        if col in final_df.columns:
            final_df[col] = safe_numeric(final_df[col])

    final_df = final_df.sort_values(by="test_accuracy", ascending=False)

    output_csv = REPORTS_DIR / "final_comparison_table.csv"
    final_df.to_csv(output_csv, index=False)

    print("\nFinal comparison table:")
    print(final_df)
    print(f"\nSaved comparison table to: {output_csv}")

    # Main comparison plots
    plot_metric(
        final_df,
        metric="test_accuracy",
        title="Model Comparison - Test Accuracy",
        filename="comparison_test_accuracy.png"
    )

    plot_metric(
        final_df,
        metric="test_loss",
        title="Model Comparison - Test Loss",
        filename="comparison_test_loss.png"
    )

    plot_metric(
        final_df,
        metric="macro_f1",
        title="Model Comparison - Macro F1 Score",
        filename="comparison_macro_f1.png"
    )

    plot_metric(
        final_df,
        metric="weighted_f1",
        title="Model Comparison - Weighted F1 Score",
        filename="comparison_weighted_f1.png"
    )

    plot_metric(
        final_df,
        metric="macro_precision",
        title="Model Comparison - Macro Precision",
        filename="comparison_macro_precision.png"
    )

    plot_metric(
        final_df,
        metric="macro_recall",
        title="Model Comparison - Macro Recall",
        filename="comparison_macro_recall.png"
    )

    print("\nPlots saved successfully in outputs/plots/")


if __name__ == "__main__":
    main()