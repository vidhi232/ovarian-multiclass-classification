import pandas as pd

from src.common.data_loader import load_datasets
from src.common.trainer import train_and_evaluate_model
from src.config import MODEL_NAMES, REPORTS_DIR


def main():
    train_ds, val_ds, test_ds, class_names, num_classes = load_datasets()

    results = []

    for model_name in MODEL_NAMES:
        summary = train_and_evaluate_model(
            model_name=model_name,
            train_ds=train_ds,
            val_ds=val_ds,
            test_ds=test_ds,
            class_names=class_names,
            num_classes=num_classes
        )
        results.append(summary)

    df = pd.DataFrame(results)
    df = df.sort_values(by="weighted_f1", ascending=False)
    csv_path = REPORTS_DIR / "all_models_comparison.csv"
    df.to_csv(csv_path, index=False)

    print("\nAll model results saved to:")
    print(csv_path)
    print(df)


if __name__ == "__main__":
    main()