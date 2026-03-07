import argparse

from src.common.data_loader import load_datasets
from src.common.trainer import train_and_evaluate_model
from src.config import MODEL_NAMES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=MODEL_NAMES)
    args = parser.parse_args()

    train_ds, val_ds, test_ds, class_names, num_classes = load_datasets()

    summary = train_and_evaluate_model(
        model_name=args.model,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        class_names=class_names,
        num_classes=num_classes
    )

    print("\nFinished.")
    print(summary)


if __name__ == "__main__":
    main()