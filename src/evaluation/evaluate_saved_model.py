import argparse
import numpy as np
import tensorflow as tf

from src.common.data_loader import load_datasets
from src.common.metrics_utils import evaluate_predictions
from src.config import MODELS_DIR, REPORTS_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_file", type=str, required=True)
    args = parser.parse_args()

    _, _, test_ds, class_names, _ = load_datasets()
    model = tf.keras.models.load_model(MODELS_DIR / args.model_file)

    y_true = []
    y_pred = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        model_name=args.model_file.replace(".keras", ""),
        save_dir=REPORTS_DIR
    )

    print("Evaluation completed.")


if __name__ == "__main__":
    main()