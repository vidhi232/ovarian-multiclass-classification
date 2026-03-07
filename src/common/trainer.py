import numpy as np
import tensorflow as tf

from src.config import (
    MODELS_DIR, PLOTS_DIR, REPORTS_DIR,
    INITIAL_EPOCHS, FINE_TUNE_EPOCHS,
    HEAD_LR, FINE_TUNE_LR, FINE_TUNE_AT
)
from src.models.model_factory import build_model, compile_model, unfreeze_top_layers
from src.common.callbacks_utils import get_phase1_callbacks, get_phase2_callbacks
from src.common.metrics_utils import plot_history, evaluate_predictions
from src.common.utils import save_json


def train_and_evaluate_model(model_name, train_ds, val_ds, test_ds, class_names, num_classes):
    print(f"\n========== {model_name.upper()} ==========")

    model, backbone = build_model(model_name, num_classes)
    model = compile_model(model, learning_rate=HEAD_LR)

    phase1_best_path = str(MODELS_DIR / f"{model_name}_best_phase1.keras")
    phase2_best_path = str(MODELS_DIR / f"{model_name}_best_finetuned.keras")
    final_model_path = MODELS_DIR / f"{model_name}_final.keras"

    print("Phase 1: Training classifier head...")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
        callbacks=get_phase1_callbacks(phase1_best_path)
    )

    # Special case: classic CNN has no pretrained backbone, so no fine-tuning stage
    if model_name == "classiccnn":
        print("Classic CNN detected: skipping fine-tuning phase.")

        model.save(final_model_path)

        print("Loading best phase 1 checkpoint for test evaluation...")
        best_model = tf.keras.models.load_model(phase1_best_path)

        test_loss, test_acc = best_model.evaluate(test_ds, verbose=1)

        y_true = []
        y_pred = []

        for images, labels in test_ds:
            preds = best_model.predict(images, verbose=0)
            y_true.extend(np.argmax(labels.numpy(), axis=1))
            y_pred.extend(np.argmax(preds, axis=1))

        report_dict = evaluate_predictions(
            y_true=y_true,
            y_pred=y_pred,
            class_names=class_names,
            model_name=model_name,
            save_dir=REPORTS_DIR
        )

        summary = {
            "model_name": model_name,
            "test_loss": float(test_loss),
            "test_accuracy": float(test_acc),
            "macro_precision": float(report_dict["macro avg"]["precision"]),
            "macro_recall": float(report_dict["macro avg"]["recall"]),
            "macro_f1": float(report_dict["macro avg"]["f1-score"]),
            "weighted_f1": float(report_dict["weighted avg"]["f1-score"]),
            "class_names": class_names
        }

        save_json(summary, REPORTS_DIR / f"{model_name}_summary.json")

        print(f"{model_name} test accuracy: {test_acc:.4f}")
        return summary

    # Transfer learning models continue with fine-tuning
    print("Phase 2: Fine-tuning top layers...")
    model = unfreeze_top_layers(
        model=model,
        backbone=backbone,
        fine_tune_at=FINE_TUNE_AT[model_name],
        learning_rate=FINE_TUNE_LR
    )

    total_epochs = INITIAL_EPOCHS + FINE_TUNE_EPOCHS
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=total_epochs,
        initial_epoch=history1.epoch[-1] + 1,
        callbacks=get_phase2_callbacks(phase2_best_path)
    )

    model.save(final_model_path)

    print("Loading best fine-tuned checkpoint for test evaluation...")
    best_model = tf.keras.models.load_model(phase2_best_path)

    test_loss, test_acc = best_model.evaluate(test_ds, verbose=1)

    y_true = []
    y_pred = []

    for images, labels in test_ds:
        preds = best_model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    report_dict = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        model_name=model_name,
        save_dir=REPORTS_DIR
    )

    plot_history(
        history1=history1,
        history2=history2,
        model_name=model_name,
        phase1_epochs=INITIAL_EPOCHS,
        save_dir=PLOTS_DIR
    )

    summary = {
        "model_name": model_name,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "macro_precision": float(report_dict["macro avg"]["precision"]),
        "macro_recall": float(report_dict["macro avg"]["recall"]),
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "weighted_f1": float(report_dict["weighted avg"]["f1-score"]),
        "class_names": class_names
    }

    save_json(summary, REPORTS_DIR / f"{model_name}_summary.json")

    print(f"{model_name} test accuracy: {test_acc:.4f}")
    return summary