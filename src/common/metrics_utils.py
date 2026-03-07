import json
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


def plot_history(history1, history2, model_name: str, phase1_epochs: int, save_dir: Path):
    acc = history1.history["accuracy"] + history2.history["accuracy"]
    val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
    loss = history1.history["loss"] + history2.history["loss"]
    val_loss = history1.history["val_loss"] + history2.history["val_loss"]

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(acc, label="Train Accuracy")
    plt.plot(val_acc, label="Val Accuracy")
    plt.axvline(x=phase1_epochs - 1, linestyle="--", label="Fine-tune Start")
    plt.title(f"{model_name} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(loss, label="Train Loss")
    plt.plot(val_loss, label="Val Loss")
    plt.axvline(x=phase1_epochs - 1, linestyle="--", label="Fine-tune Start")
    plt.title(f"{model_name} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_dir / f"{model_name}_training_history.png")
    plt.close()


def evaluate_predictions(y_true, y_pred, class_names, model_name: str, save_dir: Path):
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )
    report_text = classification_report(
        y_true, y_pred, target_names=class_names
    )

    with open(save_dir / f"{model_name}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    with open(save_dir / f"{model_name}_classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, xticks_rotation=45)
    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_dir / f"{model_name}_confusion_matrix.png")
    plt.close()

    return report_dict