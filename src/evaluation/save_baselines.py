from src.config import REPORTS_DIR
from src.common.utils import save_json


def main():
    baseline_results = [
        {
            "model_name": "mobilenetv2_initial_baseline",
            "test_loss": 1.3363,
            "test_accuracy": 0.4605,
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "weighted_f1": None,
            "class_names": ["Clear_Cell", "Endometri", "Mucinous", "Non_Cancerous", "Serous"],
            "notes": "Initial baseline model with frozen MobileNetV2 backbone before benchmark optimization"
        },
        {
            "model_name": "mobilenetv2_old_finetune",
            "test_loss": 0.8153,
            "test_accuracy": 0.6974,
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "weighted_f1": None,
            "class_names": ["Clear_Cell", "Endometri", "Mucinous", "Non_Cancerous", "Serous"],
            "notes": "Earlier fine-tuned MobileNetV2 version before final benchmark pipeline"
        }
    ]

    for result in baseline_results:
        save_json(result, REPORTS_DIR / f"{result['model_name']}_summary.json")

    print("Baseline summary files saved successfully.")


if __name__ == "__main__":
    main()