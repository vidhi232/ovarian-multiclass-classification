from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"

TRAIN_DIR = PROCESSED_DIR / "train"
VAL_DIR = PROCESSED_DIR / "val"
TEST_DIR = PROCESSED_DIR / "test"

OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
MODELS_DIR = BASE_DIR / "saved_models"

for folder in [
    DATASET_DIR, RAW_DIR, PROCESSED_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR,
    OUTPUTS_DIR, PLOTS_DIR, REPORTS_DIR, PREDICTIONS_DIR, MODELS_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 10

HEAD_LR = 1e-3
FINE_TUNE_LR = 1e-5

FINE_TUNE_AT = {
    "mobilenetv2": 100,
    "resnet50": 140,
    "densenet121": 300,
    "efficientnetb0": 180,
    "efficientnetv2b0": 200,
    "convnexttiny": 200,
}

MODEL_NAMES = [
    "classiccnn",
    "mobilenetv2",
    "resnet50",
    "densenet121",
    "efficientnetb0",
    "efficientnetv2b0",
    "convnexttiny",
]