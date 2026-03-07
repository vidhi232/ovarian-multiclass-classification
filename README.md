# Ovarian Cancer Multiclass Classification Benchmark

This project performs multiclass ovarian histopathology classification using ImageNet-pretrained transfer learning models.

## Models compared
- MobileNetV2
- ResNet50
- DenseNet121
- EfficientNetB0
- EfficientNetV2B0
- ConvNeXtTiny

## Pipeline
1. Download dataset from Kaggle
2. Prepare train/val/test split
3. Train each model in 2 stages:
   - classifier head training
   - fine-tuning upper backbone layers
4. Evaluate using:
   - test accuracy
   - precision
   - recall
   - F1-score
   - confusion matrix

## Commands

### Train one model
python -m src.experiments.train_one_model --model mobilenetv2

### Train all models
python -m src.experiments.train_all_models

### Re-evaluate a saved model
python -m src.evaluation.evaluate_saved_model --model_file mobilenetv2_best_finetuned.keras

### Compare final results
python -m src.evaluation.compare_results