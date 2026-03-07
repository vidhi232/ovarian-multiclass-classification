import tensorflow as tf
import numpy as np
import argparse
from pathlib import Path
from src.config import IMG_SIZE

# Class names from dataset
CLASS_NAMES = [
    "Clear_Cell",
    "Endometri",
    "Mucinous",
    "Non_Cancerous",
    "Serous"
]


def load_and_preprocess_image(image_path):
    img = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE)
    img_array = tf.keras.utils.img_to_array(img)

    # normalize
    img_array = img_array / 255.0

    # add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to image"
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained model"
    )

    args = parser.parse_args()

    image_path = Path(args.image)
    model_path = Path(args.model)

    print("\nLoading model...")
    model = tf.keras.models.load_model(model_path)

    print("Processing image...")
    img = load_and_preprocess_image(image_path)

    preds = model.predict(img)[0]

    # get top 3 predictions
    top_indices = np.argsort(preds)[::-1][:3]

    print("\nTop Predictions")
    print("------------------")

    for i, idx in enumerate(top_indices):
        class_name = CLASS_NAMES[idx]
        confidence = preds[idx] * 100
        print(f"{i + 1}. {class_name} — {confidence:.2f}%")

if __name__ == "__main__":
    main()