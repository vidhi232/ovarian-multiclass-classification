import tensorflow as tf
from src.config import IMG_SIZE
from src.models.backbones import get_backbone_and_preprocess
from src.models.classic_cnn import build_classic_cnn


def build_model(model_name: str, num_classes: int):
    # Classic CNN (no transfer learning)
    if model_name == "classiccnn":
        model = build_classic_cnn(num_classes)
        return model, None

    backbone, preprocess = get_backbone_and_preprocess(model_name, IMG_SIZE)

    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.10),
    ], name="data_augmentation")

    backbone.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")
    x = data_augmentation(inputs)
    x = preprocess(x)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="classifier")(x)

    model = tf.keras.Model(inputs, outputs, name=f"{model_name}_classifier")
    return model, backbone


def compile_model(model, learning_rate: float):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def unfreeze_top_layers(model, backbone, fine_tune_at: int, learning_rate: float):
    # Classic CNN has no pretrained backbone to fine-tune
    if backbone is None:
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        return model

    backbone.trainable = True

    for layer in backbone.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model