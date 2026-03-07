import tensorflow as tf


def get_backbone_and_preprocess(model_name: str, img_size):
    input_shape = (img_size[0], img_size[1], 3)

    if model_name == "mobilenetv2":
        backbone = tf.keras.applications.MobileNetV2(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape
        )
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

    elif model_name == "resnet50":
        backbone = tf.keras.applications.ResNet50(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape
        )
        preprocess = tf.keras.applications.resnet.preprocess_input

    elif model_name == "densenet121":
        backbone = tf.keras.applications.DenseNet121(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape
        )
        preprocess = tf.keras.applications.densenet.preprocess_input

    elif model_name == "efficientnetb0":
        backbone = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape
        )
        preprocess = tf.keras.applications.efficientnet.preprocess_input

    elif model_name == "efficientnetv2b0":
        backbone = tf.keras.applications.EfficientNetV2B0(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape
        )
        preprocess = tf.keras.applications.efficientnet_v2.preprocess_input

    elif model_name == "convnexttiny":
        backbone = tf.keras.applications.ConvNeXtTiny(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape
        )
        preprocess = tf.keras.applications.convnext.preprocess_input

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return backbone, preprocess