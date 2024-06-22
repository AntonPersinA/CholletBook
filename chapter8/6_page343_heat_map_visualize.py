import tensorflow as tf
import keras
import numpy as np
from matplotlib import pyplot as plt


model = keras.applications.xception.Xception(weights="imagenet")


img_path = keras.utils.get_file(
    fname="elephant.jpg",
    origin="https://img-datasets.s3.amazonaws.com/elephant.jpg"
)


def get_img_array(img_path, size=(299, 299)):
    img = keras.utils.load_img(img_path, target_size=size)
    result = keras.utils.img_to_array(img)
    result = np.expand_dims(result, axis=0)
    result = keras.applications.xception.preprocess_input(result)
    return result

img = get_img_array(img_path, size=(299, 299))

preds = model.predict(img)
print(keras.applications.xception.decode_predictions(preds, top=3))


last_conv_layer_name = "block14_sepconv2_act"
classifier_layer_names = [
    "avg_pool",
    "predictions",
]
last_conv_layer = model.get_layer(last_conv_layer_name)
last_conv_layer_model = keras.Model(model.inputs, last_conv_layer.output)

classifier_input = keras.Input(shape=last_conv_layer.output.shape[1:])
x = classifier_input
for layer_name in classifier_layer_names:
    x = model.get_layer(layer_name)(x)
classifier_model = keras.Model(classifier_input, x)


