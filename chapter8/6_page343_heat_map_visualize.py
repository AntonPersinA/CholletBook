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


with tf.GradientTape() as tape:
    last_conv_layer_output = last_conv_layer_model(img)
    tape.watch(last_conv_layer_output)
    preds = classifier_model(last_conv_layer_output)
    top_pred_index = tf.argmax(preds[0])
    top_pred_value = preds[:, top_pred_index]

grads = tape.gradient(top_pred_value, last_conv_layer_output)


pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2)).numpy()
last_conv_layer_output = last_conv_layer_output.numpy()[0]
for i in range(pooled_grads.shape[-1]):
    last_conv_layer_output[:, :, i] *= pooled_grads[i]

heatmap = np.mean(last_conv_layer_output, axis=-1)
# print(heatmap)

heatmap = np.maximum(heatmap, 0)
heatmap /= np.max(heatmap)
plt.matshow(heatmap)
plt.title("maximum used")
plt.show()

# heatmap -= np.min(heatmap)
# heatmap /= np.max(heatmap)
# plt.matshow(heatmap)
# plt.show()

import matplotlib.cm as cm
from matplotlib.pyplot import get_cmap

img = keras.utils.load_img(img_path)
img = keras.utils.img_to_array(img)
heatmap = np.uint8(255 * heatmap)

jet = get_cmap("jet")
jet_colors = jet(np.arange(256))[:, :3]
jet_heatmap = jet_colors[heatmap]

jet_heatmap = keras.utils.array_to_img(jet_heatmap)
jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
jet_heatmap = keras.utils.img_to_array(jet_heatmap)

superimposed_img = jet_heatmap * 0.4 + img #уровень прозрачности тепловой карты 40%
superimposed_img = keras.utils.array_to_img(superimposed_img)

superimposed_img.show()

