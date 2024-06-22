import tensorflow as tf
import keras
import numpy as np
from matplotlib import pyplot as plt

img_path = keras.utils.get_file(
    fname="cat.jpg",
    origin="https://img-datasets.s3.amazonaws.com/cat.jpg")


def get_img_array(img_path, target_size):
    img = keras.utils.load_img(
        img_path, target_size=target_size)
    array = keras.utils.img_to_array(img)
    array = np.expand_dims(array, axis=0)
    return array


img_tensor = get_img_array(img_path, target_size=(180, 180))

model = keras.applications.xception.Xception(
    weights="imagenet",
    include_top=False)

for layer in model.layers:
    if isinstance(layer, (keras.layers.Conv2D, keras.layers.SeparableConv2D)):
        print(layer.name)

layer_name = "block8_sepconv3"
layer = model.get_layer(name=layer_name)
feature_extractorer = keras.Model(inputs=model.input, outputs=layer.output)

activation = feature_extractorer(
    keras.applications.xception.preprocess_input(img_tensor)
)


def compute_loss(feature_extractor, image, filter_index):
    activation = feature_extractor(image)
    filter_activation = activation[:, 2:-2, 2:-2, filter_index]
    return tf.reduce_mean(filter_activation)

@tf.function
def gradient_ascent_step(feature_extractor, image, filter_index, learning_rate):
    with tf.GradientTape() as tape:
        tape.watch(image)
        loss = compute_loss(feature_extractor, image, filter_index)

    grads = tape.gradient(loss, image)
    grads = tf.math.l2_normalize(grads)
    image += learning_rate * grads
    return image

img_width = 200
img_height = 200
def generate_filter_pattern(feature_extractor, filter_index, iterations=30,
                            learning_rate=10.):
    image = tf.random.uniform(
        minval=0.4,
        maxval=0.6,
        shape=(1, img_width, img_height, 3))
    for i in range(iterations):
        image = gradient_ascent_step(feature_extractor, image, filter_index, learning_rate)
    return image[0].numpy()


def deprocess_image(image):
    image -= image.mean()
    image /= image.std()
    image *= 64
    image += 128
    image = np.clip(image, 0, 255).astype("uint8")
    image = image[25:-25, 25:-25, :]
    return image


def PlotLayersFilterResponse(model_layer, max_filter_cnt=16,
                             iterations=10, learning_rate=10.):
    side_len = 1
    while side_len*side_len < max_filter_cnt:
        side_len += 1

    fig, axes = plt.subplots(side_len, side_len, figsize=(15, 15))

    for i in range(side_len*side_len):
        if i // side_len == side_len:
            break
        ax = axes[i % side_len][i // side_len]
        img = generate_filter_pattern(model_layer,
                                      filter_index=i,
                                      iterations=iterations,
                                      learning_rate=learning_rate)
        img = deprocess_image(img)
        ax.imshow(img)
        ax.set_title(f"filter #{i}", size=30//(side_len/4))
        ax.axis('off')

    fig.suptitle(f"iter: {iterations}, lr: {learning_rate}", size=35)
    fig.tight_layout()
    plt.show()


iterations = 10
learning_rate = 10.

PlotLayersFilterResponse(feature_extractorer, max_filter_cnt=16,
                         iterations=30, learning_rate=10.)



