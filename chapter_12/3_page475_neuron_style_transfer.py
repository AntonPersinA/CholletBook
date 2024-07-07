import tensorflow as tf
import keras
import numpy as np
from matplotlib import pyplot as plt

base_image_path = "https://img-datasets.s3.amazonaws.com/sf.jpg"
base_path_to_download = base_image_path.replace("/", "")
base_image_path = keras.utils.get_file(
    base_path_to_download, origin=base_image_path
)

style_image_path = "https://img-datasets.s3.amazonaws.com/starry_night.jpg"
style_path_to_download = style_image_path.replace("/", "")
style_reference_image_path = keras.utils.get_file(
    fname=style_path_to_download,
    origin=style_image_path)


original_width, original_height = keras.utils.load_img(base_image_path).size
img_height = 400
img_width = round(original_width * img_height / original_height)



# fig, axes = plt.subplots(1, 2, figsize=(12, 6))
# axes[0].imshow(keras.utils.load_img(base_image_path))
# axes[1].imshow(keras.utils.load_img(style_reference_image_path))
#
# axes[0].set_title("Original Image")
# axes[1].set_title("Style Image")
#
# plt.show()




def preprocess_image(image_path):
    img = keras.utils.load_img(
        image_path, target_size=(img_height, img_width))
    img = keras.utils.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = keras.applications.vgg19.preprocess_input(img)
    return img


def deprocess_image(img):
    img = img.reshape((img_height, img_width, 3))
    img[:, :, 0] += 103.939
    img[:, :, 1] += 116.779
    img[:, :, 2] += 123.68
    img = img[:, :, ::-1]
    img = np.clip(img, 0, 255).astype("uint8")
    return img


model = keras.applications.vgg19.VGG19(weights="imagenet", include_top=False)

outputs_dict = dict([(layer.name, layer.output) for layer in model.layers])
feature_extractor = keras.Model(inputs=model.inputs, outputs=outputs_dict)


def content_loss(base_img, combination_img):
    return tf.reduce_sum(tf.square(combination_img - base_img))


def gram_matrix(x):
    x = tf.transpose(x, (2, 0, 1))
    features = tf.reshape(x, (tf.shape(x)[0], -1))
    gram = tf.matmul(features, tf.transpose(features))
    return gram


def style_loss(style_img, combination_img):
    S = gram_matrix(style_img)
    C = gram_matrix(combination_img)
    channels = 3
    size = img_height * img_width
    return tf.reduce_sum(tf.square(S - C)) / (4.0 * (channels ** 2) * (size ** 2))


def total_variation_loss(x):
    a = tf.square(
        x[:, : img_height - 1, : img_width - 1, :] - x[:, 1:, : img_width - 1, :]
    )
    b = tf.square(
        x[:, : img_height - 1, : img_width - 1, :] - x[:, : img_height - 1, 1:, :]
    )
    return tf.reduce_sum(tf.pow(a + b, 1.25))


style_layer_names = [
    "block1_conv1",
    "block2_conv1",
    "block3_conv1",
    "block4_conv1",
    "block5_conv1",
]
content_layer_name = "block5_conv2"
total_variation_weight = 1e-6
style_weight = 1e-6
content_weight = 2.5e-8



def compute_loss(combination_image, base_image, style_reference_image):
    input_tensor = tf.concat(
        [base_image, style_reference_image, combination_image], axis=0)
    features = feature_extractor(input_tensor)
    loss = tf.zeros(shape=())
    layer_features = features[content_layer_name]
    base_image_features = layer_features[0, :, :, :]
    combination_features = layer_features[2, :, :, :]
    loss = loss + content_weight * content_loss(
        base_image_features, combination_features
    )
    for layer_name in style_layer_names:
        layer_features = features[layer_name]
        style_reference_features = layer_features[1, :, :, :]
        combination_features = layer_features[2, :, :, :]
        style_loss_value = style_loss(
            style_reference_features, combination_features)
        loss += (style_weight / len(style_layer_names)) * style_loss_value
    loss += total_variation_weight * total_variation_loss(combination_image)
    return loss






@tf.function
def compute_loss_and_grads(combination_image, base_image, style_reference_image):
    with tf.GradientTape() as tape:
        loss = compute_loss(combination_image, base_image, style_reference_image)
    grads = tape.gradient(loss, combination_image)
    return loss, grads

optimizer = keras.optimizers.SGD(
    keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=100.0, decay_steps=100, decay_rate=0.96
    )
)

base_image = preprocess_image(base_image_path)
style_reference_image = preprocess_image(style_reference_image_path)
combination_image = tf.Variable(preprocess_image(base_image_path))

base_image_to_plt = keras.utils.load_img(base_image_path)
style_reference_image_to_plt = keras.utils.load_img(style_reference_image_path)



iterations = 4000
for i in range(1, iterations + 1):
    loss, grads = compute_loss_and_grads(
        combination_image, base_image, style_reference_image
    )
    optimizer.apply_gradients([(grads, combination_image)])
    if i % 100 == 0:
        print(f"Iteration {i}: loss={loss:.2f}")
        img = deprocess_image(combination_image.numpy())


        fig, axes = plt.subplots(1, 3, figsize=(12, 5))
        axes[0].imshow(base_image_to_plt)
        axes[1].imshow(style_reference_image_to_plt)
        axes[2].imshow(img)

        axes[0].set_title("Original Image")
        axes[1].set_title("Style Image")
        axes[2].set_title("Combined Image")

        fig.suptitle(f"Iteration {i}: loss={loss:.2f}\n"
                     f"total_variation_weight={total_variation_weight}, "
                     f"style_weight={style_weight}, "
                     f"content_weight={content_weight}")
        plt.tight_layout()
        plt.show()



































