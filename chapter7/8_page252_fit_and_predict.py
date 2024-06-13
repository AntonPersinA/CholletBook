import tensorflow as tf
import keras
from keras.src.datasets import mnist
from keras import layers
import time

metric = keras.metrics.SparseCategoricalCrossentropy()

targets = [0, 1, 2]
predicts = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
metric.update_state(targets, predicts)
current_res = metric.result()
print("res: ", current_res.numpy())


metric.reset_state()
values = [0, 1, 2, 3, 4]
mean_tracker = keras.metrics.Mean()
for value in values:
    mean_tracker.update_state(value)
print(f"Mean of values: {mean_tracker.result():.2f}")




def get_mnist_model():
    inputs = keras.Input(shape=(28 * 28,))
    features = layers.Dense(512, activation="relu")(inputs)
    features = layers.Dropout(0.5)(features)
    outputs = layers.Dense(10, activation="softmax")(features)
    model = keras.Model(inputs, outputs)
    return model

(images, labels), (test_images, test_labels) = mnist.load_data()
images = images.reshape((60000, 28 * 28)).astype("float32") / 255
test_images = test_images.reshape((10000, 28 * 28)).astype("float32") / 255
train_images, val_images = images[10000:], images[:10000]
train_labels, val_labels = labels[10000:], labels[:10000]

model = get_mnist_model()

loss_fn = keras.losses.SparseCategoricalCrossentropy()
optimizer = keras.optimizers.RMSprop()
metrics = [keras.metrics.SparseCategoricalAccuracy()]
loss_tracking_metric = keras.metrics.Mean()

@tf.function
def training_step(inputs, labels):
    with tf.GradientTape() as tape:
        pred = model(inputs, training=True)
        loss = loss_fn(labels, pred)

    grad = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grad, model.trainable_variables))

    logs = {}
    for metric in metrics:
        metric.update_state(labels, pred)
        logs[metric.name] = metric.result()

    loss_tracking_metric.update_state(loss)
    logs["loss"] = loss_tracking_metric.result()
    return logs

def reset_metric():
    for metric in metrics:
        metric.reset_state()
    loss_tracking_metric.reset_state()


training_data = tf.data.Dataset.from_tensor_slices(
    (train_images, train_labels)).batch(32)
epochs = 2
for epoch in range(epochs):
    reset_metric()
    start = time.time()
    for images, labels in training_data:
        logs = training_step(images, labels)
    for key, value in logs.items():
        print(f"Epoch {epoch + 1}/{epochs}  %.2fsec:::" % (time.time() - start),
              f"{key}: {value:.4f}")

print("\n\n\n")

def test_step(inputs, labels):
    pred = model(inputs, training=False)
    loss = loss_fn(labels, pred)

    for metric in metrics:
        metric.update_state(labels, pred)
        logs["val_" + metric.name] = metric.result()

    loss_tracking_metric.update_state(loss)
    logs["val_loss"] = loss_tracking_metric.result()
    return logs

test_data = tf.data.Dataset.from_tensor_slices(
    (test_images, test_labels)).batch(32)

reset_metric()
for img, label in test_data:
    logs = test_step(img, label)
for key, value in logs.items():
    print(f"Test {key}: {value:.4f}")


