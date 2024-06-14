from tensorflow.keras.datasets import mnist
import numpy as np

(train_images, train_labels), _ = mnist.load_data()
train_images = train_images.reshape((train_images.shape[0], 28*28))
train_images = train_images / 255.0

train_images_with_noise_channels = np.concatenate(
    (train_images, np.random.uniform(size=train_images.shape, low=0.0, high=1.0)), axis=1
)
print(train_images_with_noise_channels.shape)

train_images_with_zeros_channels = np.concatenate(
    (train_images, np.zeros(train_images.shape)), axis=1
)
print(train_images_with_zeros_channels.shape)


import keras
import keras.layers

def get_model():
    model = keras.Sequential([
        keras.layers.Dense(512, activation="relu"),
        keras.layers.Dense(10, activation="softmax")
    ])
    model.compile(optimizer="rmsprop",
                  loss="sparse_categorical_crossentropy", #метки(targets, labels) категориальные(размера (train_size, 10)), поэтому categorical_crossentropy не подойдет
                  metrics=["accuracy"])                   #так как метки это числа(размеры (train_size)), то sparse_categorical_crossentropy
                                                          #стр 156
    return model


model = get_model()
history_noise = model.fit(
    train_images_with_noise_channels, train_labels,
    epochs=2, batch_size=128,
    validation_split=0.2
)

model = get_model()
history_zeros = model.fit(
    train_images_with_noise_channels, train_labels,
    epochs=2, batch_size=128,
    validation_split=0.2
)

history_noise = history_noise.history
history_zeros = history_zeros.history

noise_val_acc= history_noise["val_accuracy"]
zeros_val_acc = history_zeros["val_accuracy"]










