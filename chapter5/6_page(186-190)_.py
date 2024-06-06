from tensorflow.keras.datasets import mnist
import keras
import numpy as np

(train_images, train_labels), _ = mnist.load_data()
train_images = train_images.reshape((60000, 28 * 28))
train_images = train_images.astype("float32") / 255

model = keras.Sequential([
    keras.layers.Dense(512, activation="relu"),
    keras.layers.Dense(10, activation="softmax")
])

model.compile(optimizer=keras.optimizers.RMSprop(1.),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# model.fit(train_images, train_labels,
#           epochs=3,
#           batch_size=128,
#           validation_split=0.2)



print("\n|||||||||||||||||\n")

model = keras.Sequential([
    keras.layers.Dense(512, activation="relu"),
    keras.layers.Dense(10, activation="softmax")
])

model.compile(optimizer=keras.optimizers.RMSprop(0.01),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# model.fit(train_images, train_labels,
#           epochs=3,
#           batch_size=128,
#           validation_split=0.2)




print("\n|||||||||||||||||\n")

model = keras.Sequential([
    keras.layers.Dense(10, activation="softmax")
])

model.compile(optimizer=keras.optimizers.RMSprop(0.001),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

history_small_model = model.fit(train_images, train_labels,
          epochs=20,
          batch_size=128,
          validation_split=0.2)

import matplotlib.pyplot as plt

val_loss = history_small_model.history["val_loss"]
epochs = range(1, len(val_loss) + 1)
plt.plot(epochs, val_loss, "b--",
         label="val_loss_small_model")
plt.title("overfitting/underfitting")
plt.xlabel("Epoch")
plt.ylabel("Loss")
# plt.show()




print("\n|||||||||||||||||\n")

model = keras.Sequential([
    keras.layers.Dense(96, activation="relu"),
    keras.layers.Dense(96, activation="relu"),
    keras.layers.Dense(10, activation="softmax")
])

model.compile(optimizer=keras.optimizers.RMSprop(0.001),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

history_small_model = model.fit(train_images, train_labels,
          epochs=20,
          batch_size=128,
          validation_split=0.2)

val_loss = history_small_model.history["val_loss"]
epochs = range(1, len(val_loss) + 1)
plt.plot(epochs, val_loss, "g--",
         label="val_loss_big_model")
plt.legend()
plt.show()


