import numpy as np
import tensorflow as tf
import keras

(train_images, train_labels), (test_images, test_labels) = keras.datasets.mnist.load_data()

model = keras.Sequential([
    keras.layers.Dense(512, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer="SGD",    #rmsprop
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

train_images = train_images.reshape((60000, 28 * 28))
train_images = train_images.astype("float32") / 255
test_images = test_images.reshape((10000, 28 * 28))
test_images = test_images.astype("float32") / 255

model.fit(train_images, train_labels, epochs=3, batch_size=128)

test_loss, test_acc = model.evaluate(test_images, test_labels)
print("test acc:", test_acc)


import matplotlib.pyplot as plt
plt.imshow(tf.reshape(test_images[4], (28, 28)),  cmap="Greys_r")
plt.suptitle("predict label: " +
             str(np.argmax(model.predict(test_images[4].reshape(1, 784)))),
             size=20)
plt.tight_layout()
plt.show()