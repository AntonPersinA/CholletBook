import tensorflow as tf
import keras
from keras.layers import Conv2D, MaxPooling2D, Dense, Flatten
from keras.src.datasets import mnist

(train_images, train_labels), (test_images, test_labels) = mnist.load_data()
train_images = train_images.reshape((60000, 28, 28, 1))
train_images = train_images.astype("float32") / 255
test_images = test_images.reshape((10000, 28, 28, 1))
test_images = test_images.astype("float32") / 255



inputs = keras.Input(shape=(28, 28, 1))
x = Conv2D(filters=32, kernel_size=3, activation='relu')(inputs)

x = MaxPooling2D(pool_size=2)(x)

x = Conv2D(filters=64, kernel_size=3, activation='relu')(x)

x = MaxPooling2D(pool_size=2)(x)

x = Conv2D(filters=128, kernel_size=3, activation='relu')(x)

x = Flatten()(x)

outputs = Dense(units=10, activation='softmax')(x)


model = keras.Model(inputs=inputs, outputs=outputs)

model.compile(optimizer=keras.optimizers.RMSprop(),
              loss=keras.losses.SparseCategoricalCrossentropy(),
              metrics=["accuracy"])

model.fit(train_images, train_labels,
          epochs=1, batch_size=128)


model.evaluate(test_images, test_labels)

















