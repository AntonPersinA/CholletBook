import keras
import matplotlib.pyplot as plt


class PlotLoss(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.per_batch_losses = []

    def on_batch_end(self, batch, logs=None):
        self.per_batch_losses.append(logs["loss"])

    def on_epoch_end(self, epoch, logs=None):
        plt.clf()
        plt.plot(range(len(self.per_batch_losses[1:])),
                 self.per_batch_losses[1:],
                 label="image500 batch loss")
        plt.xlabel(f"batches (epoch {epoch})")
        plt.ylabel("loss")
        plt.legend()
        plt.tight_layout()
        # plt.savefig(f"plot_at_epoch {epoch}")
        plt.show()
        self.per_batch_losses = []


import shutil
import os

def clear_directory(directory):
    shutil.rmtree(directory)
    os.makedirs(directory)

clear_directory("log")
(train_images, train_labels), (test_images, test_labels) = keras.datasets.mnist.load_data()

train_images = train_images.reshape((60000, 28 * 28))
train_images = train_images.astype("float32") / 255
test_images = test_images.reshape((10000, 28 * 28))
test_images = test_images.astype("float32") / 255


model = keras.Sequential([
    keras.layers.Dense(256, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer="SGD",    #rmsprop
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

callbacks_list = [
    keras.callbacks.TensorBoard(
        log_dir="/home/anton/PycharmProjects/pytorch_test1/SholletBook/chapter7/log"
    ),
    PlotLoss()
]

hist = model.fit(train_images, train_labels,
          epochs=5, batch_size=32,
          callbacks=callbacks_list,
          validation_data=(test_images, test_labels))



