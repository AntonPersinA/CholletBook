import os, shutil, pathlib

original_dir = pathlib.Path("dogs-vs-cats/train")
new_base_dir = pathlib.Path("dogs_vs_cats_small")

if not os.path.exists("dogs_vs_cats_small"):
    os.mkdir("dogs_vs_cats_small")


def make_subset(subset_name, start_index, end_index):
    for category in ("cat", "dog"):
        dir = new_base_dir / subset_name / category
        if not os.path.exists(new_base_dir / subset_name):
            os.mkdir(new_base_dir / subset_name)
        if not os.path.exists(dir):
            os.mkdir(dir)

        fnames = [f"{category}.{i}.jpg" for i in range(start_index,
                                                       end_index)]
        for fname in fnames:
            shutil.copyfile(src=original_dir / fname,
                            dst=dir / fname)


# make_subset("train", start_index=0, end_index=1000)
# make_subset("validation", start_index=1000, end_index=1500)
# make_subset("test", start_index=1500, end_index=2500)

import keras
from keras import layers
from keras.utils import image_dataset_from_directory

train_dataset = image_dataset_from_directory(
    new_base_dir / "train",
    image_size=(180, 180),
    batch_size=32
)
val_dataset = image_dataset_from_directory(
    new_base_dir / "validation",
    image_size=(180, 180),
    batch_size=32
)
test_dataset = image_dataset_from_directory(
    new_base_dir / "test",
    image_size=(180, 180),
    batch_size=32
)

filters = 32

inputs = keras.Input(shape=(180, 180, 3))

x = layers.Rescaling(1. / 255)(inputs)

x = layers.Conv2D(filters=filters, kernel_size=3, activation="relu")(x)

x = layers.MaxPooling2D(pool_size=2)(x)

x = layers.Conv2D(filters=filters*2, kernel_size=3, activation="relu")(x)

x = layers.MaxPooling2D(pool_size=2)(x)

x = layers.Conv2D(filters=filters*4, kernel_size=3, activation="relu")(x)

x = layers.MaxPooling2D(pool_size=2)(x)

x = layers.Conv2D(filters=filters*8, kernel_size=3, activation="relu")(x)

x = layers.Flatten()(x)

outputs = layers.Dense(1, activation="sigmoid")(x)

model = keras.Model(inputs=inputs, outputs=outputs)

model.compile(loss="binary_crossentropy",
              optimizer="rmsprop",
              metrics=["accuracy"])

callbacks_list = [
    keras.callbacks.ModelCheckpoint(filepath="models/2_model.keras",
                                    save_best_only=True,
                                    monitor="val_accuracy"),
    keras.callbacks.TensorBoard(log_dir="logs")
]


hist = model.fit(x=train_dataset,
                 epochs=30,
                 validation_data=val_dataset,
                 callbacks=callbacks_list)



import matplotlib.pyplot as plt
accuracy = hist.history["accuracy"]
val_acc = hist.history["val_accuracy"]
loss = hist.history["loss"]
val_loss = hist.history["val_loss"]

epochs = range(1, len(accuracy) + 1)
plt.plot(epochs, accuracy, "b-", label="Train Acc")
plt.plot(epochs, val_acc, "y-", label="Val Acc")
plt.title("Acc & Val Acc")
plt.legend()
plt.figure()
plt.tight_layout()
plt.show()
plt.clf()

plt.plot(epochs, loss, "b-", label="Train loss")
plt.plot(epochs, val_loss, "y-", label="Val loss")
plt.title("Loss & Val Loss")
plt.legend()
plt.figure()
plt.tight_layout()
plt.show()
plt.clf()


