import os, shutil, pathlib
import keras
import matplotlib.pyplot as plt
from keras import layers
from keras.utils import image_dataset_from_directory


original_dir = pathlib.Path("dogs-vs-cats/train")
new_base_dir = pathlib.Path("dogs_vs_cats_small")
batch_size = 8

train_dataset = image_dataset_from_directory(
    new_base_dir / "train",
    image_size=(180, 180),
    batch_size=batch_size
)
val_dataset = image_dataset_from_directory(
    new_base_dir / "validation",
    image_size=(180, 180),
    batch_size=batch_size
)
test_dataset = image_dataset_from_directory(
    new_base_dir / "test",
    image_size=(180, 180),
    batch_size=batch_size
)


data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(factor=0.1), #360*0.1 degree
    layers.RandomZoom(height_factor=0.2,
                      width_factor=0.2)
])

plt.figure(figsize=(10, 10))
for idx, (img, _) in enumerate(train_dataset.take(1)):
    for i in range(9):
        aug_img = data_augmentation(img)
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(aug_img[0].numpy().astype("uint8"))
        plt.axis('off')

plt.show()

filters = 8


inputs = keras.Input(shape=(180, 180, 3))

x = data_augmentation(inputs)

x = layers.Rescaling(1./255)(x)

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
    keras.callbacks.ModelCheckpoint(filepath="models/3_model.keras",
                                    save_best_only=True,
                                    monitor="val_accuracy"),
    keras.callbacks.TensorBoard(log_dir="logs")
]




hist = model.fit(x=train_dataset,
                 epochs=50,
                 validation_data=val_dataset,
                 callbacks=callbacks_list)


plt.clf()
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














