import keras

(train_images, train_labels), (test_images, test_labels) = keras.datasets.mnist.load_data()

train_images = train_images.reshape((60000, 28 * 28))
train_images = train_images.astype("float32") / 255
test_images = test_images.reshape((10000, 28 * 28))
test_images = test_images.astype("float32") / 255


model = keras.Sequential([
    keras.layers.Dense(512, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer="SGD",    #rmsprop
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


callbacks_list = [
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=2
    ),
    keras.callbacks.ModelCheckpoint(
        filepath="saves/6_checkpoint_path.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

model.fit(train_images, train_labels,
          epochs=10, batch_size=128,
          callbacks=callbacks_list,
          validation_data=(test_images, test_labels))















