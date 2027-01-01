from tensorflow.keras.datasets import imdb
import keras
import numpy as np

(train_data, train_labels), _ = imdb.load_data(num_words=10000)

def vectorize_sequences(sequences, dimension=10000):
    results = np.zeros((len(sequences), dimension))
    for i, sequence in enumerate(sequences):
        results[i, sequence] = 1.
    return results


train_data = vectorize_sequences(train_data)
print(train_data.shape)

#старая модель из главы 4
model = keras.Sequential([
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="rmsprop",
              loss="binary_crossentropy",
              metrics=["accuracy"])
history_original = model.fit(train_data, train_labels,
                             epochs=20, batch_size=512,
                             validation_split=0.4)



import matplotlib.pyplot as plt

val_loss = history_original.history["val_loss"]
epochs = range(1, len(val_loss) + 1)
plt.plot(epochs, val_loss, "b--",
         label="val_loss_original")
plt.title("compare different model")
plt.xlabel("Epoch")
plt.ylabel("Loss")




model = keras.Sequential([
    keras.layers.Dense(4, activation="relu"),
    keras.layers.Dense(4, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="rmsprop",
              loss="binary_crossentropy",
              metrics=["accuracy"])
history_smaller_model = model.fit(train_data, train_labels,
                             epochs=20, batch_size=512,
                             validation_split=0.4)


val_loss = history_smaller_model.history["val_loss"]
epochs = range(1, len(val_loss) + 1)
plt.plot(epochs, val_loss, "g-",
         label="val_loss_smaller")



model = keras.Sequential([
    keras.layers.Dense(512, activation="relu"),
    keras.layers.Dense(512, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="rmsprop",
              loss="binary_crossentropy",
              metrics=["accuracy"])
history_larger_model = model.fit(train_data, train_labels,
                             epochs=20, batch_size=512,
                             validation_split=0.4)

val_loss = history_larger_model.history["val_loss"]
epochs = range(1, len(val_loss) + 1)
plt.plot(epochs, val_loss, "y-",
         label="val_loss_larger")


from tensorflow.keras import regularizers

model = keras.Sequential([
    keras.layers.Dense(16, kernel_regularizer=regularizers.l2(0.002),
                 activation="relu"),
    keras.layers.Dense(16,
                 kernel_regularizer=regularizers.l2(0.002),
                 activation="relu"),
    keras.layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="rmsprop",
              loss="binary_crossentropy",
              metrics=["accuracy"])

history_l2_reg = model.fit(
    train_data, train_labels,
    epochs=20, batch_size=512, validation_split=0.4)

val_loss = history_l2_reg.history["val_loss"]
epochs = range(1, len(val_loss) + 1)
plt.plot(epochs, val_loss, "p--",
         label="val_loss_l2")

model = keras.Sequential([
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(1, activation="sigmoid")
])
model.compile(optimizer="rmsprop",
              loss="binary_crossentropy",
              metrics=["accuracy"])
history_dropout = model.fit(
    train_data, train_labels,
    epochs=20, batch_size=512, validation_split=0.4)

val_loss = history_dropout.history["val_loss"]
epochs = range(1, len(val_loss) + 1)
plt.plot(epochs, val_loss, "r--",
         label="val_loss_dropout")

plt.legend()
plt.tight_layout()
plt.show()







plt.clf()
val_acc = history_original.history["val_accuracy"]
epochs = range(1, len(val_acc) + 1)
plt.plot(epochs, val_acc, "b--",
         label="val_acc_original")
plt.title("compare different model")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")


val_acc = history_smaller_model.history["val_accuracy"]
epochs = range(1, len(val_acc) + 1)
plt.plot(epochs, val_acc, "g-",
         label="val_acc_smaller")


val_acc = history_larger_model.history["val_accuracy"]
epochs = range(1, len(val_acc) + 1)
plt.plot(epochs, val_acc, "y-",
         label="val_acc_larger")

val_acc = history_l2_reg.history["val_accuracy"]
epochs = range(1, len(val_acc) + 1)
plt.plot(epochs, val_acc, "p--",
         label="val_acc_l2")

val_acc = history_dropout.history["val_accuracy"]
epochs = range(1, len(val_acc) + 1)
plt.plot(epochs, val_acc, "r-",
         label="val_acc_dropout")

plt.legend()
plt.tight_layout()
plt.show()

