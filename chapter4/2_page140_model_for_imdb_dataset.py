from tensorflow.keras.datasets import imdb

num_words = 10000
(train_data, train_labels), (test_data, test_labels) = (
    imdb.load_data(num_words=num_words))

word_index = imdb.get_word_index()
reverse_word_index = dict(
    [(value, key) for (key, value) in word_index.items()]
)



import numpy as np
def vectorize_sequence(sequences, dimension=num_words):
    result = np.zeros((len(sequences), dimension))
    for i, sequence in enumerate(sequences):
        for j in sequence:
            result[i, j] = 1
    return result

x_train = vectorize_sequence(train_data)
x_test = vectorize_sequence(test_data)


y_train = np.asarray(train_labels).astype("float32")
t_test = np.asarray(test_labels).astype("float32")


import keras
from keras import layers

units = 16
model = keras.Sequential([
    layers.Dense(units, activation="relu"),
    layers.Dense(units, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

loss = "binary_crossentropy" # "binary_crossentropy", "mse"
model.compile(optimizer=keras.optimizers.RMSprop(learning_rate=1e-3),
              loss=loss,
              metrics=["accuracy"])


x_val = x_train[:10000]
partial_x_train = x_train[10000:]
y_val = y_train[:10000]
partial_y_train = y_train[10000:]




history = model.fit(partial_x_train, partial_y_train,
                    epochs=10, batch_size=512,
                    validation_data=(x_val, y_val))



history_dict = history.history
print(history_dict.keys())


import matplotlib.pyplot as plt
num_dense = 2
num = 1

# loss_values = history_dict["loss"]
# val_loss_values = history_dict["val_loss"]
# epochs = range(1, len(loss_values) + 1)
# plt.plot(epochs, loss_values, 'bo', label='Training loss')
# plt.plot(epochs, val_loss_values, 'b', label='Validation loss')
# plt.title(f"val/image500 loss, Dense: {num_dense}, #{num}")
# plt.xlabel("Epochs")
# plt.ylabel("Loss")
# plt.legend()
# plt.tight_layout()
# plt.show()



acc_values = history_dict['accuracy']
val_acc_values = history_dict['val_accuracy']
a = max(val_acc_values)
b = max(acc_values)
epoch = [i for i in range(1, len(acc_values) + 1)]
lin = np.linspace(1, len(acc_values), len(acc_values))

plt.plot(epoch, acc_values, "bo", label="training acc")
plt.plot(epoch, val_acc_values, "b", label="val acc")
plt.plot(lin, [a] * len(lin), "g--", label="max val acc, y = %.3f" % a)
plt.plot(lin, [b] * len(lin), "y--", label="max image500 acc, y = %.3f" % b)

plt.title(f"image500/val acc, Dense: {num_dense}, loss: {loss}, units: {units}, #{num}")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.show()







# print(model.predict(x_test))





