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

model = keras.Sequential([
    layers.Dense(16, activation="relu"),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])


model.compile(optimizer=keras.optimizers.RMSprop(),
              loss=keras.losses.BinaryCrossentropy(),
              metrics=["accuracy"])


x_val = x_train[10000:]
partial_x_train = x_train[10000:]
y_val = y_train[10000:]
partial_y_train = y_train[10000:]




history = model.fit(partial_x_train, partial_y_train,
                    epochs=20, batch_size=512,
                    validation_data=(x_val, y_val))



history_dict = history.history
print(history_dict.keys())


import matplotlib.pyplot as plt















