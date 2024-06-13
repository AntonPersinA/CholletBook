from tensorflow.keras.datasets import reuters

num_words = 10000
(train_data, train_labels), (test_data, test_labels) =\
    reuters.load_data(num_words=num_words)

word_index = reuters.get_word_index()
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


def to_one_hot(labels, dimension=46):
    results = np.zeros((len(labels), dimension))
    for i in range(len(labels)):
        for j in range(dimension):
            results[i, j] = labels[i]
    return results

y_train = to_one_hot(train_labels)
y_test = to_one_hot(test_labels)

from tensorflow.keras.utils import to_categorical

y_train = to_categorical(train_labels)
y_test = to_categorical(test_labels)



import keras

units = 128
model = keras.Sequential([
    keras.layers.Dense(units, activation='relu'),
    keras.layers.Dense(units, activation='relu'),
    keras.layers.Dense(46, activation='softmax'),
])

optimizer = 'rmsprop'
loss = 'categorical_crossentropy'
model.compile(
    optimizer=optimizer,
    loss=loss,
    metrics=['accuracy']
)

x_val = x_train[:1000]
y_val = y_train[:1000]
partial_x_train = x_train[1000:]
partial_y_train = y_train[1000:]

history = model.fit(partial_x_train,
                    partial_y_train,
                    epochs=9,
                    batch_size=512,
                    validation_data=(x_val, y_val))

history_dict = history.history



import matplotlib.pyplot as plt

num_dense = 2
num = 1



loss_values = history_dict['loss']
loss_acc_values = history_dict['val_loss']
a = min(loss_acc_values)
b = min(loss_values)
epoch = [i for i in range(1, len(loss_values) + 1)]
lin = np.linspace(1, len(loss_values), len(loss_values))

plt.plot(epoch, loss_values, "bo", label="training loss")
plt.plot(epoch, loss_acc_values, "b", label="val loss")
plt.plot(lin, [a] * len(lin), "g--", label="min val loss, y = %.3f" % a)
plt.plot(lin, [b] * len(lin), "y--", label="min image500 loss, y = %.3f" % b)

plt.title(f"image500/val loss, Dense: {num_dense}, loss: {loss}, units: {units}, #{num}")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.show()



acc_values = history_dict['accuracy']
val_acc_values = history_dict['val_accuracy']
a = max(val_acc_values)
b = max(acc_values)
epoch = [i for i in range(1, len(acc_values) + 1)]
lin = np.linspace(1, len(acc_values), len(acc_values))

plt.clf() #clear plt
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


model.evaluate(x_test, y_test)
