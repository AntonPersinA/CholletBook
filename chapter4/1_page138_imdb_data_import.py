from tensorflow.keras.datasets import imdb
num_words = 10000
(train_data, train_labels), (test_data, test_labels) = (
    imdb.load_data(num_words=num_words))


word_index = imdb.get_word_index()
reverse_word_index = dict(
    [(value, key) for (key, value) in word_index.items()]
)
decoded_review =\
    " ".join([reverse_word_index.get(i-3, "?") for i in train_data[0]])
        # индексы смещены на 3, т к 0,1,2 зарезервированы, смотри стр138
        # ? если слова в словаре нет

print(decoded_review)

import numpy as np
def vectorize_sequence(sequences, dimension=num_words):
    result = np.zeros((len(sequences), dimension))
    for i, sequence in enumerate(sequences):
        for j in sequence:
            result[i, j] = 1
    return result

x_train = vectorize_sequence(train_data)
x_test = vectorize_sequence(test_data)


print(len(train_labels))
y_train = np.asarray(train_labels).astype("float32")
t_test = np.asarray(test_labels).astype("float32")
print(y_train.shape)





