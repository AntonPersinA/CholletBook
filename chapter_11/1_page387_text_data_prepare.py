import re
import string
import tensorflow as tf
import keras

def custom_standardization_fn(string_tensor):
    print(string_tensor)
    lowercase_string = tf.strings.lower(string_tensor)
    return tf.strings.regex_replace(
        lowercase_string, f"[{re.escape(string.punctuation)}]", "")


def custom_split_fn(string_tensor):
    return tf.strings.split(string_tensor)

text_vectorization = keras.layers.TextVectorization(
    output_mode="int",
    standardize=custom_standardization_fn,
    split=custom_split_fn,
)

dataset = [
    "I write, erase, rewrite",
    "Erase again, and then",
    "A poppy blooms.",
]
text_vectorization.adapt(dataset)

# print(text_vectorization.get_vocabulary())


vocabulary = text_vectorization.get_vocabulary()
test_sentence = "I write, rewrite, and still rewrite again"
encoded_sentence = text_vectorization(test_sentence)
# print(encoded_sentence)

inverse_vocab = dict(enumerate(vocabulary))
decoded_sentence = "".join(inverse_vocab[int(i)] + " " for i in encoded_sentence)
# print(decoded_sentence)








