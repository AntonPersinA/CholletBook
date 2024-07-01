text_file = "dataset/spa-eng/spa.txt"

with open(text_file) as f:
    lines = f.read().split("\n")[:-1]
text_pairs = []


for line in lines:
    eng, spanish = line.split("\t")
    spanish = "[start] " + spanish + " [end]"
    text_pairs.append((eng, spanish))

import random

# print(random.choice(text_pairs))

val_rate = 0.15
test_rate = 0.15

random.shuffle(text_pairs)
num_val_samples = int(val_rate * len(text_pairs))
num_test_samples = int(test_rate * len(text_pairs))
num_train_samples = len(text_pairs) - num_val_samples - num_test_samples

train_pairs = text_pairs[:num_train_samples]
val_pairs = text_pairs[num_train_samples:num_train_samples + num_val_samples]
test_pairs = text_pairs[num_train_samples + num_val_samples:]


import tensorflow as tf
import string
import re


strip_chars = string.punctuation + "¿"
strip_chars = strip_chars.replace("[", "")
strip_chars = strip_chars.replace("]", "")

def custom_standardization(input_string):
    lowercase = tf.strings.lower(input_string)
    return tf.strings.regex_replace(
        input_string, f"[{re.escape(strip_chars)}]", ""
    )


import keras

vocab_size = 15000
sequence_length = 20 #None if leave the same size

source_vectorization = keras.layers.TextVectorization(
    max_tokens=vocab_size,
    output_mode="int",
    output_sequence_length=sequence_length,
    # standardize=custom_standardization
)
if sequence_length is not None:
    sequence_length += 1
target_vectorization = keras.layers.TextVectorization(
    max_tokens=vocab_size,
    output_mode="int",
    output_sequence_length=sequence_length,
    standardize=custom_standardization
)
if sequence_length is not None:
    sequence_length -= 1

train_english_texts = [pair[0] for pair in train_pairs]
train_spanish_texts = [pair[1] for pair in train_pairs]
# print(train_spanish_texts[0])
source_vectorization.adapt(train_english_texts)
target_vectorization.adapt(train_spanish_texts)



batch_size = 64
def format_dataset(eng, spa):
    eng = source_vectorization(eng)
    spa = target_vectorization(spa)
    return ({"english": eng,
             "spanish": spa[:, :-1]},
            spa[:, 1:])

def make_dataset(pairs):
    eng_texts, spa_texts = zip(*pairs)
    eng_texts = list(eng_texts)
    spa_texts = list(spa_texts)
    dataset = tf.data.Dataset.from_tensor_slices((eng_texts, spa_texts))
    dataset = dataset.batch(batch_size)
    dataset = dataset.map(format_dataset, num_parallel_calls=4)
    return dataset.shuffle(2048).prefetch(16).cache()

train_ds = make_dataset(train_pairs)
val_ds = make_dataset(val_pairs)
test_ds = make_dataset(test_pairs)


for inputs, targets in train_ds.take(1):
    print(f"inputs['english'].shape: {inputs['english'].shape}")
    print(f"inputs['spanish'].shape: {inputs['spanish'].shape}")
    print(f"targets.shape: {targets.shape}")
    print("\n")

    inverse_vocab = dict(enumerate(source_vectorization.get_vocabulary()))
    decoded_sentence = "".join(inverse_vocab[int(i)] + " " for i in inputs["english"][0])
    print(decoded_sentence)




























