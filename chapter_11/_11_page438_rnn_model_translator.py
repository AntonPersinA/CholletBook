import random
import tensorflow as tf
import string
import re
import keras


text_file = "dataset/spa-eng/spa.txt"

with open(text_file) as f:
    lines = f.read().split("\n")[:-1]
text_pairs = []

for line in lines:
    eng, spanish = line.split("\t")
    spanish = "[start] " + spanish + " [end]"
    text_pairs.append((eng, spanish))


val_rate = 0.15
test_rate = 0.15

random.shuffle(text_pairs)
num_val_samples = int(val_rate * len(text_pairs))
num_test_samples = int(test_rate * len(text_pairs))
num_train_samples = len(text_pairs) - num_val_samples - num_test_samples

train_pairs = text_pairs[:num_train_samples]
val_pairs = text_pairs[num_train_samples:num_train_samples + num_val_samples]
test_pairs = text_pairs[num_train_samples + num_val_samples:]


strip_chars = string.punctuation + "¿"
strip_chars = strip_chars.replace("[", "")
strip_chars = strip_chars.replace("]", "")

def custom_standardization(input_string):
    lowercase = tf.strings.lower(input_string)
    return tf.strings.regex_replace(
        input_string, f"[{re.escape(strip_chars)}]", ""
    )


vocab_size = 15000
sequence_length = 20 #None if leave the same size

source_vectorization = keras.layers.TextVectorization(
    max_tokens=vocab_size,
    output_mode="int",
    output_sequence_length=sequence_length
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



embed_dim = 256
latent_dim = 1024

source = keras.Input(shape=(None, ), dtype="int64", name="english")

x = keras.layers.Embedding(input_dim=vocab_size,
                           output_dim=embed_dim,
                           mask_zero=True)(source)

encoded_source = keras.layers.Bidirectional(
    keras.layers.GRU(units=latent_dim), merge_mode="sum"
)(x)


past_target = keras.Input(shape=(None, ), dtype="int64", name="spanish")

x = keras.layers.Embedding(input_dim=vocab_size,
                           output_dim=embed_dim,
                           mask_zero=True)(past_target)

decoder_gru = keras.layers.GRU(latent_dim, return_sequences=True)

x = decoder_gru(x, initial_state=encoded_source)

x = keras.layers.Dropout(0.5)(x)

target_next_step = keras.layers.Dense(vocab_size, activation="softmax")(x)

seq2seq_rnn = keras.Model([source, past_target], target_next_step)

callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath="model/_11_eng_spa_1.keras",
        save_best_only=True,
        monitor="val_accuracy"
    )
]
seq2seq_rnn.compile(
    optimizer="rmsprop",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"])
seq2seq_rnn.fit(train_ds, epochs=15,
                validation_data=val_ds,
                callbacks=callbacks)



import numpy as np
spa_vocab = target_vectorization.get_vocabulary()
spa_index_lookup = dict(zip(range(len(spa_vocab)), spa_vocab))
max_decoded_sentence_length = 20

def decode_sequence(input_sentence):
    tokenized_input_sentence = source_vectorization([input_sentence])
    decoded_sentence = "[start]"
    for i in range(max_decoded_sentence_length):
        tokenized_target_sentence = target_vectorization(
            [decoded_sentence])[:, :-1]
        predictions = transformer(
            [tokenized_input_sentence, tokenized_target_sentence])
        sampled_token_index = np.argmax(predictions[0, i, :])
        sampled_token = spa_index_lookup[sampled_token_index]
        decoded_sentence += " " + sampled_token
        if sampled_token == "[end]":
            break
    return decoded_sentence

test_eng_texts = [pair[0] for pair in test_pairs]
for _ in range(20):
    input_sentence = random.choice(test_eng_texts)
    print("-")
    print(input_sentence)
    print(decode_sequence(input_sentence))







