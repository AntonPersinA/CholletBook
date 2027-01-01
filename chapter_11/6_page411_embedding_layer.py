import keras


batch_size = 32
train_ds = keras.utils.text_dataset_from_directory(
    "dataset/aclImdb_v1/aclImdb/train", batch_size=batch_size
)
val_ds = keras.utils.text_dataset_from_directory(
    "dataset/aclImdb_v1/aclImdb/val", batch_size=batch_size
)
test_ds = keras.utils.text_dataset_from_directory(
    "dataset/aclImdb_v1/aclImdb/test", batch_size=batch_size
)

text_only_train_ds = train_ds.map(lambda x, y: x)


max_length = 600
max_tokens = 20000 #это количество слов в словаре
text_vectorization = keras.layers.TextVectorization(
    max_tokens=max_tokens,
    output_mode="int"
    # ,output_sequence_length=max_length
)
text_vectorization.adapt(text_only_train_ds)

int_train_ds = train_ds.map(
    lambda x, y: (text_vectorization(x), y),
    num_parallel_calls=4
)
int_test_ds = test_ds.map(
    lambda x, y: (text_vectorization(x), y),
    num_parallel_calls=4
)
int_val_ds = val_ds.map(
    lambda x, y: (text_vectorization(x), y),
    num_parallel_calls=4
)


inputs = keras.Input(shape=(None, ), dtype="int64")

x = keras.layers.Embedding(input_dim=max_tokens, output_dim=128)(inputs)

x = keras.layers.Bidirectional(keras.layers.LSTM(32))(x)

x = keras.layers.Dropout(0.5)(x)

outputs = keras.layers.Dense(1, activation="sigmoid")(x)


model = keras.Model(inputs=inputs, outputs=outputs)

model.compile(optimizer="adam",
              loss="binary_crossentropy",
              metrics=["accuracy"])


callbacks_list = [
    keras.callbacks.ModelCheckpoint("model/6_embedding_layer.keras",
                                    save_best_only=True),
]

model.fit(int_train_ds, validation_data=int_val_ds,
          epochs=10, callbacks=callbacks_list)

model = keras.models.load_model("model/6_embedding_layer.keras")
print(f"Test acc: {model.evaluate(int_test_ds)[1]:.3f}")
