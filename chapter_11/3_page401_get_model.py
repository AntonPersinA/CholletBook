import os, pathlib, shutil, random
import numpy as np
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


for ngram in range(1, 5):
    text_vectorization = keras.layers.TextVectorization(
        max_tokens=20000,
        output_mode="tf_idf",
        ngrams=ngram
    )

    text_only_train_ds = train_ds.map(lambda x, y: x)

    text_vectorization.adapt(text_only_train_ds)


    binary_1gram_train_ds = train_ds.map(
        lambda x, y: (text_vectorization(x), y),
        num_parallel_calls=4
    )

    binary_1gram_val_ds = val_ds.map(
        lambda x, y: (text_vectorization(x), y),
        num_parallel_calls=4
    )

    binary_1gram_test_ds = test_ds.map(
        lambda x, y: (text_vectorization(x), y),
        num_parallel_calls=4
    )




    def get_model(max_tokens=20000, hidden_dim=16):
        inputs = keras.Input(shape=(max_tokens, ))
        x = keras.layers.Dense(hidden_dim, activation="relu")(inputs)
        x = keras.layers.Dropout(0.5)(x)
        outputs = keras.layers.Dense(1, activation="sigmoid")(x)

        model = keras.Model(inputs, outputs)
        model.compile(optimizer="rmsprop",
                      loss="binary_crossentropy",
                      metrics=["accuracy"])
        return model


    model = get_model()
    # model.summary()
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath="model/3_binary_1gram.keras",
            save_best_only=True)
    ]

    model.fit(binary_1gram_train_ds.cache(),
              validation_data=binary_1gram_val_ds.cache(),
              epochs=20,
              callbacks=callbacks,
              verbose=0)

    model = keras.models.load_model("model/3_binary_1gram.keras")
    print(f"Test acc({ngram} ngrams): {model.evaluate(binary_1gram_test_ds)[1]:.3f}")







