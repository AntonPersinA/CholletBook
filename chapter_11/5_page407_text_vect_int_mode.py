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
    output_mode="int",
    output_sequence_length=max_length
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

import tensorflow as tf

class OneHotLayer(keras.layers.Layer):
    def __init__(self, depth, **kwargs):
        super(OneHotLayer, self).__init__(**kwargs)
        self.depth = depth

    def call(self, inputs):
        return tf.one_hot(inputs, depth=self.depth)


inputs = keras.Input(shape=(None, ), dtype="int64")

x = OneHotLayer(depth=max_tokens)(inputs)

x = keras.layers.Bidirectional(keras.layers.LSTM(1))(x)

x = keras.layers.Dropout(0.5)(x)

outputs = keras.layers.Dense(1, activation="sigmoid")(x)


model = keras.Model(inputs=inputs,
                    outputs=outputs)

model.compile(optimizer="rmsprop",
              loss="binary_crossentropy",
              metrics=["accuracy"])
model.summary()

callbacks = [
    keras.callbacks.ModelCheckpoint("model/5_one_hot_bidir_lstm.keras",
                                    save_best_only=True)
]
model.fit(int_train_ds.cache(), validation_data=int_val_ds.cache(), epochs=10,
          callbacks=callbacks)
model = keras.models.load_model("model/5_one_hot_bidir_lstm.keras")
print(f"Test acc: {model.evaluate(int_test_ds)[1]:.3f}")
