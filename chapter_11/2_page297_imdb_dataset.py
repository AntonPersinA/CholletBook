import os, pathlib, shutil, random
import numpy as np
import keras

def MoveData():
    base_dir = pathlib.Path("dataset/aclImdb_v1/aclImdb")

    val_dir = base_dir / "val"
    train_dir = base_dir / "train"
    for category in ["neg", "pos"]:
        os.makedirs(val_dir / category, exist_ok=True)
        files = os.listdir(train_dir / category)
        random.Random(1337).shuffle(files)
        num_val_samples = int(0.2 * len(files))
        val_files = files[-num_val_samples:]
        for fname in val_files:
            shutil.move(train_dir / category / fname,
                        val_dir / category / fname)

# MoveData()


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


for input, target in train_ds:
    print("inputs.shape: ", input.shape)
    print("inputs.dtype: ", input.dtype)
    print("target.shape: ", target.shape)
    print("target.dtype: ", target.dtype)
    print("input[0]: ", input[0])
    print("target[0]: ", target[0])
    break


text_vectorization = keras.layers.TextVectorization(
    max_tokens=20000,
    output_mode="multi_hot"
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

for inputs, targets in binary_1gram_train_ds:
    print("inputs.shape:", inputs.shape)
    print("inputs.dtype:", inputs.dtype)
    print("targets.shape:", targets.shape)
    print("targets.dtype:", targets.dtype)
    print("inputs[0]:", inputs[0])
    print("targets[0]:", targets[0])
    break

























