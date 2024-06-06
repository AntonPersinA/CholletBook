import keras
import numpy as np

train_data = np.random.uniform(size=(1000, 10), low=-1., high=1.)
train_label = np.concatenate(
    (np.zeros(train_data.shape[0]//2), np.ones(train_data.shape[0]//2))
)

print(train_label.shape)
print(train_label.shape)

perm = np.random.permutation(train_label.shape[0])
train_label = train_label[perm]


def build_model():
    model = keras.Sequential([
            keras.layers.Dense(256, activation='relu'),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(1, activation=None)
    ])
    model.compile(optimizer='rmsprop', loss='binary_crossentropy', metrics=['accuracy'])
    return model

model = build_model()
model.fit(train_data, train_label,
          epochs=100, batch_size=128,
          validation_split=0.2)


