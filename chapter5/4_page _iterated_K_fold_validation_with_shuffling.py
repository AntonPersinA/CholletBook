import numpy as np
from keras import Sequential
from keras.src.layers import Dense
from tensorflow.keras.datasets import boston_housing

(train_data, train_labels), (test_data, test_labels) =\
    boston_housing.load_data()


mean = train_data.mean(axis=0)
std = train_data.std(axis=0)
train_data = (train_data - mean) / std
test_data = (test_data - mean) / std


def build_model():
    model = Sequential([
            Dense(64, activation='relu'),
            Dense(64, activation='relu'),
            Dense(1, activation=None)
    ])
    model.compile(optimizer='rmsprop', loss='mse', metrics=['mae'])
    return model


p = 5
k = 4
num_val_samples = len(train_data) // k
num_epochs = 100
all_scored = []

def K_flod_func(train_data, train_labels):
    a = np.random.permutation(len(train_labels))
    train_data = train_data[a]
    train_labels = train_labels[a]
    for i in range(k):
        # print(f"Processing fold #{i}")
        val_data = train_data[i * num_val_samples: (i + 1) * num_val_samples]
        val_target = train_labels[i * num_val_samples: (i + 1) * num_val_samples]

        partial_train_data = np.concatenate(
            [train_data[: i * num_val_samples],
             train_data[(i + 1) * num_val_samples:]],
            axis=0
        )
        partial_train_targets = np.concatenate(
            [train_labels[: i * num_val_samples],
             train_labels[(i + 1) * num_val_samples:]],
            axis=0
        )
        model = build_model()
        model.fit(partial_train_data, partial_train_targets,
                  epochs=num_epochs, batch_size=16, verbose=0)
        val_mse_acc, val_mae_loss = model.evaluate(val_data, val_target, verbose=0)
        all_scored.append(val_mae_loss)
    return np.mean(all_scored)


all_k_fold_res = []
for p_iter in range(p):
    print(f"Processing ITER k-fold #{p_iter}")
    all_k_fold_res.append(K_flod_func(train_data, train_labels))

print(all_k_fold_res)
print("shuflled K-fold eval: ", np.mean(all_k_fold_res))













