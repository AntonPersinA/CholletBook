import keras
import numpy as np
from matplotlib import pyplot as plt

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
hist = model.fit(train_data, train_label,
          epochs=100, batch_size=128,
          validation_split=0.2)









def smooth_curve(points, factor=0.8):
    smoothed_points = []
    for point in points:
        if smoothed_points:
            previous = smoothed_points[-1]
            smoothed_points.append(
                previous * factor + point * (1 - factor)
            )
        else:
            smoothed_points.append(point)
    return smoothed_points


def PlotSmoothCurve(pred_labels, label=None, factor=0.8, plot_original=False): # на вход массив с логами от метода fit, например [hist["accuracy"]],
                                                                               # далее метку к ней для подписи ["accuracy"]
    # factor = max(factor, 0.999)
    if label is None:
        label = ["Acc"]
    color = ["b-", "r-", "y-", "b--", "r--", "y--"]
    i = 0
    for pred_item, pred_label in zip(pred_labels, label):
        smoothed_points = smooth_curve(pred_item, factor)
        plt.plot(range(1, len(smoothed_points) + 1), smoothed_points,
                color[i], label="Smoothed " + pred_label)
        i = (i + 1) % len(color)
        if i >= len(color):
            break
        if plot_original:
            plt.plot(range(1, len(pred_item) + 1), pred_item,
                     color[i], label="Original " + pred_label)
            i = (i + 1) % len(color)
        if i >= len(color):
            break

    if factor == 0.0:
        plt.title("Smoothed = Original curve")
    else:
        plt.title(f"Smoothed = {factor}")
    plt.legend()
    plt.tight_layout()
    plt.show()

acc_log = hist.history["accuracy"]
loss_log = hist.history["val_accuracy"]


PlotSmoothCurve([acc_log, loss_log],
                ["accuracy", "val_accuracy"],
                factor=0.7)