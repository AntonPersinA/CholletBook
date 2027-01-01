import numpy as np
import tensorflow as tf

num_samples_per_class = 1000
negative_samples = np.random.multivariate_normal(
    mean=[0, 3],
    cov=[[1, 0.5],[0.5, 1]],
    size=num_samples_per_class)
positive_samples = np.random.multivariate_normal(
    mean=[3, 0],
    cov=[[1, 0.5],[0.5, 1]],
    size=num_samples_per_class)

inputs = np.vstack((negative_samples, positive_samples)).astype(np.float32)
targets = np.vstack((np.zeros((num_samples_per_class, 1), dtype="float32"),
                   np.ones((num_samples_per_class, 1), dtype="float32")))


import matplotlib.pyplot as plt
# plt.scatter(negative_samples[:, 0], negative_samples[:, 1], c="blue")
# plt.scatter(positive_samples[:, 0], positive_samples[:, 1], c="yellow")
plt.scatter(inputs[:, 0], inputs[:, 1], c=targets[:, 0], s=15)
# plt.show()



input_dim = 2
output_dim = 1
W = tf.Variable(initial_value=tf.random.uniform(shape=(input_dim, output_dim)))
b = tf.Variable(initial_value=tf.zeros(shape=(output_dim, 1)))


def model(inputs):
    return tf.matmul(inputs, W) + b

def square_loss(targets, prediction):
    return tf.reduce_mean(tf.square(targets - prediction))

l_r = 1e-1

def training_step(inputs, targets):
    with tf.GradientTape() as tape:
        predictions = model(inputs)
        loss = square_loss(targets, predictions)
    gradient_W, gradient_b = tape.gradient(loss, [W, b])
    W.assign_sub(gradient_W * l_r)
    b.assign_sub(gradient_b * l_r)
    return loss


for step in range(40):
    print(f"epoch {step}, loss: %.4f" % training_step(inputs, targets))


x = np.linspace(-1, 4, 100)
y = -W[0] / W[1] * x + (0.5 - b) / W[1]
plt.plot(x, y[0], "-r")
plt.scatter(inputs[:, 0], inputs[:, 1], c=(model(inputs)[:, 0] > 0.5))
plt.show()




