import tensorflow as tf

class NaiveDense:
    def __init__(self, input_size, output_size, activation):
        self.activation = activation

        w_shape = (input_size, output_size)
        w_initial_weight = tf.random.uniform(
            w_shape, minval=-1.0, maxval=1.0, dtype=tf.float32
        )
        self.W = tf.Variable(w_initial_weight)

        b_shape = (output_size,)
        w_initial_bias = tf.random.uniform(
            b_shape, minval=-1.0, maxval=1.0, dtype=tf.float32
        )
        self.b = tf.Variable(w_initial_bias)

    def __call__(self, input):
        return self.activation(
            tf.multiply(input, self.W) + self.b
        )

    @property
    def weights(self):
        return [self.W, self.b]



class NaiveSequential:
    def __init__(self, layers):
        self.layers = layers

    def __call__(self, inputs):
        x = inputs
        for layer in self.layers:
            x = layer(x)
        return x

    @property
    def weights(self):
        weights = []
        for layer in self.layers:
            weights += layer.weights
        return weights



model = NaiveSequential([
    NaiveDense(28*28, 512, tf.nn.relu),
    NaiveDense(512, 10, tf.nn.softmax)
])
assert len(model.weights) == 4

import math
class BatchGenerator:
    def __init__(self, images, labels, batch_size=128):
        assert len(images) == len(labels)
        self.index = 0
        self.images = images
        self.labels = labels
        self.batch_size = batch_size

        self.num_batches = math.ceil(len(images) / self.batch_size)

    def next(self):
        images = self.images[self.index : self.index + self.batch_size]
        labels = self.labels[self.index : self.index + self.batch_size]
        self.index += self.batch_size
        return images, labels


def one_training_step(model, images_batch, labels_batch):
    with tf.GradientTape() as tape:
        predictions = model(images_batch)
        per_sample_losses = tf.keras.losses.SparseCategoricalCrossentropy(labels_batch, predictions)
        average_loss = tf.reduce_mean(per_sample_losses)

    gradients = tape.gradient(average_loss, model.weights)
    update_weights(gradients, model.weights)
    return average_loss

