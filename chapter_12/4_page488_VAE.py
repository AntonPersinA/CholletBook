import tensorflow as tf
import keras
from keras import layers
import numpy as np
import matplotlib.pyplot as plt


latent_dim = 2

img_height = 28
img_width = 28
img_chanel = 1

(x_train, _), (x_test, _) = keras.datasets.mnist.load_data()
mnist_digits = np.concatenate([x_train, x_test], axis=0)

mnist_digits = np.expand_dims(mnist_digits, -1).astype("float32") / 255
mnist_digits = np.array([tf.image.resize(image, (img_height, img_width)) for image in mnist_digits])

print(mnist_digits.shape)
plt.imshow(mnist_digits[0], cmap="Greys_r")
plt.show()




encoder_inputs = keras.Input(shape=(img_height, img_width, img_chanel))

x = layers.Conv2D(filters=32, kernel_size=3, activation="relu",
                  strides=2, padding="same")(encoder_inputs)

x = layers.Conv2D(filters=64, kernel_size=3, activation="relu",
                  strides=2, padding="same")(x)

x = layers.Flatten()(x)

x = layers.Dense(units=16, activation="relu")(x)

z_mean = layers.Dense(units=latent_dim, name="z_mean")(x)
z_log_var = layers.Dense(units=latent_dim, name="z_log_var")(x)

encoder = keras.Model(inputs=encoder_inputs,
                      outputs=[z_mean, z_log_var],
                      name="encoder")

# encoder.summary()



class Sampler(layers.Layer):
    def call(self, z_mean, z_log_var):
        batch_size = tf.shape(z_mean)[0]
        z_size = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch_size, z_size))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


latent_inputs = keras.Input(shape=(latent_dim,))

x = layers.Dense(7 * 7 * 64, activation="relu")(latent_inputs)

x = layers.Reshape((7, 7, 64))(x)

x = layers.Conv2DTranspose(filters=64, kernel_size=3, activation="relu",
                           strides=2, padding="same")(x)

x = layers.Conv2DTranspose(filters=32, kernel_size=3, activation="relu",
                           strides=2, padding="same")(x)

decoder_outputs = layers.Conv2D(filters=img_chanel, kernel_size=3, activation="sigmoid",
                                strides=1, padding="same")(x)

decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")


class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.sampler = Sampler()
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = keras.metrics.Mean(
            name="reconstruction_loss"
        )
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker,
                self.reconstruction_loss_tracker,
                self.kl_loss_tracker]

    @tf.function
    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var = self.encoder(data)
            z = self.sampler(z_mean, z_log_var)
            reconstruction = decoder(z)
            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(
                    keras.losses.binary_crossentropy(data, reconstruction),
                    axis=(1, 2)
                )
            )
            kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) -
                              tf.exp(z_log_var))
            total_loss = reconstruction_loss + tf.reduce_mean(kl_loss)

        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }


vae = VAE(encoder, decoder)
vae.compile(optimizer=keras.optimizers.Adam(), run_eagerly=True)
vae.fit(mnist_digits, epochs=1000, batch_size=128)




n = 30 #30
figure = np.zeros((img_height * n, img_width * n, img_chanel))

grid_x = np.linspace(-0.6, 0.7, n)
grid_y = np.linspace(-1.6, 2.2, n)[::-1]

for i, yi in enumerate(grid_y):
    for j, xi in enumerate(grid_x):
        z_sample = np.array([[xi, yi]])
        if latent_dim > 2:
            z_sample_supplement = np.zeros(shape=(latent_dim - 2)) + xi
            z_sample_supplement = z_sample_supplement[np.newaxis]
            z_sample = np.concatenate([z_sample, z_sample_supplement],
                                      axis=1)
        x_decoded = vae.decoder.predict(z_sample, verbose=0)
        digit = x_decoded[0].reshape(img_height, img_width, img_chanel)
        figure[
            i * img_height : (i + 1) * img_height,
            j * img_width : (j + 1) * img_width,
        ] = digit



plt.figure(figsize=(15, 15))
start_x_range = img_width // 2
end_x_range = n * img_width + start_x_range
pixel_x_range = np.arange(start_x_range, end_x_range, img_width)

start_y_range = img_height // 2
end_y_range = n * img_height + start_y_range
pixel_y_range = np.arange(start_y_range, end_y_range, img_height)

sample_range_x = np.round(grid_x, 1)
sample_range_y = np.round(grid_y, 1)
plt.xticks(pixel_x_range, sample_range_x, size=(9 * 28 * 30) // (img_width*n))
plt.yticks(pixel_y_range, sample_range_y, size=(9 * 28 * 30) // (img_height*n))
plt.xlabel("z[0](xi)")
plt.ylabel("z[1](yi)")
plt.imshow(figure, cmap="Greys_r")
plt.tight_layout()
plt.show()





