import tensorflow as tf

x = tf.Variable(6.0)
w = tf.Variable(4.0)
q = tf.Variable(10.0)
with tf.GradientTape() as tape:
    y = x*w + 255*q

y_dx = tape.gradient(y, (x, w, q))
print(y_dx)








