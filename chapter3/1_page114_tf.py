import tensorflow as tf

a = tf.convert_to_tensor([0, 1])
print("a:", a)
# a[0] = 1  #выдает ошибку, так и надо
# print(a)
b = tf.Variable([0, 1])
# b[0] = 1   #выдает ошибку, так и надо
# print(b)

# a.assign([123, 222])   #выдает ошибку, так и надо
b.assign([123, 222])
print("b: ", b)

c = tf.Variable([[0],
                 [1]])
c[0, 0].assign(123)
print("c: ", c)






input_const = tf.constant(3.)
with tf.GradientTape() as tape:
    tape.watch(input_const)
    result = tf.square(input_const)

gradient = tape.gradient(result, input_const)
print("grad r/di: ", gradient)



time = tf.Variable(0.)
with tf.GradientTape() as first_derivative:
    with tf.GradientTape() as second_derivative:
        position = 4.9 * (time ** 2)
    speed = second_derivative.gradient(position, time)
acceleration = first_derivative.gradient(speed, time)
print("acceleration: ", acceleration)












