import keras

inputs = keras.Input(shape=(3, ), name='HAHAHAHA')
x = keras.layers.Dense(units=5, activation="relu")(inputs)
outputs = keras.layers.Dense(units=10, activation="sigmoid")(x)

model = keras.Model(inputs=inputs, outputs=outputs)

print(model.layers)

print(inputs.shape)
print(x.shape)
print(outputs.shape)






