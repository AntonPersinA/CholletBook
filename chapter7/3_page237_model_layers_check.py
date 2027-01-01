import keras

vocab_size = 10000
num_tags = 100
num_departments = 4

title = keras.Input(shape=(vocab_size, ), name='title')
text_body = keras.Input(shape=(vocab_size, ), name='text_body')
tags = keras.Input(shape=(num_tags,), name='tags')

x = keras.layers.Concatenate()([title, text_body, tags])
x = keras.layers.Dense(units=64, activation='relu')(x)

priority = keras.layers.Dense(units=64, activation='sigmoid', name='priority')(x)
department = keras.layers.Dense(units=num_departments,
                                activation='softmax', name='department')(x)

model = keras.Model(inputs=[title, text_body, tags],
                    outputs=[priority, department])

model.compile(optimizer="adam",
              loss={"priority": "mean_squared_error", "department": "categorical_crossentropy"},
              metrics={"priority": ["mean_absolute_error"], "department": ["accuracy"]}
)

print(model.layers)

title = model.layers[0].output
text_body = model.layers[1].output
tags = model.layers[2].output
priority = model.layers[-1].output
department = model.layers[-2].output
features = model.layers[4].output
difficulty = keras.layers.Dense(units=64, activation="softmax",
                                name="difficulty")(features)

new_model = keras.Model(inputs=[title, text_body, tags],
                    outputs=[priority, department, difficulty])

print(model.layers)

keras.utils.plot_model(model, "saves/3_old_clf.png", show_shapes=True)
keras.utils.plot_model(new_model, "saves/3_updated_clf.png", show_shapes=True)
