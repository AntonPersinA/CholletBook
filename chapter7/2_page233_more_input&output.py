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



import numpy as np

num_samples = 1280

title_data = np.random.randint(0, 2, size=(num_samples, vocab_size))
text_body_data = np.random.randint(0, 2, size=(num_samples, vocab_size))
tags_data = np.random.randint(0, 2, size=(num_samples, num_tags))

priority_data = np.random.random(size=(num_samples, 1))
department_data = np.random.randint(0, 1, size=(num_samples, num_departments))




model.compile(optimizer="adam",
              # loss=["mean_squared_error", "categorical_crossentropy"], # снизу аналог
              loss={"priority": "mean_squared_error", "department": "categorical_crossentropy"},
              # metrics=[["mean_absolute_error"], ["accuracy"]],
              metrics={"priority": ["mean_absolute_error"], "department": ["accuracy"]}
)

model.fit([title_data, text_body_data, tags_data],
          [priority_data, department_data],
          epochs=2, batch_size=64)

model.evaluate([title_data, text_body_data, tags_data],
               [priority_data, department_data])

pred_priority, pred_department = (
    model.predict([title_data, text_body_data, tags_data]))













