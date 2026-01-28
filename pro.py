# Handwritten Digit Recognition using CNN (MNIST Dataset)

import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# ----- Load Dataset -----
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# ----- Preprocess -----
x_train = x_train / 255.0
x_test = x_test / 255.0

x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# ----- Build Model -----
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')   # 10 classes (0–9)
])

# ----- Compile Model -----
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# ----- Train Model -----
history = model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

# ----- Evaluate -----
test_loss, test_acc = model.evaluate(x_test, y_test)
print("Test Accuracy:", test_acc)

# ----- Prediction Example -----
predictions = model.predict(x_test)

plt.imshow(x_test[0].reshape(28,28), cmap='gray')
plt.title(f"Predicted: {predictions[0].argmax()}")
plt.show()
