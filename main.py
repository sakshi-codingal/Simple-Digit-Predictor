import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

train_images = train_images / 255.0
test_images = test_images / 255.0

network = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

network.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

network.fit(train_images, train_labels, epochs=5)

loss_value, accuracy_value = network.evaluate(test_images, test_labels)

print(f"Model accuracy on test data: {accuracy_value}")

results = network.predict(test_images)

plt.imshow(test_images[0], cmap=plt.cm.binary)
plt.title(f"Model prediction: {results[0].argmax()}")
plt.show()