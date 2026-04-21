import tensorflow as tf
from tensorflow.keras import layers, models

# Load dataset
dataset = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    image_size=(64,64),
    batch_size=32
)

# Save class names
class_names = dataset.class_names
print("Classes:", class_names)

# Build CNN model
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(64,64,3)),

    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),

    layers.Dense(36, activation='softmax')   # 36 classes (A-Z + 0-9)
])

# Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
model.fit(dataset, epochs=10)

# Save trained model
model.save("isl_model.h5")

print("Model saved as isl_model.h5")