import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
import os

# 1. Load Data
print("Loading data...")
X = np.load("X.npy")
y = np.load("y.npy")

print(f"✅ Data Loaded. Shape: {X.shape}")

# 2. Calculate Classes Safely
# We cannot use len(unique(y)) because some classes (like 0, E, M) are missing!
# We must assume the max label index is the total count.
num_classes = int(np.max(y) + 1)
print(f"🔢 Total Classes in Model: {num_classes}")
print("(Note: Some classes like 'E' or '0' might have 0 accuracy if no data was found for them)")

# 3. Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Build Model
model = Sequential([
    Dense(128, input_shape=(63,), activation='relu'),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 5. Train
print("🚀 Starting training...")
history = model.fit(X_train, y_train, epochs=40, batch_size=32, validation_data=(X_test, y_test))

# 6. Save Model
model.save("landmark_model.h5")
print("✅ Saved Keras model: landmark_model.h5")

# 7. Convert to TFLite (Android Format)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open('sign_language_model.tflite', 'wb') as f:
    f.write(tflite_model)

print("✅ Saved Android model: sign_language_model.tflite")