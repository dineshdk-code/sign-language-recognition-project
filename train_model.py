
from pathlib import Path
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ============================
# CONFIGURATION
# ============================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "gesture_data"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (200, 200)
BATCH_SIZE = 32
EPOCHS = 25
SEED = 42

print("\nSIGN LANGUAGE CNN TRAINING")
print("============================")

# ============================
# LOAD DATASET
# ============================

train_data = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE
)

val_data = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE
)

class_names = train_data.class_names
num_classes = len(class_names)

print("\nDetected gestures:", class_names)
print("Total gestures:", num_classes)

# Save class labels
with open(MODEL_DIR / "class_names.json", "w") as f:
    json.dump(class_names, f)

# ============================
# PREPROCESSING
# ============================

def preprocess(images, labels):
    images = tf.cast(images, tf.float32) / 255.0
    return images, labels

train_data = train_data.map(preprocess)
val_data = val_data.map(preprocess)

train_data = train_data.prefetch(tf.data.AUTOTUNE)
val_data = val_data.prefetch(tf.data.AUTOTUNE)

# ============================
# CNN ARCHITECTURE
# ============================

model = keras.Sequential([
    keras.Input(shape=(200, 200, 1)),

    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),

    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ============================
# TRAINING CALLBACKS
# ============================

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    keras.callbacks.ModelCheckpoint(
        MODEL_DIR / "gesture_model.keras",
        monitor="val_accuracy",
        save_best_only=True
    ),

    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        patience=3,
        factor=0.5
    )
]

# ============================
# TRAIN CNN
# ============================

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ============================
# EVALUATION
# ============================

loss, accuracy = model.evaluate(val_data)

print("\n============================")
print("TRAINING COMPLETED")
print("============================")
print("Gesture classes:", num_classes)
print(f"Validation accuracy: {accuracy * 100:.2f}%")
print("Model location:", MODEL_DIR)
