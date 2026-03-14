import os
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping,
    ReduceLROnPlateau, TensorBoard, CSVLogger
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model import build_emotion_cnn

# ── Config ────────────────────────────────────────────────────────────────
DATA_DIR    = "data"          # expects data/train/ and data/test/
TRAIN_DIR   = os.path.join(DATA_DIR, "train")
TEST_DIR    = os.path.join(DATA_DIR, "test")
MODEL_DIR   = "models"
LOG_DIR     = "logs"
IMG_SIZE    = 48
NUM_CLASSES = 7
BATCH_SIZE  = 64
EPOCHS      = 80
LR          = 1e-3
EMOTIONS    = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR,   exist_ok=True)


# ── 1. Data generators (reads directly from folders) ─────────────────────
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode="nearest",
    validation_split=0.1,
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.1,
)

print("Loading training data ...")
train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=True,
    subset="training",
    seed=42,
)

print("Loading validation data ...")
val_gen = val_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=False,
    subset="validation",
    seed=42,
)

print(f"\nClass indices: {train_gen.class_indices}")
print(f"Train samples : {train_gen.samples}")
print(f"Val samples   : {val_gen.samples}")


# ── 2. Class weights (handles Disgust/Fear imbalance) ────────────────────
labels = train_gen.classes
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=labels
)
class_weight_dict = dict(enumerate(class_weights))
print("\nClass weights:")
for k, v in class_weight_dict.items():
    print(f"  {EMOTIONS[k]}: {v:.2f}")


# ── 3. Build & compile model ──────────────────────────────────────────────
model = build_emotion_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 1),
                          num_classes=NUM_CLASSES)

model.compile(
    optimizer=Adam(learning_rate=LR),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()


# ── 4. Callbacks ──────────────────────────────────────────────────────────
callbacks = [
    ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "emotion_cnn_best.h5"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
    EarlyStopping(
        monitor="val_accuracy",
        patience=12,
        restore_best_weights=True,
        verbose=1,
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1,
    ),
    TensorBoard(log_dir=LOG_DIR, histogram_freq=0),
    CSVLogger(os.path.join(LOG_DIR, "training_log.csv")),
]


# ── 5. Train ──────────────────────────────────────────────────────────────
print("\nStarting training ...")
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1,
)


# ── 6. Save final weights ─────────────────────────────────────────────────
final_path = os.path.join(MODEL_DIR, "emotion_cnn.h5")
model.save(final_path)
print(f"\nModel saved → {final_path}")
