import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Config ────────────────────────────────────────────────────────────────
IMG_SIZE    = 48
NUM_CLASSES = 7
BATCH_SIZE  = 64
MODEL_DIR   = "models"
TEST_DIR    = "data/test"
EMOTIONS    = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# ── Load test set from folder ─────────────────────────────────────────────
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

print("Loading test set ...")
test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    class_mode="categorical",
    batch_size=BATCH_SIZE,
    shuffle=False,
)
y_true = test_gen.classes

# ── Load best model ───────────────────────────────────────────────────────
model = load_model(f"{MODEL_DIR}/emotion_cnn_best.h5")
print("Model loaded.")

# ── Predictions ───────────────────────────────────────────────────────────
y_pred_probs = model.predict(test_gen, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)

# ── Classification report ─────────────────────────────────────────────────
print("\n── Classification Report ──────────────────────────────────")
print(classification_report(y_true, y_pred, target_names=EMOTIONS, digits=3))

macro_f1    = f1_score(y_true, y_pred, average="macro")
weighted_f1 = f1_score(y_true, y_pred, average="weighted")
accuracy    = np.mean(y_pred == y_true)
print(f"Test accuracy : {accuracy:.4f}")
print(f"Macro F1      : {macro_f1:.4f}")
print(f"Weighted F1   : {weighted_f1:.4f}")

# ── Confusion matrix ──────────────────────────────────────────────────────
cm      = confusion_matrix(y_true, y_pred)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=axes[0])
axes[0].set_title("Confusion Matrix — counts")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("True")

sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=axes[1])
axes[1].set_title("Confusion Matrix — normalised")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("True")

plt.tight_layout()
plt.savefig("logs/confusion_matrix.png", dpi=150)
plt.show()
print("Saved → logs/confusion_matrix.png")

# ── Training curves ───────────────────────────────────────────────────────
try:
    log = pd.read_csv("logs/training_log.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].plot(log.epoch, log.accuracy,     label="Train acc")
    axes[0].plot(log.epoch, log.val_accuracy, label="Val acc")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(log.epoch, log.loss,     label="Train loss")
    axes[1].plot(log.epoch, log.val_loss, label="Val loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("logs/training_curves.png", dpi=150)
    plt.show()
    print("Saved → logs/training_curves.png")
except FileNotFoundError:
    print("No training log CSV found — run train.py first.")
