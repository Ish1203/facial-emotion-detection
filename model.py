from tensorflow.keras import layers, models, regularizers

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

def build_emotion_cnn(input_shape=(48, 48, 1), num_classes=7):
    """
    Custom CNN for FER-2013 emotion classification.
    4 convolutional blocks with increasing filter depth,
    batch normalisation, and aggressive dropout for regularisation.
    """
    reg = regularizers.l2(1e-4)

    model = models.Sequential([

        # ── Block 1: 32 filters ──────────────────────────────────────
        layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=reg,
                      input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=reg),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # ── Block 2: 64 filters ──────────────────────────────────────
        layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=reg),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=reg),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # ── Block 3: 128 filters ─────────────────────────────────────
        layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=reg),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=reg),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # ── Block 4: 256 filters ─────────────────────────────────────
        layers.Conv2D(256, (3, 3), padding="same", kernel_regularizer=reg),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(256, (3, 3), padding="same", kernel_regularizer=reg),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # ── Classifier head ──────────────────────────────────────────
        layers.Flatten(),
        layers.Dense(512, kernel_regularizer=reg),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(0.5),

        layers.Dense(256, kernel_regularizer=reg),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(0.5),

        layers.Dense(num_classes, activation="softmax"),
    ], name="emotion_cnn")

    return model


if __name__ == "__main__":
    m = build_emotion_cnn()
    m.summary()
