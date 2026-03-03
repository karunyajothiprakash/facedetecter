"""
Face Mask Detection - Core Model
=================================

Uses   : TensorFlow/Keras + MobileNetV2 transfer learning
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import (AveragePooling2D, Dense, Dropout,
                                     Flatten, Input)
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import classification_report
import cv2
import imutils
from imutils import paths
import matplotlib.pyplot as plt
import pickle

# ─── Config ────────────────────────────────────────────────────────────────────
IMG_SIZE    = 224          # MobileNetV2 input size
INIT_LR     = 1e-4         # Learning rate (head only)
FINE_LR     = 1e-5         # Learning rate (fine-tune)
EPOCHS_HEAD = 20           # Epochs to train top layers
EPOCHS_FINE = 10           # Epochs for fine-tuning
BATCH_SIZE  = 32
CONFIDENCE  = 0.5          # Detection confidence threshold

COLORS = {
    "with_mask":    (0, 200, 0),    # Green  — mask on
    "without_mask": (0, 0, 220),    # Red    — no mask
}

# ─── Build / Load Model ────────────────────────────────────────────────────────

def build_model(num_classes: int = 2) -> Model:
    """Create MobileNetV2-based classifier (frozen base + custom head)."""
    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_tensor=Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    )
    base.trainable = False          # freeze base for head-training phase

    head = base.output
    head = AveragePooling2D(pool_size=(7, 7))(head)
    head = Flatten()(head)
    head = Dense(128, activation="relu")(head)
    head = Dropout(0.5)(head)
    head = Dense(num_classes, activation="softmax")(head)

    model = Model(inputs=base.input, outputs=head)
    model.compile(
        optimizer=Adam(learning_rate=INIT_LR),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_trained_model(model_path: str):
    """Load a previously saved .h5 model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    return load_model(model_path)


# ─── Data Loading ──────────────────────────────────────────────────────────────

def load_dataset(dataset_dir: str):
    """
    Load images from:
        dataset_dir/
            with_mask/    *.jpg / *.png
            without_mask/ *.jpg / *.png
    Returns: (data, labels) as numpy arrays.
    """
    data, labels = [], []
    image_paths = sorted(list(paths.list_images(dataset_dir)))

    print(f"[INFO] Found {len(image_paths)} images in '{dataset_dir}'")

    for img_path in image_paths:
        label = img_path.split(os.sep)[-2]          # folder name = class label
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
        image = img_to_array(image)
        image = preprocess_input(image)
        data.append(image)
        labels.append(label)

    data   = np.array(data,   dtype="float32")
    labels = np.array(labels)
    lb     = LabelBinarizer()
    labels = lb.fit_transform(labels)
    labels = to_categorical(labels)

    print(f"[INFO] Classes detected: {lb.classes_}")
    return data, labels, lb


# ─── Training ─────────────────────────────────────────────────────────────────

def train(dataset_dir: str,
          model_save_path: str = "mask_detector.h5",
          lb_save_path:    str = "label_binarizer.pkl"):
    """Full training pipeline with optional fine-tuning."""

    # 1. Load data
    data, labels, lb = load_dataset(dataset_dir)
    (trainX, testX, trainY, testY) = train_test_split(
        data, labels, test_size=0.20, stratify=labels, random_state=42
    )

    # 2. Data augmentation
    aug = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    # 3. Build model
    model = build_model(num_classes=len(lb.classes_))

    # Phase 1 — Head only
    print("\n[PHASE 1] Training classification head …")
    H1 = model.fit(
        aug.flow(trainX, trainY, batch_size=BATCH_SIZE),
        steps_per_epoch=len(trainX) // BATCH_SIZE,
        validation_data=(testX, testY),
        validation_steps=len(testX) // BATCH_SIZE,
        epochs=EPOCHS_HEAD,
    )

    # Phase 2 — Fine-tune top layers of base
    print("\n[PHASE 2] Fine-tuning top layers …")
    base_model = model.layers[0] if hasattr(model.layers[0], 'layers') else None
    # Unfreeze last 20 layers of MobileNetV2
    for layer in model.layers[-20:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=FINE_LR),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    H2 = model.fit(
        aug.flow(trainX, trainY, batch_size=BATCH_SIZE),
        steps_per_epoch=len(trainX) // BATCH_SIZE,
        validation_data=(testX, testY),
        validation_steps=len(testX) // BATCH_SIZE,
        epochs=EPOCHS_FINE,
    )

    # 4. Evaluate
    print("\n[INFO] Evaluating model …")
    predY = model.predict(testX, batch_size=BATCH_SIZE)
    predY = np.argmax(predY, axis=1)
    print(classification_report(
        np.argmax(testY, axis=1), predY, target_names=lb.classes_
    ))

    # 5. Save model & label binarizer
    model.save(model_save_path)
    with open(lb_save_path, "wb") as f:
        pickle.dump(lb, f)
    print(f"[INFO] Model saved  → {model_save_path}")
    print(f"[INFO] Labels saved → {lb_save_path}")

    # 6. Plot training curves
    _plot_history(H1, H2, EPOCHS_HEAD, EPOCHS_FINE)
    return model, lb


def _plot_history(H1, H2, e1, e2):
    """Plot combined training accuracy & loss."""
    acc  = H1.history["accuracy"]  + H2.history["accuracy"]
    val  = H1.history["val_accuracy"] + H2.history["val_accuracy"]
    loss = H1.history["loss"]      + H2.history["loss"]
    vloss= H1.history["val_loss"]  + H2.history["val_loss"]
    N    = e1 + e2

    plt.style.use("ggplot")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(range(N), acc,  label="Train Acc")
    axes[0].plot(range(N), val,  label="Val Acc", linestyle="--")
    axes[0].axvline(e1, color="gray", linestyle=":", label="Fine-tune start")
    axes[0].set_title("Accuracy"); axes[0].legend()

    axes[1].plot(range(N), loss,  label="Train Loss")
    axes[1].plot(range(N), vloss, label="Val Loss", linestyle="--")
    axes[1].axvline(e1, color="gray", linestyle=":", label="Fine-tune start")
    axes[1].set_title("Loss"); axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_plot.png", dpi=150)
    plt.show()
    print("[INFO] Training plot saved → training_plot.png")


# ─── Inference helpers ────────────────────────────────────────────────────────

def preprocess_face(face_img: np.ndarray) -> np.ndarray:
    """Resize, preprocess a cropped face ROI for model input."""
    face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
    face = img_to_array(face)
    face = preprocess_input(face)
    return np.expand_dims(face, axis=0)


def predict_mask(face_img: np.ndarray, model, lb) -> tuple:
    """
    Predict mask label for a single face ROI.
    Returns: (label_str, confidence_float, color_bgr)
    """
    preds  = model.predict(preprocess_face(face_img))[0]
    idx    = np.argmax(preds)
    label  = lb.classes_[idx]
    conf   = preds[idx]
    color  = COLORS.get(label, (255, 255, 255))
    return label, float(conf), color
