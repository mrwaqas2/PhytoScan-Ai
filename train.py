import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from sklearn.metrics import classification_report
from preprocess import preprocess_leaf_image, IMG_SIZE

BATCH_SIZE = 16
INITIAL_EPOCHS = 12
FINE_TUNE_EPOCHS = 6

def get_file_list(folder_path):
    class_names = sorted([d for d in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, d))])
    file_paths, labels = [], []
    for idx, cname in enumerate(class_names):
        cdir = os.path.join(folder_path, cname)
        for fname in os.listdir(cdir):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                file_paths.append(os.path.join(cdir, fname))
                labels.append(idx)
    return file_paths, labels, class_names

def load_and_preprocess(path_tensor, label_tensor):
    def _py_func(p):
        img = cv2.imread(p.numpy().decode("utf-8"))
        if img is None:
            return np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        proc, _ = preprocess_leaf_image(img)
        return proc
    img_out = tf.py_function(_py_func, [path_tensor], tf.float32)
    img_out.set_shape((IMG_SIZE, IMG_SIZE, 3))
    return img_out, label_tensor

def build_dataset(paths, labels, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=1500, seed=42)
    ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

train_paths, train_labels, class_names = get_file_list("dataset/train")
test_paths, test_labels, _ = get_file_list("dataset/test")
print(f"1. High-Accuracy Pipeline Ready: {len(train_paths)} train | {len(test_paths)} test | {len(class_names)} classes")

with open("class_names.json", "w") as f:
    json.dump(class_names, f)

train_ds = build_dataset(train_paths, train_labels, shuffle=True)
test_ds = build_dataset(test_paths, test_labels, shuffle=False)

data_aug = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.25),
    layers.RandomZoom(0.2),
])

base_model = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
base_model.trainable = False

model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    data_aug,
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.25),
    layers.Dense(len(class_names), activation="softmax")
])

callbacks = [
    tf.keras.callbacks.ModelCheckpoint("leaf_disease_model.keras", save_best_only=True, monitor="val_accuracy", mode="max"),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1)
]

# Stage 1: Train Classification Head
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
print(f"\n2. Stage 1 Training ({INITIAL_EPOCHS} Epochs)...")
h1 = model.fit(train_ds, validation_data=test_ds, epochs=INITIAL_EPOCHS, callbacks=callbacks)

# Stage 2: Fine-Tune Top Layers of MobileNetV2 for Maximum Accuracy
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
print(f"\n3. Stage 2 Fine-Tuning ({FINE_TUNE_EPOCHS} Epochs for Maximum Accuracy)...")
h2 = model.fit(train_ds, validation_data=test_ds, epochs=FINE_TUNE_EPOCHS, callbacks=callbacks)

# Load best saved checkpoint
best_model = tf.keras.models.load_model("leaf_disease_model.keras")
loss, acc = best_model.evaluate(test_ds)
print(f"\n🎯 Final Best Test Accuracy (38 Classes): {acc * 100:.2f}%")

y_pred = np.argmax(best_model.predict(test_ds), axis=1)
with open("classification_report.txt", "w") as f:
    f.write(classification_report(test_labels, y_pred, target_names=class_names))
print("📄 'classification_report.txt' save ho gaya!")

acc_hist = h1.history["accuracy"] + h2.history["accuracy"]
val_acc_hist = h1.history["val_accuracy"] + h2.history["val_accuracy"]
loss_hist = h1.history["loss"] + h2.history["loss"]
val_loss_hist = h1.history["val_loss"] + h2.history["val_loss"]

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(acc_hist, label="Train Accuracy")
plt.plot(val_acc_hist, label="Validation Accuracy")
plt.title("Model Accuracy (Stage 1 + Fine-Tuning)")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss_hist, label="Train Loss")
plt.plot(val_loss_hist, label="Validation Loss")
plt.title("Model Loss (Stage 1 + Fine-Tuning)")
plt.legend()
plt.tight_layout()
plt.savefig("training_results.png")
print("📊 'training_results.png' graph save ho gaya!")
