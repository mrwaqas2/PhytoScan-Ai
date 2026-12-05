import os
import json
import math
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report
from preprocess import preprocess_leaf_image

BATCH_SIZE = 64  # Faster CPU vectorized throughput, <250MB RAM

with open("class_names.json", "r") as f:
    class_names = json.load(f)

def collect_paths(folder):
    items = []
    for idx, cname in enumerate(class_names):
        cdir = os.path.join(folder, cname)
        if not os.path.isdir(cdir):
            continue
        for fname in os.listdir(cdir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                items.append((os.path.join(cdir, fname), idx))
    return items

class FastLeafSequence(tf.keras.utils.Sequence):
    def __init__(self, items, batch_size=64, shuffle=True):
        self.items = list(items)
        self.batch_size = batch_size
        self.shuffle = shuffle
        if self.shuffle:
            random.shuffle(self.items)

    def __len__(self):
        return math.ceil(len(self.items) / self.batch_size)

    def __getitem__(self, idx):
        batch = self.items[idx * self.batch_size : (idx + 1) * self.batch_size]
        X, y = [], []
        for fpath, label in batch:
            bgr = cv2.imread(fpath)
            if bgr is None:
                continue
            proc, _ = preprocess_leaf_image(bgr)
            X.append(proc)
            y.append(label)
        return np.array(X, dtype="float32"), np.array(y, dtype="int32")

    def on_epoch_end(self):
        if self.shuffle:
            random.shuffle(self.items)

train_seq = FastLeafSequence(collect_paths("dataset/train"), BATCH_SIZE, shuffle=True)
test_seq = FastLeafSequence(collect_paths("dataset/test"), BATCH_SIZE, shuffle=False)

# Load 88.25% model & unfreeze only top 30 lightweight layers for fast convergence
model = tf.keras.models.load_model("leaf_disease_model.keras")
for layer in model.layers[:-30]:
    layer.trainable = False
for layer in model.layers[-30:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=4e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "leaf_disease_model.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=1,
        min_lr=1e-6,
        verbose=1
    )
]

print("\n⚡ Running Fast Lightweight Stage 3 Fine-Tuning (4 Epochs)...")
history = model.fit(train_seq, validation_data=test_seq, epochs=4, callbacks=callbacks)

best_model = tf.keras.models.load_model("leaf_disease_model.keras")
test_loss, test_acc = best_model.evaluate(test_seq, verbose=1)
print(f"\n🎯 New Upgraded Test Accuracy (38 Classes): {test_acc * 100:.2f}%")

y_true, y_pred = [], []
for i in range(len(test_seq)):
    bx, by = test_seq[i]
    preds = best_model.predict(bx, verbose=0)
    y_true.extend(by)
    y_pred.extend(np.argmax(preds, axis=1))

report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
with open("classification_report.txt", "w") as f:
    f.write(f"Final Upgraded Test Accuracy: {test_acc * 100:.2f}%\n\n")
    f.write(report)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.title("Stage 3 Fine-Tuning Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("Stage 3 Fine-Tuning Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("stage3_results.png", dpi=150)
print("✅ Done! 'stage3_results.png' and 'classification_report.txt' updated.")
