import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL']  = '3'

IMG_SIZE   = 96
BATCH_SIZE = 16
TEST_DIR   = r"C:\Users\Sarvodaya\Desktop\face_dataset\real_vs_fake\real-vs-fake\test"

# ── Load test dataset ─────────────────────────────────────────────
test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    TEST_DIR, image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, shuffle=False)

class_names = test_ds.class_names
print("Classes:", class_names)

def preprocess(x, y):
    return tf.cast(x, tf.float32) / 255.0, y

test_ds = test_ds.map(preprocess).prefetch(tf.data.AUTOTUNE)

# ── Load TFLite model ─────────────────────────────────────────────
interpreter = tf.lite.Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ── Run inference on all 20,000 test images ───────────────────────
y_true, y_pred = [], []
batch_num = 0
for images, labels in test_ds:
    batch_num += 1
    if batch_num % 50 == 0:
        print(f"  Processing batch {batch_num}...")
    for i in range(len(images)):
        img = np.expand_dims(images[i].numpy(), axis=0)
        interpreter.set_tensor(input_details[0]['index'], img)
        interpreter.invoke()
        pred = interpreter.get_tensor(output_details[0]['index'])[0][0]
        y_true.append(labels[i].numpy())
        y_pred.append(1 if pred > 0.5 else 0)

# ── Print results ─────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
print("\n=== TEST SET RESULTS ===")
print(cm)
print(classification_report(y_true, y_pred, target_names=class_names))

# ── Confusion matrix heatmap ──────────────────────────────────────
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            annot_kws={'size': 13})
plt.ylabel('Actual', fontsize=11)
plt.xlabel('Predicted', fontsize=11)
plt.title('Confusion matrix — test set (20,000 images)', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix_test.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: confusion_matrix_test.png")