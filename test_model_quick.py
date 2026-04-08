import cv2
import numpy as np
import tensorflow as tf
import random
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

IMG_SIZE = 96

interpreter = tf.lite.Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()

input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

test_dir_real = r"C:\Users\Sarvodaya\Desktop\face_dataset\real_vs_fake\real-vs-fake\test\real"
test_dir_fake = r"C:\Users\Sarvodaya\Desktop\face_dataset\real_vs_fake\real-vs-fake\test\fake"

real_images = [(os.path.join(test_dir_real, f), "REAL")
               for f in random.sample(os.listdir(test_dir_real), 5)]
fake_images = [(os.path.join(test_dir_fake, f), "AI")
               for f in random.sample(os.listdir(test_dir_fake), 5)]

test_images = real_images + fake_images
random.shuffle(test_images)

print(f"{'Image':<30} {'Expected':<12} {'Predicted':<15} {'Confidence':<10} {'Pass?'}")
print("-" * 75)

correct = 0

for path, expected in test_images:
    img = cv2.imread(path)

    if img is None:
        print(f"{os.path.basename(path):<30} {'ERROR: Image not found'}")
        continue

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)      # ← fix: BGR → RGB to match training
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)

    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()

    pred = interpreter.get_tensor(output_details[0]['index'])[0][0]

    if pred > 0.5:
        label      = "REAL"
        confidence = pred
    else:
        label      = "AI"
        confidence = 1 - pred

    passed = "✅" if label == expected else "❌"
    if label == expected:
        correct += 1

    print(f"{os.path.basename(path):<30} {expected:<12} {label:<15} {confidence:.2f}       {passed}")

print("-" * 75)
print(f"Result: {correct}/{len(test_images)} correct")

import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Real', 'AI Generated'],
            yticklabels=['Real', 'AI Generated'],
            annot_kws={'size': 14})
plt.ylabel('Actual', fontsize=12)
plt.xlabel('Predicted', fontsize=12)
plt.title('Confusion Matrix — Test Set (20,000 images)', fontsize=13)
plt.tight_layout()
plt.savefig('confusion_matrix_heatmap.png', dpi=150, bbox_inches='tight')

if correct == len(test_images):
    print("\nModel looks good. Proceed with demo.")
elif correct >= len(test_images) * 0.75:
    print("\nModel is okay but not great. Usable for demo with caveats.")
else:
    print("\nModel is broken. Likely defaulting to one label. Needs retraining.")