import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter  # or tflite_runtime / tf.lite
from collections import deque
import time

IMG_SIZE = 96

# How many frames of motion to consider and how much motion is “enough”
MOTION_WINDOW = 15          # frames
MOTION_THRESHOLD = 5.0     # pixels (tune this)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit(1)

interpreter = Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface.xml")

print("System ready. Press Q to quit.")

prediction_history = deque(maxlen=15)
motion_history = deque(maxlen=MOTION_WINDOW)  # store (cx, cy) of face center

while True:
    ret, frame_bgr = cap.read()
    if not ret:
        print("Warning: Failed to read frame from webcam.")
        continue

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        cv2.putText(
            frame_bgr,
            "No face detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2,
        )
        motion_history.clear()  # reset when no face
    else:
        # For now, assume single main face: take the largest one
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        (x, y, w, h) = faces[0]

        # ----- LIVENESS: track motion of the face center -----
        cx = x + w / 2.0
        cy = y + h / 2.0
        motion_history.append((cx, cy))

        live = False
        if len(motion_history) >= 2:
            total_motion = 0.0
            for i in range(1, len(motion_history)):
                (px, py) = motion_history[i - 1]
                (cx, cy) = motion_history[i]
                total_motion += abs(cx - px) + abs(cy - py)

            # try smaller threshold now, e.g. 5.0
            live = total_motion >= MOTION_THRESHOLD

        # ----- AUTHENTICITY: run your TFLite model -----
        face = frame_rgb[y:y + h, x:x + w]
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        face = face.astype(np.float32) / 255.0
        face = np.expand_dims(face, axis=0)

        interpreter.set_tensor(input_details[0]["index"], face)
        interpreter.invoke()

        prediction = interpreter.get_tensor(output_details[0]["index"])[0][0]
        prediction_history.append(prediction)
        avg_pred = np.mean(prediction_history)

        if avg_pred > 0.5:
            label = "Real"
            confidence = avg_pred
            base_color = (0, 255, 0)
        else:
            label = "AI Generated"
            confidence = 1 - avg_pred
            base_color = (0, 0, 255)

        # Combine liveness + authenticity for final label
        if not live:
            draw_label = f"STILL / SPOOF? ({label} {confidence:.2f})"
            color = (0, 255, 255)  # yellow
        else:
            draw_label = f"{label} {confidence:.2f}"
            color = base_color

        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame_bgr,
            draw_label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )
        print(f"{draw_label}")

    cv2.imshow("AI Face Detector", frame_bgr)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()