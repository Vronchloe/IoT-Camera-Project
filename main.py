import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from collections import deque
from picamera2 import Picamera2
import time

IMG_SIZE = 96

MOTION_WINDOW    = 15
MOTION_THRESHOLD = 5.0

# ----- Camera setup -----
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
))
picam2.start()

# ----- Model setup -----
interpreter = Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ----- Cascade setup -----
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface.xml")

print("System ready. Press Q to quit.")

prediction_history = deque(maxlen=15)
motion_history     = deque(maxlen=MOTION_WINDOW)

fps_start = time.time()
fps_count = 0
fps_display = 0.0

while True:
    frame_rgb = picam2.capture_array()                          # RGB888 from Pi Camera
    fps_count += 1
    if fps_count >= 15:
        fps_display = fps_count / (time.time() - fps_start)
        fps_start = time.time()
        fps_count = 0
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)      # BGR for cv2 drawing/display
    gray      = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)     # Grayscale for Haar Cascade

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        cv2.putText(
            frame_bgr, "No face detected",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
            1, (255, 255, 0), 2,
        )
        motion_history.clear()
    else:
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        (x, y, w, h) = faces[0]

        # ----- LIVENESS: track motion of face center -----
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
            live = total_motion >= MOTION_THRESHOLD

        # ----- AUTHENTICITY: TFLite inference -----
        face = frame_rgb[y:y + h, x:x + w]                     # crop from RGB frame
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        face = face.astype(np.float32) / 255.0
        face = np.expand_dims(face, axis=0)

        interpreter.set_tensor(input_details[0]["index"], face)
        interpreter.invoke()

        prediction = interpreter.get_tensor(output_details[0]["index"])[0][0]
        prediction_history.append(prediction)
        avg_pred = np.mean(prediction_history)

        if abs(avg_pred - 0.5) < 0.08:        # within ±8% of threshold
            label      = "UNCERTAIN"
            confidence = avg_pred
            base_color = (0, 255, 255)         # yellow
        elif avg_pred > 0.5:
            label      = "Real"
            confidence = avg_pred
            base_color = (0, 255, 0)
        else:
            label      = "AI Generated"
            confidence = 1 - avg_pred
            base_color = (0, 0, 255)
        

        if not live:
            draw_label = f"STILL / SPOOF? ({label} {confidence:.2f})"
            color = (0, 255, 255)
        else:
            draw_label = f"{label} {confidence:.2f}"
            color = base_color

        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame_bgr, draw_label,
            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, color, 2,
        )
        print(draw_label)

    cv2.putText(frame_bgr, f"FPS: {fps_display:.1f}", (520, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("AI Face Detector", frame_bgr)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

picam2.stop()
cv2.destroyAllWindows()