import os
import cv2
import numpy as np

# Try to import the same Interpreter used in main.py on the Pi
Interpreter = None
try:
    from ai_edge_litert.interpreter import Interpreter as EdgeInterpreter
    Interpreter = EdgeInterpreter
    runtime_name = "ai-edge-litert"
except ImportError:
    try:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
        runtime_name = "tf.lite.Interpreter"
    except ImportError:
        runtime_name = None


IMG_SIZE = 96


def run_self_check():
    print("Running System Self-Check...\n")

    # ---------------- Camera check ----------------
    print("Checking OpenCV camera...")
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("  Webcam NOT accessible (cv2.VideoCapture(0) failed)")
        else:
            print("  Webcam OK")
        cap.release()
    except Exception as e:
        print(f"  OpenCV camera error: {e}")

    # ---------------- Haar cascade check ----------------
    print("\nChecking Haar Cascade...")
    if os.path.exists("haarcascade_frontalface.xml"):
        print("  Haar Cascade found")
    else:
        print("  Haar Cascade MISSING (expected haarcascade_frontalface.xml)")

    # ---------------- TFLite / runtime check ----------------
    print("\nChecking TFLite runtime and model...")
    if not os.path.exists("model.tflite"):
        print("  model.tflite NOT found in current directory")
    elif Interpreter is None:
        print("  No TFLite runtime available (ai-edge-litert or tf.lite not found)")
    else:
        try:
            interpreter = Interpreter(model_path="model.tflite")
            interpreter.allocate_tensors()
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()

            print(f"  TFLite runtime: {runtime_name}")
            print(f"  Input shape expected: {input_details[0]['shape']}")

            # Create a dummy input and run one inference
            dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
            interpreter.set_tensor(input_details[0]["index"], dummy)
            interpreter.invoke()
            out = interpreter.get_tensor(output_details[0]["index"])
            print("  Dummy inference OK, output shape:", out.shape)
        except Exception as e:
            print("  ERROR: TFLite model failed to load or run:", e)

    print("\nSelf-Check Complete\n")


if __name__ == "__main__":
    run_self_check()