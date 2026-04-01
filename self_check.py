import cv2
import numpy as np
import tensorflow as tf
import os

def run_self_check():
    print("Running System Self-Check...\n")

    # Check OpenCV
    print("Checking OpenCV...")
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Webcam NOT accessible")
        else:
            print("Webcam OK")
        cap.release()
    except:
        print("OpenCV Error")

    # Check Haar Cascade
    print("\nChecking Haar Cascade...")
    if os.path.exists("haarcascade_frontalface.xml"):
        print("Haar Cascade Found")
    else:
        print("Haar Cascade Missing")

    # Check TFLite
    print("\nChecking TFLite...")
    if os.path.exists("model.tflite"):
        try:
            interpreter = tf.lite.Interpreter(model_path="model.tflite")
            interpreter.allocate_tensors()
            print("TFLite Model Loads Successfully")
        except:
            print("TFLite Model Failed to Load")
    else:
        print("No model.tflite found (Using Dummy Mode)")

    print("\nSelf-Check Complete\n")