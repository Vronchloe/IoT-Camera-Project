import time
import numpy as np
from ai_edge_litert.interpreter import Interpreter

TFLITE_PATH = "/home/sarvodaya/face-auth/model.tflite"
N = 100

interpreter = Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()

inp = interpreter.get_input_details()
out = interpreter.get_output_details()

dummy = np.random.rand(1, 96, 96, 3).astype(np.float32)

# Warm-up (not timed)
interpreter.set_tensor(inp[0]['index'], dummy)
interpreter.invoke()

# Timed benchmark
start = time.time()
for _ in range(N):
    interpreter.set_tensor(inp[0]['index'], dummy)
    interpreter.invoke()
    _ = interpreter.get_tensor(out[0]['index'])
elapsed = time.time() - start

avg_ms  = elapsed / N * 1000
max_fps = N / elapsed

print("=" * 40)
print(f"  Avg inference time: {avg_ms:.1f} ms")
print(f"  Theoretical max FPS: {max_fps:.1f}")
print("=" * 40)