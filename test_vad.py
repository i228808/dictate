import numpy as np
import onnxruntime
import time
session = onnxruntime.InferenceSession("silero_vad.onnx")
state = np.zeros((2, 1, 128), dtype=np.float32)
x = np.random.randn(1, 512).astype(np.float32)
sr = np.array([16000], dtype=np.int64)
inputs = {'input': x, 'sr': sr, 'state': state}
try:
    out, state = session.run(None, inputs)
    print("ONNX VAD works! Prob:", out[0][0])
except Exception as e:
    print("Error:", e)
