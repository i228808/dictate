import numpy as np
import onnxruntime

session = onnxruntime.InferenceSession("silero_vad.onnx")

state = np.zeros((2, 1, 128), dtype=np.float32)
context = np.zeros((1, 64), dtype=np.float32)
sr = np.array(16000, dtype=np.int64)

# Generate a 200Hz sine + 400Hz harmonic
t = np.linspace(0, 0.032, 512, endpoint=False)
raw_frame = (0.4 * np.sin(2 * np.pi * 200 * t) + 0.3 * np.sin(2 * np.pi * 400 * t)).astype(np.float32).reshape(1, 512)

# Prepend context!
x = np.concatenate([context, raw_frame], axis=1)
print("Input shape:", x.shape) # Should be (1, 576)

out, state = session.run(None, {'input': x, 'state': state, 'sr': sr})
print("Silero VAD Prob with context:", out[0][0])
