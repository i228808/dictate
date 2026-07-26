import numpy as np
import onnxruntime

session = onnxruntime.InferenceSession("silero_vad.onnx")

# Generate speech-like wave without clipping
t = np.linspace(0, 0.032, 512, endpoint=False)
x_speech = (0.2 * np.sin(2 * np.pi * 200 * t) + 0.1 * np.sin(2 * np.pi * 400 * t)).astype(np.float32).reshape(1, 512)

state = np.zeros((2, 1, 128), dtype=np.float32)
sr = np.array(16000, dtype=np.int64)

for i in range(10):
    out, state = session.run(None, {'input': x_speech, 'state': state, 'sr': sr})
    print(f"Frame {i}: {out[0][0]:.4f}")
