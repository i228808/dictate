import numpy as np
import scipy.signal
import onnxruntime

session = onnxruntime.InferenceSession("silero_vad.onnx")
state = np.zeros((2, 1, 128), dtype=np.float32)

# Generate a 400Hz sine wave (similar to a human voice tone)
t = np.linspace(0, 0.032, 512, endpoint=False)
audio_16k = 0.5 * np.sin(2 * np.pi * 400 * t).astype(np.float32)

x = audio_16k.reshape(1, -1)
sr = np.array([16000], dtype=np.int64)

inputs = {'input': x, 'sr': sr, 'state': state}
out, state = session.run(None, inputs)

print("Voice Prob:", out[0][0])
