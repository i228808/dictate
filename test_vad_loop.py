import numpy as np
import onnxruntime
session = onnxruntime.InferenceSession("silero_vad.onnx")
state = np.zeros((2, 1, 128), dtype=np.float32)
for i in range(10):
    x = (np.random.randn(1, 512) * 0.1).astype(np.float32)
    sr = np.array([16000], dtype=np.int64)
    inputs = {'input': x, 'sr': sr, 'state': state}
    out, state = session.run(None, inputs)
    print(i, "Prob:", out[0][0])
