import numpy as np
import scipy.signal
import onnxruntime

session = onnxruntime.InferenceSession("silero_vad.onnx")
state = np.zeros((2, 1, 128), dtype=np.float32)

audio_48k = np.random.randn(1536).astype(np.float32) * 0.1
audio_16k = scipy.signal.resample(audio_48k, 512)

print("48k norm:", np.linalg.norm(audio_48k))
print("16k norm:", np.linalg.norm(audio_16k))

# Silero expects shape (1, 512)
x = audio_16k.reshape(1, -1).astype(np.float32)
sr = np.array([16000], dtype=np.int64)

inputs = {'input': x, 'sr': sr, 'state': state}
out, state = session.run(None, inputs)

print("Prob:", out[0][0])
