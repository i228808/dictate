import sounddevice as sd
import numpy as np

def callback(indata, frames, time, status):
    audio = np.squeeze(indata).astype(np.float32)
    print("Norm:", np.linalg.norm(audio))

try:
    with sd.InputStream(samplerate=48000, channels=1, callback=callback, blocksize=1536, dtype='float32'):
        sd.sleep(3000)
except Exception as e:
    print("Error:", e)
