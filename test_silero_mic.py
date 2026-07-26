import sounddevice as sd
import numpy as np
import onnxruntime
import time

session = onnxruntime.InferenceSession("silero_vad.onnx")
state = np.zeros((2, 1, 128), dtype=np.float32)
sr = np.array(16000, dtype=np.int64)

print("Testing Silero VAD with 0D scalar SR... Speak now!")

def callback(indata, frames, time_info, status):
    global state
    audio_48k = np.squeeze(indata).astype(np.float32)
    audio_16k = audio_48k[::3]
    audio_16k = np.clip(audio_16k * 5.0, -1.0, 1.0)
    
    x = audio_16k.reshape(1, 512)
    out, state = session.run(None, {'input': x, 'state': state, 'sr': sr})
    prob = out[0][0]
    
    vol = np.linalg.norm(audio_16k) * 10
    bars = "#" * int(prob * 20)
    print(f"\rVol: {vol:05.2f} | Silero Prob: [{prob:.4f}] {bars:<20}", end="", flush=True)

try:
    with sd.InputStream(samplerate=48000, channels=1, callback=callback, blocksize=1536, dtype='float32'):
        sd.sleep(4000)
except KeyboardInterrupt:
    pass
print()
