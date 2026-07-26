import sounddevice as sd
import numpy as np
import onnxruntime

class OnnxVAD:
    def __init__(self, model_path="silero_vad.onnx"):
        self.session = onnxruntime.InferenceSession(model_path)
        self.reset_states()
        
    def reset_states(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)
        self.sr = np.array(16000, dtype=np.int64)
        
    def __call__(self, x_512):
        x_frame = x_512.reshape(1, 512).astype(np.float32)
        x_with_context = np.concatenate([self.context, x_frame], axis=1)
        
        out, self.state = self.session.run(None, {
            'input': x_with_context, 
            'state': self.state, 
            'sr': self.sr
        })
        
        self.context = x_frame[:, -64:]
        return out[0][0]

vad = OnnxVAD("silero_vad.onnx")

def callback(indata, frames, time_info, status):
    audio_48k = np.squeeze(indata).astype(np.float32)
    audio_16k = audio_48k[::3]
    
    prob = vad(audio_16k)
    vol = np.linalg.norm(audio_16k) * 10
    bars = "#" * int(prob * 20)
    print(f"\rVol: {vol:05.2f} | Silero VAD Prob: [{prob:.4f}] {bars:<20}", end="", flush=True)

print("Testing PERFECT Silero VAD... Try talking / staying silent!")
try:
    with sd.InputStream(samplerate=48000, channels=1, callback=callback, blocksize=1536, dtype='float32'):
        sd.sleep(4000)
except KeyboardInterrupt:
    pass
print()
