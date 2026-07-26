import sounddevice as sd
import numpy as np
import sys

print("=== Available Audio Devices ===")
print(sd.query_devices())
print("\nDefault input device index:", sd.default.device[0])

print("\nTesting microphone... (Speak loudly!)")
print("Press Ctrl+C to stop.")

def callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    
    # Calculate volume
    volume_norm = np.linalg.norm(indata) * 10
    
    # Print a volume bar
    print("|" * int(volume_norm))

try:
    with sd.InputStream(channels=1, callback=callback, blocksize=512):
        sd.sleep(10000)
except KeyboardInterrupt:
    pass
