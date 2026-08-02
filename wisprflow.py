import utils.transport
import utils.session
import os
import sys
import re
import time as time_module
import wave
import tempfile
import subprocess
import sounddevice as sd
import numpy as np
import onnxruntime
import ctypes

# Automatically locate and pre-load NVIDIA CUDA libraries if installed via pip
site_packages = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages")
nvidia_dir = os.path.join(site_packages, "nvidia")
if os.path.exists(nvidia_dir):
    for root, _, files in os.walk(nvidia_dir):
        for f in files:
            if f.startswith("libcublas") or f.startswith("libcudnn"):
                try:
                    ctypes.CDLL(os.path.join(root, f), mode=ctypes.RTLD_GLOBAL)
                except Exception:
                    pass

from faster_whisper import WhisperModel
from dotenv import load_dotenv

# Load env variables
load_dotenv()

# Initialize Local GPU Whisper
print("⚡ Initializing Faster-Whisper on NVIDIA RTX 4060 GPU...")
try:
    from huggingface_hub import snapshot_download
    print("📦 Downloading/Verifying 'small.en' model weights from HuggingFace...")
    model_path = snapshot_download(repo_id="Systran/faster-whisper-small.en")
    
    whisper_model = WhisperModel(model_path, device="cuda", compute_type="float16")
    print("✅ Successfully loaded Faster-Whisper on CUDA GPU!")
except Exception as e:
    print(f"⚠️ CUDA GPU acceleration failed ({e}). Falling back to CPU...")
    whisper_model = WhisperModel("small.en", device="cpu", compute_type="int8")

# Audio settings
CAPTURE_RATE = 48000
VAD_RATE = 16000
CHUNK_SIZE_48K = 1536  # 48000 Hz * 0.032s = 1536 samples
CHUNK_SIZE_16K = 512   # 16000 Hz * 0.032s = 512 samples

class OnnxSileroVAD:
    """Official Silero VAD v5 ONNX implementation with context buffer."""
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

class VADAudio:
    def __init__(self):
        print("Loading Silero VAD (ONNX Engine)...")
        if not os.path.exists("silero_vad.onnx"):
            print("❌ silero_vad.onnx not found.")
            sys.exit(1)
            
        self.vad = OnnxSileroVAD("silero_vad.onnx")
        self.recording = False
        self.audio_data = []
        self.silence_start_time = None
        
    def callback(self, indata, frames, callback_time, status):
        audio_chunk_48k = np.squeeze(indata).astype(np.float32)
        
        # Simple decimation (take every 3rd sample)
        audio_chunk_16k = audio_chunk_48k[::3]
        
        prob = self.vad(audio_chunk_16k)
        vol = np.linalg.norm(audio_chunk_16k) * 10
        
        is_speech = prob > 0.3
            
        if not self.recording:
            bars = "#" * int(prob * 20)
            print(f"\rVol: {vol:05.2f} | Silero Prob: [{prob:.2f}] {bars:<20}", end="", flush=True)
            
        if is_speech:
            if not self.recording:
                print(f"\n🎙️ Speech detected! (Confidence: {prob:.2f})")
                self.recording = True
                self.audio_data = []
            self.silence_start_time = None
        else:
            if self.recording:
                if self.silence_start_time is None:
                    self.silence_start_time = time_module.time()
                elif time_module.time() - self.silence_start_time > 0.8: # 0.8s silence to stop
                    print("\n🛑 Silence detected, stopping recording...")
                    self.recording = False
                    raise sd.CallbackStop()
                
        if self.recording:
            self.audio_data.append(audio_chunk_48k)

    def record_until_silence(self):
        print("\nReady. Listening for voice...")
        self.vad.reset_states()
        self.recording = False
        self.audio_data = []
        self.silence_start_time = None
        
        with sd.InputStream(samplerate=CAPTURE_RATE, channels=1, 
                            callback=self.callback, blocksize=CHUNK_SIZE_48K, dtype='float32'):
            while self.recording or len(self.audio_data) == 0:
                sd.sleep(100)
                
        if not self.audio_data:
            return None
            
        audio_np = np.concatenate(self.audio_data)
        
        temp_dir = tempfile.gettempdir()
        temp_path = os.path.join(temp_dir, "wisprflow_audio.wav")
        
        audio_int16 = (audio_np * 32767).astype(np.int16)
        
        with wave.open(temp_path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(CAPTURE_RATE)
            wf.writeframes(audio_int16.tobytes())
            
        return temp_path

def clean_transcript(text):
    """Deterministic transcript cleanup — filler removal, stutter fix, formatting.

    Principles (never violated):
      - NEVER change vocabulary, word choice, or meaning.
      - NEVER filter, censor, or soften profanity.
      - NEVER summarize or paraphrase.
      - ONLY remove filler sounds/phrases and repeated-word stutters.
      - Add basic capitalization + trailing punctuation.
    """
    if not text:
        return text

    # ── 1. Normalise whitespace ──────────────────────────────────────────
    text = re.sub(r'\s+', ' ', text).strip()

    # ── 2. Non-lexical filled pauses (um, uh, er, ah, mm, hmm, etc.) ────
    text = re.sub(
        r'\b(um+|uh+|er+|erm+|ah+|eh+|em+|mm+|hmm+|mmm+)\b,?\s*',
        '', text, flags=re.IGNORECASE
    )

    # ── 3. Lexical filler phrases (whole-phrase, case-insensitive) ──────
    FILLER_PHRASES = [
        (r"\byou\s+know\b",             r''),
        (r"\by'?\s*know\b",             r''),
        (r"\bi\s+mean\b",               r''),
        (r"\bsort\s+of\b",              r''),
        (r"\bsorta\b",                  r''),
        (r"\bkind\s+of\b",              r''),
        (r"\bkinda\b",                  r''),
        (r"\bbasically\b",              r''),
        (r"\bactually\b",               r''),
        (r"\bliterally\b",              r''),
        (r"\banyways?\b",               r''),
        (r"\bi\s+guess\b",              r''),
        (r"\bi\s+suppose\b",            r''),
        (r"\byou\s+see\b",              r''),
        (r"\byou\s+know\s+what\s+i\s+mean\b", r''),
    ]
    for pattern, replacement in FILLER_PHRASES:
        text = re.sub(pattern + r',?\s*', replacement, text, flags=re.IGNORECASE)

    # ── 4. "like" as filler (requires a comma — verb "like" has none) ──
    #    Replace with a space — the commas came with the filler.
    text = re.sub(r',\s*\blike\b\s*,?\s*', ' ', text, flags=re.IGNORECASE)

    # ── 5. Leading discourse-marker fillers ─────────────────────────────
    LEADING_FILLER = r'(?:well|so|okay|ok|like|just|right|now|anyway|anyways|i\s+mean)\b'
    text = re.sub(
        r'(?:^|(?<=[.!?]\s))(?:\s*' + LEADING_FILLER + r'[,.!?\s]*)+',
        lambda m: m.group(0)[0] if m.group(0) and m.group(0)[0] in '.!?' else '',
        text,
        flags=re.IGNORECASE
    )

    # ── 6. Trailing tag-filler before end punctuation ───────────────────
    TRAILING_TAG = r'(?:right|okay|ok|you\s+know|i\s+guess|i\s+suppose|huh|eh)'
    text = re.sub(
        r'\s*[,.\s]+\s*' + TRAILING_TAG + r'\b\s*([.!?]|$)',
        lambda m: m.group(1) if m.group(1) in '.!?' else '.',
        text, flags=re.IGNORECASE
    )

    # ── 7. Stutter / repetition removal ─────────────────────────────────
    words = text.split()
    if len(words) > 1:
        cleaned = [words[0]]
        for w in words[1:]:
            if w.lower() != cleaned[-1].lower():
                cleaned.append(w)
        text = ' '.join(cleaned)

    # ── 8. Final cleanup ────────────────────────────────────────────────
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\s([.,!?;:])', r'\1', text)
    text = re.sub(r',\s*,', ',', text)                          # collapse ", ," → ","
    text = re.sub(r'([.,!?;:])\1+', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'^\s*[,.;:!?]+\s*', '', text)
    text = re.sub(r'\s*[,.;:!?]+\s*$', '', text)
    text = text.strip()

    if not text:
        return text

    text = text[0].upper() + text[1:]
    if text[-1] not in '.!?':
        text += '.'

    return text

def transcribe_and_format(audio_path):
    print("\n🚀 Transcribing locally on RTX 4060 GPU with Faster-Whisper...")
    start_time = time_module.time()
    
    segments, info = whisper_model.transcribe(audio_path, beam_size=5, language="en")
    raw_transcript = " ".join([segment.text for segment in segments]).strip()
    
    elapsed = (time_module.time() - start_time) * 1000
    print(f"📝 Raw Transcript ({elapsed:.0f}ms): {raw_transcript}")
    
    if not raw_transcript:
        return ""

    return clean_transcript(raw_transcript)

def find_working_mic():
    """Find a microphone device that actually captures audio signal.

    On KDE Plasma (and some other setups), PipeWire's 'default' device
    returns silence.  We test every input device for ~0.5 s and pick the
    one with the strongest peak signal.  Falls back to the OS default if
    no device produces a signal.
    """
    import numpy as np

    candidates = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev['max_input_channels'] == 0:
            continue
        try:
            rate = int(dev['default_samplerate'])
            rate = max(16000, min(48000, rate))  # clamp to useful range
            rec = sd.rec(int(0.5 * rate), samplerate=rate,
                         channels=1, device=idx, dtype='float32')
            sd.wait()
            peak = float(np.max(np.abs(rec)))
            name = dev['name']
            candidates.append((peak, idx, name, rate))
        except Exception:
            continue

    candidates.sort(key=lambda x: x[0], reverse=True)

    if not candidates:
        print("⚠️  No input devices found, using system default.")
        return None

    peak, idx, name, rate = candidates[0]
    if peak < 0.001:
        print(f"⚠️  No signal on any mic (best peak={peak:.6f}). Using device [{idx}] {name} anyway.")
    else:
        print(f"🎤 Auto-selected mic [{idx}] {name} (peak={peak:.4f}, {rate} Hz)")

    return idx


def inject_text(text):
    """Inject text into the focused window using the best available method.

    Tries multiple strategies in order:
      1. ydotool (Linux uinput — works on KDE, GNOME, wlroots, X11)
      2. wtype    (wlroots compositors — Sway, Hyprland, Niri, River)
      3. xdotool  (XWayland / X11 fallback)
      4. Clipboard only (manual paste)
    """
    if not text:
        print("⚠️ No text to inject.")
        return

    print(f"⌨️ Injecting text: {text}")

    # Copy to clipboard — always succeeds if wl-clipboard is installed
    clipboard_ok = False
    try:
        subprocess.run(['wl-copy', '-p'], input=text.encode('utf-8'), check=False)
        subprocess.run(['wl-copy'], input=text.encode('utf-8'), check=True)
        clipboard_ok = True
    except Exception as e:
        print(f"⚠️  Clipboard copy warning: {e}")

    time_module.sleep(0.1)

    # ── Strategy 1: ydotool (Linux kernel uinput, compositor-agnostic) ──
    try:
        res = subprocess.run(
            ['ydotool', 'key', '29:1', '47:1', '47:0', '29:0'],
            check=False, capture_output=True, text=True
        )
        if res.returncode == 0:
            print("✅ Injected via ydotool (Ctrl+V)")
            return
    except FileNotFoundError:
        pass  # ydotool not installed
    except Exception:
        pass

    # ── Strategy 2: wtype (wlroots virtual-keyboard protocol) ──
    try:
        res = subprocess.run(
            ['wtype', '-M', 'ctrl', '-k', 'v', '-m', 'ctrl'],
            check=False, capture_output=True, text=True
        )
        if res.returncode == 0:
            print("✅ Injected via wtype (Ctrl+V)")
            return
        else:
            # wtype may be installed but compositor doesn't support the protocol
            print(f"   wtype skipped: {res.stderr.strip()}")
    except FileNotFoundError:
        pass
    except Exception:
        pass

    # ── Strategy 3: xdotool (XWayland / X11 apps) ──
    try:
        res = subprocess.run(
            ['xdotool', 'key', 'ctrl+v'],
            check=False, capture_output=True, text=True
        )
        if res.returncode == 0:
            print("✅ Injected via xdotool (Ctrl+V)")
            return
    except FileNotFoundError:
        pass
    except Exception:
        pass

    # ── All paste methods failed ──
    if clipboard_ok:
        print("📋 Text copied to clipboard — paste manually with Ctrl+V")
    else:
        print("❌ Failed to inject text.")

if __name__ == "__main__":
    device_id = None
    if len(sys.argv) > 1 and sys.argv[1] == "--device" and len(sys.argv) > 2:
        device_id = int(sys.argv[2])
        print(f"🎤 Using explicitly selected microphone device ID: {device_id}")
    else:
        device_id = find_working_mic()

    if device_id is not None:
        sd.default.device = device_id
        
    vad = VADAudio()
    try:
        audio_file = vad.record_until_silence()
        if audio_file:
            text = transcribe_and_format(audio_file)
            inject_text(text)
            print("✅ Done!")
    except KeyboardInterrupt:
        print("\nExiting.")
