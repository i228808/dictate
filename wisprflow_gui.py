import os
import sys
import re
import time as time_module
import wave
import subprocess
import threading
import sounddevice as sd
import numpy as np
import onnxruntime
import ctypes
from dotenv import load_dotenv

from PyQt6.QtWidgets import QApplication, QWidget, QHBoxLayout, QLabel, QFrame
from PyQt6.QtCore import Qt, pyqtSignal, QObject
from PyQt6.QtGui import QFont, QFontMetrics

# Define self-contained project directories
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
TMP_DIR = os.path.join(PROJECT_DIR, "tmp")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

# Set HuggingFace cache directory inside local project folder
os.environ["HF_HOME"] = MODELS_DIR

# Load env variables
load_dotenv()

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

# Global model references
whisper_model = None

def get_whisper_model(bridge=None):
    global whisper_model
    if whisper_model is None:
        if bridge:
            bridge.update_signal.emit("Loading GPU Model...", "#3b82f6", "#3b82f6", "")
        print("⚡ Loading Faster-Whisper on NVIDIA RTX 4060 GPU...")
        
        model_path = os.path.join(MODELS_DIR, "faster-whisper-small.en")
        if not os.path.exists(model_path):
            model_path = "small.en"
            
        try:
            whisper_model = WhisperModel(model_path, device="cuda", compute_type="float16", download_root=MODELS_DIR)
            print("✅ Successfully loaded Faster-Whisper on CUDA GPU!")
        except Exception as e:
            print(f"⚠️ CUDA GPU acceleration failed ({e}). Falling back to CPU...")
            whisper_model = WhisperModel(model_path, device="cpu", compute_type="int8", download_root=MODELS_DIR)
    return whisper_model

# Audio settings
CAPTURE_RATE = 48000
VAD_RATE = 16000
CHUNK_SIZE_48K = 1536

class OnnxSileroVAD:
    """Official Silero VAD v5 ONNX implementation with context buffer."""
    def __init__(self, model_path="silero_vad.onnx"):
        if not os.path.isabs(model_path):
            model_path = os.path.join(PROJECT_DIR, model_path)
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

def find_working_mic():
    """Find a microphone device that actually captures audio signal.

    On KDE Plasma (and some other setups), PipeWire's 'default' device
    returns silence.  We test every input device for ~0.5 s and pick the
    one with the strongest peak signal.  Falls back to the OS default if
    no device produces a signal.
    """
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


def clean_transcript(text):
    """Deterministic transcript cleanup — filler removal, stutter fix, formatting.

    Principles (never violated):
      - NEVER change vocabulary, word choice, or meaning.
      - NEVER filter, censor, or soften profanity.
      - NEVER summarize or paraphrase.
      - ONLY remove filler sounds/phrases and repeated-word stutters.
      - Add basic capitalization + trailing punctuation.

    Based on linguistic disfluency taxonomy (filled-pause, repetition, discourse-
    marker filler) and the filler-word patterns from the whisrs crate.
    """
    if not text:
        return text

    # ── 1. Normalise whitespace ──────────────────────────────────────────
    text = re.sub(r'\s+', ' ', text).strip()

    # ── 2. Non-lexical filled pauses (um, uh, er, ah, mm, hmm, etc.) ────
    #    Variable-length vocalisations with optional trailing comma.
    #    Anchored with \b to avoid matching inside real words.
    text = re.sub(
        r'\b(um+|uh+|er+|erm+|ah+|eh+|em+|mm+|hmm+|mmm+)\b,?\s*',
        '', text, flags=re.IGNORECASE
    )

    # ── 3. Lexical filler phrases (whole-phrase, case-insensitive) ──────
    #    Ordered longest-first so "you know" matches before "you".
    #    Each allows an optional trailing comma.
    FILLER_PHRASES = [
        (r"\byou\s+know\b",             r''),   # "you know"
        (r"\by'?\s*know\b",             r''),   # "y'know", "yknow"
        (r"\bi\s+mean\b",               r''),   # "I mean"
        (r"\bsort\s+of\b",              r''),   # "sort of"
        (r"\bsorta\b",                  r''),   # "sorta"
        (r"\bkind\s+of\b",              r''),   # "kind of"
        (r"\bkinda\b",                  r''),   # "kinda"
        (r"\bbasically\b",              r''),   # "basically"
        (r"\bactually\b",               r''),   # "actually"
        (r"\bliterally\b",              r''),   # "literally"
        (r"\banyways?\b",               r''),   # "anyway", "anyways"
        (r"\bi\s+guess\b",              r''),   # "I guess"
        (r"\bi\s+suppose\b",            r''),   # "I suppose"
        (r"\byou\s+see\b",              r''),   # "you see"
        (r"\byou\s+know\s+what\s+i\s+mean\b", r''),  # "you know what I mean"
    ]
    for pattern, replacement in FILLER_PHRASES:
        text = re.sub(pattern + r',?\s*', replacement, text, flags=re.IGNORECASE)

    # ── 4. "like" as filler (requires a comma — verb "like" has none) ──
    #    "I like pizza"         → KEPT    (verb, no comma)
    #    "It was, like, fun"    → REMOVED (filler, commas are part of it)
    #    Replace with a space — the commas came with the filler.
    text = re.sub(r',\s*\blike\b\s*,?\s*', ' ', text, flags=re.IGNORECASE)

    # ── 5. Leading discourse-marker fillers ─────────────────────────────
    #    "Well, I think..."     → "I think..."
    #    "So anyway, the..."    → "The..."
    #    "Okay, let's..."       → "Let's..."
    #    "Right, so the..."     → "The..."
    #    Chains like "So, I mean, well, the project" → "The project"
    LEADING_FILLER = r'(?:well|so|okay|ok|like|just|right|now|anyway|anyways|i\s+mean)\b'
    text = re.sub(
        r'(?:^|(?<=[.!?]\s))(?:\s*' + LEADING_FILLER + r'[,.!?\s]*)+',
        lambda m: m.group(0)[0] if m.group(0) and m.group(0)[0] in '.!?' else '',
        text,
        flags=re.IGNORECASE
    )

    # ── 6. Trailing tag-filler before end punctuation ───────────────────
    #    "that's fine, right." → "that's fine."
    #    "let me know, you know." → "let me know."
    TRAILING_TAG = r'(?:right|okay|ok|you\s+know|i\s+guess|i\s+suppose|huh|eh)'
    text = re.sub(
        r'\s*[,.\s]+\s*' + TRAILING_TAG + r'\b\s*([.!?]|$)',
        lambda m: m.group(1) if m.group(1) in '.!?' else '.',
        text, flags=re.IGNORECASE
    )

    # ── 7. Stutter / repetition removal ─────────────────────────────────
    #    "I I I went"        → "I went"
    #    "the the dog"       → "the dog"
    #    "it was was great"  → "it was great"
    #    Case-insensitive; handles up to 5 consecutive repeats.
    #    Done iteratively (non-regex) for reliability.
    words = text.split()
    if len(words) > 1:
        cleaned = [words[0]]
        for w in words[1:]:
            if w.lower() != cleaned[-1].lower():
                cleaned.append(w)
        text = ' '.join(cleaned)

    # ── 8. Final cleanup ────────────────────────────────────────────────
    text = re.sub(r'\s+', ' ', text).strip()                    # collapse whitespace
    text = re.sub(r'\s([.,!?;:])', r'\1', text)                 # fix spacing before punct
    text = re.sub(r',\s*,', ',', text)                          # collapse ", ," → ","
    text = re.sub(r'([.,!?;:])\1+', r'\1', text)                # dedupe punctuation
    text = re.sub(r'\s+', ' ', text).strip()                    # whitespace again
    text = re.sub(r'^\s*[,.;:!?]+\s*', '', text)                # strip leading punct
    text = re.sub(r'\s*[,.;:!?]+\s*$', '', text)                # strip trailing punct
    text = text.strip()

    if not text:
        return text

    # Capitalise first letter
    text = text[0].upper() + text[1:]

    # Ensure ending punctuation (period if none)
    if text[-1] not in '.!?':
        text += '.'

    return text

class HUDBridge(QObject):
    update_signal = pyqtSignal(str, str, str, str)  # text, color, dot_color, wave_text
    hide_signal = pyqtSignal()
    close_signal = pyqtSignal()

class WisprHUDPyQt(QWidget):
    """Dynamic Resizing Translucent Glass Capsule HUD Pill."""
    def __init__(self, bridge):
        super().__init__()
        self.bridge = bridge
        self.bridge.update_signal.connect(self._on_update)
        self.bridge.hide_signal.connect(self.hide)
        self.bridge.close_signal.connect(self.close)

        self.setObjectName("wisprflow")
        self.setWindowTitle("Wisprflow HUD")

        # Frameless, Always-On-Top, Transparent Window
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        
        self.default_w, self.default_h = 280, 42
        self.setFixedSize(self.default_w, self.default_h)
        
        screen = QApplication.primaryScreen().geometry()
        x = (screen.width() - self.default_w) // 2
        y = 35
        self.move(x, y)
        
        # Outer Layout
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Liquid Glass Capsule Frame
        self.pill_frame = QFrame(self)
        self.pill_frame.setStyleSheet("""
            QFrame {
                background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, 
                    stop:0 rgba(24, 24, 30, 0.85), 
                    stop:1 rgba(12, 12, 16, 0.90));
                border: 1px solid rgba(255, 255, 255, 0.18);
                border-radius: 21px;
            }
        """)
        
        self.inner_layout = QHBoxLayout(self.pill_frame)
        self.inner_layout.setContentsMargins(14, 0, 14, 0)
        self.inner_layout.setSpacing(8)
        
        # Status Dot
        self.dot_label = QLabel("●", self.pill_frame)
        self.dot_label.setFont(QFont("sans-serif", 10, QFont.Weight.Bold))
        self.dot_label.setStyleSheet("color: #06b6d4; background: transparent; border: none;")
        self.inner_layout.addWidget(self.dot_label)
        
        # Status Text (Text label wraps dynamically if long)
        self.text_label = QLabel("Listening...", self.pill_frame)
        self.text_label.setFont(QFont("sans-serif", 10, QFont.Weight.DemiBold))
        self.text_label.setWordWrap(True)
        self.text_label.setStyleSheet("color: #f4f4f5; background: transparent; border: none;")
        self.inner_layout.addWidget(self.text_label, 1)
        
        # Micro Audio Waveform Visualizer
        self.wave_label = QLabel("", self.pill_frame)
        self.wave_label.setFont(QFont("sans-serif", 9, QFont.Weight.Bold))
        self.wave_label.setStyleSheet("color: #10b981; background: transparent; border: none;")
        self.inner_layout.addWidget(self.wave_label)
        
        layout.addWidget(self.pill_frame)

    def closeEvent(self, event):
        """Ensure the QApplication exits when the HUD is closed.

        Qt.Tool windows are excluded from quitOnLastWindowClosed, so
        app.exec() never returns unless we explicitly quit here.
        """
        QApplication.instance().quit()
        super().closeEvent(event)

    def _on_update(self, text, color, dot_color, wave_text):
        # Calculate dynamic pill width and height to fit full transcribed text
        font_metrics = QFontMetrics(self.text_label.font())
        text_w = font_metrics.horizontalAdvance(text)
        
        screen_w = QApplication.primaryScreen().geometry().width()
        max_w = min(750, int(screen_w * 0.6))
        
        # Dynamically expand width up to max_w
        pill_w = max(self.default_w, min(max_w, text_w + 90))
        
        # If text wraps into multiple lines, expand height
        lines_needed = max(1, (text_w // (pill_w - 70)) + 1) if text_w > (pill_w - 70) else 1
        pill_h = 42 if lines_needed <= 1 else min(120, 36 + (lines_needed * 20))
        
        x = (screen_w - pill_w) // 2
        self.setFixedSize(pill_w, pill_h)
        self.move(x, 35)
        
        self.text_label.setText(text)
        self.text_label.setStyleSheet(f"color: {color}; background: transparent; border: none;")
        self.dot_label.setStyleSheet(f"color: {dot_color}; background: transparent; border: none;")
        self.wave_label.setText(wave_text)
        self.wave_label.setStyleSheet(f"color: {dot_color}; background: transparent; border: none;")

class VADAudio:
    def __init__(self, bridge):
        self.bridge = bridge
        vad_file = os.path.join(PROJECT_DIR, "silero_vad.onnx")
        if not os.path.exists(vad_file):
            print("❌ silero_vad.onnx not found.")
            sys.exit(1)
            
        self.vad = OnnxSileroVAD(vad_file)
        self.recording = False
        self.audio_data = []
        self.silence_start_time = None
        
    def callback(self, indata, frames, callback_time, status):
        audio_chunk_48k = np.squeeze(indata).astype(np.float32)
        audio_chunk_16k = audio_chunk_48k[::3]
        
        prob = self.vad(audio_chunk_16k)
        vol = np.linalg.norm(audio_chunk_16k) * 10
        is_speech = prob > 0.3
            
        if is_speech:
            if not self.recording:
                self.recording = True
                self.audio_data = []
            
            num_bars = min(5, max(1, int(vol * 0.8)))
            wave_str = "▂▃▅▇█"[:num_bars]
            self.bridge.update_signal.emit("Recording...", "#10b981", "#10b981", wave_str)
            self.silence_start_time = None
        else:
            if self.recording:
                if self.silence_start_time is None:
                    self.silence_start_time = time_module.time()
                elif time_module.time() - self.silence_start_time > 0.8: # 0.8s silence
                    self.recording = False
                    raise sd.CallbackStop()
                
        if self.recording:
            self.audio_data.append(audio_chunk_48k)

    def record_until_silence(self):
        self.bridge.update_signal.emit("Listening...", "#06b6d4", "#06b6d4", "")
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
        temp_path = os.path.join(TMP_DIR, "wisprflow_audio.wav")
        audio_int16 = (audio_np * 32767).astype(np.int16)
        
        with wave.open(temp_path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(CAPTURE_RATE)
            wf.writeframes(audio_int16.tobytes())
            
        return temp_path

def run_pipeline(bridge):
    model = get_whisper_model(bridge)

    vad = VADAudio(bridge)
    audio_file = vad.record_until_silence()
    if not audio_file:
        time_module.sleep(0.5)
        bridge.close_signal.emit()
        return

    bridge.update_signal.emit("Transcribing (GPU)...", "#3b82f6", "#3b82f6", "")
    start_time = time_module.time()
    
    segments, info = model.transcribe(audio_file, beam_size=5, language="en")
    raw_transcript = " ".join([segment.text for segment in segments]).strip()
    
    elapsed = (time_module.time() - start_time) * 1000
    print(f"📝 Raw Transcript ({elapsed:.0f}ms): {raw_transcript}")
    
    if not raw_transcript:
        bridge.update_signal.emit("No speech detected", "#f43f5e", "#f43f5e", "")
        time_module.sleep(1.5)
        bridge.close_signal.emit()
        return
        
    final_text = clean_transcript(raw_transcript)

    # Display final formatted message briefly so user can review it
    bridge.update_signal.emit(f"✓ {final_text}", "#34d399", "#34d399", "")
    time_module.sleep(1.0)

    # Hide HUD so the Wayland compositor refocuses the previously-active
    # application window. Without this, wtype pastes into the HUD itself.
    bridge.hide_signal.emit()
    time_module.sleep(0.4)

    # ── Multi-strategy text injection ──────────────────────────────────
    # Copy to clipboard (always succeeds as fallback)
    clipboard_ok = False
    try:
        subprocess.run(['wl-copy', '-p'], input=final_text.encode('utf-8'), check=False)
        subprocess.run(['wl-copy'], input=final_text.encode('utf-8'), check=True)
        clipboard_ok = True
    except Exception as e:
        print(f"❌ Clipboard copy error: {e}")

    time_module.sleep(0.1)
    pasted = False

    # Strategy 1: ydotool (Linux uinput — KDE, GNOME, wlroots, X11)
    try:
        res = subprocess.run(
            ['ydotool', 'key', '29:1', '47:1', '47:0', '29:0'],
            check=False, capture_output=True
        )
        if res.returncode == 0:
            pasted = True
            print("✅ Injected via ydotool")
    except FileNotFoundError:
        pass
    except Exception:
        pass

    # Strategy 2: wtype (wlroots compositors)
    if not pasted:
        try:
            res = subprocess.run(['wtype', '-M', 'ctrl', '-k', 'v', '-m', 'ctrl'], check=False)
            if res.returncode == 0:
                pasted = True
                print("✅ Injected via wtype")
        except FileNotFoundError:
            pass
        except Exception:
            pass

    # Strategy 3: xdotool (XWayland / X11 fallback)
    if not pasted:
        try:
            res = subprocess.run(['xdotool', 'key', 'ctrl+v'], check=False)
            if res.returncode == 0:
                pasted = True
                print("✅ Injected via xdotool")
        except FileNotFoundError:
            pass
        except Exception:
            pass

    if not pasted:
        bridge.update_signal.emit("📋 Copied to clipboard — Ctrl+V to paste", "#fbbf24", "#fbbf24", "")
        time_module.sleep(2.0)

    bridge.close_signal.emit()

def run_demo_pipeline(bridge):
    time_module.sleep(0.5)
    bridge.update_signal.emit("Listening...", "#06b6d4", "#06b6d4", "")
    time_module.sleep(1.0)
    
    for bars in [" ▂", " ▂ ▃", " ▂ ▃ ▅", " ▂ ▃ ▅ ▇", " ▂ ▃ ▅"]:
        bridge.update_signal.emit("Recording...", "#10b981", "#10b981", bars)
        time_module.sleep(0.3)
        
    time_module.sleep(0.5)
    bridge.update_signal.emit("Transcribing (GPU)...", "#3b82f6", "#3b82f6", "")
    time_module.sleep(1.0)
    
    bridge.update_signal.emit("Formatting with LLM...", "#c084fc", "#c084fc", "")
    time_module.sleep(1.0)
    
    # Demonstrate dynamic expansion showing a long transcribed message
    demo_msg = "✓ Wisprflow HUD now dynamically expands to display your full transcribed message!"
    bridge.update_signal.emit(demo_msg, "#34d399", "#34d399", "")
    time_module.sleep(3.5)
    bridge.close_signal.emit()

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--device" and len(sys.argv) > 2:
        device_id = int(sys.argv[2])
        print(f"🎤 Using explicitly selected microphone device ID: {device_id}")
        sd.default.device = device_id
    else:
        device_id = find_working_mic()
        if device_id is not None:
            sd.default.device = device_id
        
    app = QApplication(sys.argv)
    bridge = HUDBridge()
    window = WisprHUDPyQt(bridge)
    window.show()
    
    is_demo = "--demo" in sys.argv
    target_fn = run_demo_pipeline if is_demo else run_pipeline
    
    worker = threading.Thread(target=target_fn, args=(bridge,), daemon=True)
    worker.start()
    
    sys.exit(app.exec())
