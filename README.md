# 🎙️ Wisprflow

> **Blazingly fast global dictation for Linux Wayland. Speak anywhere — your words appear instantly in any focused window.**

Wisprflow is a local-first, GPU-accelerated dictation engine that listens to your microphone, transcribes your speech with sub-second latency, cleans up fillers and stutters, and injects polished text directly into whatever window you're working in — browsers, terminals, IDEs, chat apps, everywhere.

---

## ✨ Features

- **🎯 Global dictation** — Works in **any** application. Trigger via a keyboard shortcut; text lands at your cursor. No app switching, no pasting manually.
- **⚡ GPU-accelerated transcription** — Uses Faster-Whisper (`small.en`) on NVIDIA GPUs via CTranslate2. ~500ms transcription on an RTX 4060.
- **🎛️ Silero VAD v5** — Production-grade voice activity detection via ONNX runtime. Context-aware stateful inference catches speech reliably and stops on silence.
- **🧹 Deterministic cleanup** — Regex-based filler/stutter removal that **never** changes your vocabulary, meaning, or tone. Strips "um", "you know", "like", repeated words, discourse markers — then capitalizes and punctuates. No LLM hallucination risk.
- **🫧 Floating HUD pill** — A sleek glassmorphism overlay at the top of your screen showing live state (Listening → Recording → Transcribing → Done) with dynamic text expansion.
- **🔒 Fully local** — All transcription runs on your GPU. No audio ever leaves your machine. The only network call is the initial model download.
- **🖥️ Cross-compositor** — Works on KDE Plasma, Sway, Hyprland, Niri, and any Wayland compositor. Multi-strategy text injection (ydotool → wtype → xdotool) with automatic fallback.

---

## 🧰 Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Voice Detection | [Silero VAD v5](https://github.com/snakers4/silero-vad) (ONNX) | Speech/silence classification with context buffer |
| Transcription | [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) (`small.en`) | CTranslate2-optimized Whisper on CUDA |
| Audio I/O | [sounddevice](https://python-sounddevice.readthedocs.io/) | Microphone capture via PortAudio |
| Inference runtime | [ONNX Runtime](https://onnxruntime.ai/) | Silero VAD model execution |
| GUI | [PyQt6](https://www.riverbankcomputing.com/software/pyqt/) | Frameless translucent HUD overlay |
| Text injection | `ydotool` + `wtype` + `xdotool` | Multi-strategy keystroke injection with auto-fallback |
| Arrays | NumPy, SciPy | Audio buffer manipulation and resampling |

---

## 🏗️ Pipeline

```
🎤 Mic (48 kHz)
   │
   ▼
🔇 Silero VAD ─────── speech prob > 0.3 ──────► 🟢 Start Recording
   │                                                  │
   │ <── silence > 0.8s ─────────────────────────────┘
   ▼
💾 WAV buffer (48 kHz mono)
   │
   ▼
🚀 Faster-Whisper (small.en, CUDA float16) ─── ~500ms on RTX 4060
   │
   ▼
🧹 Deterministic Cleanup ─── filler removal, stutter fix, capitalize, punctuate
   │
   ▼
📋 wl-copy → ⌨️ ydotool / wtype / xdotool (Ctrl+V with auto-fallback)
   │
   ▼
✨ Text appears in your focused window
```

---

## 📦 Prerequisites

### System packages (Arch / CachyOS)

```bash
sudo pacman -S python python-pip python-pyqt6 wl-clipboard wtype ydotool
```

After installing `ydotool`, enable the user service so it starts on login:

```bash
systemctl --user enable --now ydotool.service
```

### NVIDIA GPU (recommended)

CUDA libraries must be available. If you installed them via pip alongside `faster-whisper`, the app auto-loads them. Otherwise:

```bash
sudo pacman -S cuda cudnn
```

### Python environment

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **Note:** The first run downloads the Whisper model (~484 MB) into `models/`. Subsequent runs use the cached model.

---

## 🚀 Usage

### GUI Mode (recommended)

```bash
./venv/bin/python wisprflow_gui.py
```

A floating glass pill appears at the top-center of your screen showing live state.

### CLI / Headless Mode

```bash
./venv/bin/python wisprflow.py
```

Runs the full pipeline in your terminal — shows VAD probability bars and status messages.

### Select a specific microphone

```bash
./venv/bin/python wisprflow_gui.py --device 2
```

### Demo mode (UI animation, no recording)

```bash
./venv/bin/python wisprflow_gui.py --demo
```

---

## ⌨️ Global Shortcut Setup

Bind Wisprflow to a key so it works from any application.

### Niri (Wayland compositor)

Add to `~/.config/niri/config.kdl`:

```kdl
binds {
    Mod+D { spawn "/home/abdullah/Storage/Work/Dictate/run_wispr.sh"; }
}
```

### Sway / Hyprland

```ini
# Sway (~/.config/sway/config)
bindsym $mod+d exec /path/to/run_wispr.sh

# Hyprland (~/.config/hypr/hyprland.conf)
bind = $mainMod, D, exec, /path/to/run_wispr.sh
```

### How it works

1. Focus any window — VS Code, Chrome, terminal, Slack, Discord
2. Press **Super+D** (or your shortcut)
3. The HUD pill appears: `● Listening...`
4. Speak naturally — the dot turns green with waveform bars while recording
5. Stop speaking — after 0.8s of silence, transcription begins
6. The cleaned text appears briefly on the HUD, then the HUD hides
7. Your text is pasted at the cursor position 🎉

**Fallback:** If paste fails (no text field focused), the HUD shows "📋 Copied to clipboard" — just Ctrl+V manually.

---

## 📁 Project Structure

```
Dictate/
├── wisprflow_gui.py        # GUI entry point — PyQt6 HUD + pipeline
├── wisprflow.py            # CLI entry point — headless pipeline
├── run_wispr.sh            # Launcher script (sets env vars, bound to shortcut)
├── silero_vad.onnx         # Silero VAD v5 model (~2.3 MB)
├── requirements.txt        # Python dependencies
├── .env                    # Environment variables (Groq API key — unused)
├── models/                 # Whisper model cache (downloaded at first run)
├── tmp/                    # Temporary audio files
└── test_*.py               # Development test scripts (VAD, mic, resampling)
```

---

## ⚙️ Configuration

| Constant | Default | Purpose |
|---|---|---|
| `CAPTURE_RATE` | 48000 Hz | Microphone sample rate |
| Speech threshold | 0.3 | Silero VAD probability cutoff |
| Silence timeout | 0.8 s | Seconds of silence to stop recording |
| Whisper model | `small.en` | Faster-Whisper model size |
| Beam size | 5 | Transcription beam search width |
| Language | `en` | Hardcoded to English |

These are constants in `wisprflow.py` / `wisprflow_gui.py` — edit the source to tune them.

---

## 🔮 Roadmap / Ideas

- [ ] Continuous dictation mode (keep listening after each utterance)
- [ ] Multi-language support (configurable Whisper model)
- [ ] Optional LLM-powered cleanup (Groq API integration for smarter formatting)
- [ ] System tray icon for start/stop control
- [ ] X11 compatibility (`xclip` + `xdotool` fallback)
- [ ] Model size selection (tiny/small/medium for speed vs. accuracy tradeoff)
- [ ] Audio playback for proofing before injection

---

## 📄 License

MIT
