<div align="center">

# 🎹 SongscriptionDL

### Local GPU Piano Transcription Engine & Songscription Score Downloader

Turn any **YouTube, Spotify, SoundCloud, TikTok, Instagram, Bandcamp, or local audio file** into clean, playable **MuseScore 4 / MusicXML 4.0** grand-staff sheet music and **1:1 expressive MIDI** — running locally on your GPU, or through Songscription Cloud with automatic full-song chunking & stitching.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/Local%20Engine-PyTorch%20CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)](#local-gpu-piano-engine-setup)
[![MuseScore 4](https://img.shields.io/badge/MuseScore-Studio%204%20Ready-1A70B8)](https://musescore.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-555555)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)

</div>

---

## ✨ Highlights

- **Local GPU Pro Piano Engine (100% offline transcription)**
  - **6-Stem Source Separation (`BS-RoFormer-SW-Fixed`)** — separates Bass, Drums, Vocals, Guitar, Other, and Piano. Automatically detects solo piano (keeps pristine original audio) vs. full mixes (isolates clean piano + applies cross-stem anti-bleed filtering).
  - **3-Model Consensus Piano Ensemble** — fuses **Transkun V2** (44.1 kHz Transformer + Neural Semi-CRF), **ByteDance High-Res CRNN** (100 fps frame/pedal curves), and **Sony hFT-Transformer** (62.5 fps hierarchical verifier). Cross-verifies notes across architectures, drops single-model typos & sub-bass hallucinations, and extends true acoustic note offsets.
  - **Meter-Aware Beat & Downbeat Tracking (`Beat This!` 50 fps + Joint Viterbi DP)** — tracks `(frame, beat_in_bar)` jointly with asymmetric rubato penalties so ritardandos, cadences, and fermatas never insert phantom beats or shift downstream barlines.
  - **Biomechanical Grand-Staff Engraving (`PM2S` + `pianoscore.py`)** — neural LH/RH hand separation with register-coherence guards, sympathetic sustain-pedal bass re-trigger cleanup, max 5-finger playability enforcement, Viterbi per-beat rhythmic quantization, smooth Gaussian beat-level tempo ramps (`rit.` / `accel.` + smooth playback `<sound tempo>`), smart `8va`/`8vb` octave shifts, dynamic LH clef switching, explicit beaming, and courtesy accidentals.
- **Songscription Cloud Mode & Existing Score Downloader**
  - Paste any **YouTube, Instagram, TikTok**, or **`songscription.ai/scores/...`** link.
  - **Tier-aware dynamic chunking** — reads your active Songscription limit (`/v1/me/transcription-limits`) and splits long tracks into overlapping segments automatically.
  - **Seamless overlap-aligned stitching** — aligns adjacent chunks via onset cross-correlation, merges cross-seam sustained notes, and joins notation cleanly on barlines.
- **Up to 8 Export Formats** — `MusicXML 4.0`, `MSCZ`, `MSCX`, `1:1 Performance MIDI`, `Beat-Quantized Score MIDI`, `Piano MP3`, `Isolated Piano Stem MP3`, and `Original MP3`.
- **100% Local Web UI** — single-page app served at `http://127.0.0.1:8757` with live progress, instrument detection badges, transcription settings, and one-click MuseScore 4 export.

---

## 🧠 Architecture

```mermaid
flowchart LR
    IN["URL or Audio File<br/>(YouTube, Spotify, TikTok,<br/>SoundCloud, MP3/WAV/FLAC)"] --> MODE{"Engine Mode"}

    MODE -->|"Local GPU Engine"| SEP["BS-RoFormer SW<br/>6-Stem Separation &<br/>Solo Piano Detector"]
    SEP --> ENS["3-Model Ensemble<br/>Transkun V2 + ByteDance<br/>+ Sony hFT-Transformer"]
    ENS --> BEAT["Beat This! 50fps +<br/>Joint Meter-Aware<br/>Viterbi DP"]
    BEAT --> ENG["PM2S + pianoscore.py<br/>Biomechanical Engraving &<br/>Smooth Tempo Map"]
    ENG --> OUT["MusicXML 4.0 · MSCZ · MSCX<br/>Perf MIDI · Score MIDI · MP3"]

    MODE -->|"Songscription Cloud"| CHUNK["Tier-Aware Planner<br/>& Overlapping Chunks"]
    CHUNK --> STITCH["Onset-Aligned MIDI &<br/>Bar-Aligned ScoreModel<br/>Stitcher"]
    STITCH --> OUT
```

---

## 📦 Export Formats

| Format | Extension | Local GPU Engine | Cloud / Score Mode | Best For |
| --- | --- | :---: | :---: | --- |
| **MuseScore 4** | `.mscz` | ✅ | ✅ | Opening, editing & printing in MuseScore Studio 4 |
| **MuseScore XML** | `.mscx` | ✅ | ✅ | Direct XML editing in MuseScore Studio 4 |
| **MusicXML 4.0** | `.musicxml` | ✅ | ✅ | MuseScore, Dorico, Sibelius, Finale |
| **Performance MIDI** | `.mid` | ✅ | ✅ | 1:1 expressive timing + sustain pedal (DAWs, VSTs, Synthesia) |
| **Score MIDI** | `.mid` | ✅ | — | Beat-quantized RH/LH tracks on a smooth tempo map |
| **Piano MP3** | `.mp3` | ✅ | ✅ | SoundFont (MuseScore CLI) or built-in additive piano render |
| **Piano Stem MP3** | `.mp3` | ✅ | — | Isolated piano audio extracted by BS-RoFormer SW (multi-instrument mixes) |
| **Original MP3** | `.mp3` | ✅ | ✅ | Full-length original audio track |

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Xa3ro5/SongscriptionDL.git
cd SongscriptionDL
```

### 2. Run the web app

**Windows** — double-click `Start.bat` or run:

```bat
cd app
python server.py
```

**macOS / Linux:**

```bash
chmod +x start.sh
./start.sh
```

Open **[http://127.0.0.1:8757](http://127.0.0.1:8757)** in your browser.

> **Zero required dependencies for Cloud Mode & Score Downloading:** Python 3.10+ standard library handles Songscription transcription, chunking, stitching, MIDI, MusicXML, MSCZ, MSCX, and Original MP3 out of the box. Install `pip install -r requirements.txt` (`numpy`, `lameenc`) if you want built-in Piano MP3 synthesis without MuseScore 4.

---

## ⚡ Local GPU Piano Engine Setup

The Local Pro Piano Engine runs inside an isolated virtual environment at `app/.engine/` so the core server stays dependency-free.

1. **Create the engine virtual environment** (Python 3.10–3.12 recommended):
   ```bash
   python -m venv app/.engine
   ```
2. **Install PyTorch (with CUDA for NVIDIA GPUs) & audio/transcription stack:**
   ```bash
   # Windows: app\.engine\Scripts\pip install ...
   # macOS/Linux: app/.engine/bin/pip install ...
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
   pip install transkun piano-transcription-inference beat-this pm2s yt-dlp soundfile soxr pretty_midi rotary-embedding-torch einops scipy numpy
   ```
3. **Model checkpoints** are stored in `app/.models/` (git-ignored):
   - `app/.models/bytedance/note_F1=0.9677_pedal_F1=0.9186.pth` (ByteDance High-Res)
   - `app/.models/hft/checkpoint/MAESTRO-V3/model_016_003.pkl` (Sony hFT-Transformer)
   - `app/.models/roformer/` (BS-RoFormer SW 6-stem checkpoint, auto-downloaded on first multi-instrument run)
   - `Transkun V2`, `Beat This!`, and `PM2S` download their pretrained weights automatically.
4. **Install [MuseScore Studio 4](https://musescore.org/)** *(recommended)* — auto-detected at startup for native `.mscz` / `.mscx` engraving and SoundFont MP3 rendering.

When `app/server.py` starts, it automatically detects both the local engine and MuseScore 4:

```text
SongscriptionDL running:  http://127.0.0.1:8757
  MP3 engine: OK
  MuseScore CLI: C:\Program Files\MuseScore 4\bin\MuseScore4.exe
  Local GPU Engine: NVIDIA GeForce RTX ... (CUDA)
```

---

## 📖 Usage

### Local GPU Transcription (Links or Audio Files)
1. Paste any **YouTube, Spotify, SoundCloud, TikTok, Instagram, or Bandcamp** URL — or click **Upload Audio** (`MP3`, `WAV`, `FLAC`, `M4A`, `OGG`, `MP4`).
2. Pick **Local Pro Piano Engine** (with optional quality/stem mode, time signature, or key signature overrides).
3. Watch live stage progress (`acquiring` → `separating` → `transcribing 3-model ensemble` → `tracking beats` → `engraving`).
4. Download any format (`MSCZ`, `MusicXML`, `Performance MIDI`, `Score MIDI`, `Piano MP3`, `Piano Stem`, `Original MP3`).

### Songscription Cloud Mode & Existing Scores
1. Paste a `songscription.ai/scores/<uuid>` link to download an existing score immediately, or paste a YouTube / Instagram / TikTok link to run tier-aware chunked cloud transcription with automatic stitching.
2. *(Optional)* Click **Sign in to Songscription** (Google/Apple OAuth, Email & Password, Email OTP, or Browser Cookie `sb-idyyvscbgssdnwfqaufc-auth-token`) for private scores and larger per-chunk limits. Session tokens are stored locally in `app/session.json` (git-ignored).

---

## 🧩 Project Structure

```text
SongscriptionDL/
├── Start.bat                   # Windows one-click launcher
├── start.sh                    # macOS / Linux launcher
├── requirements.txt            # Optional MP3 synth dependencies (numpy, lameenc)
├── LICENSE                     # MIT License
├── README.md
└── app/
    ├── server.py               # Local HTTP server (127.0.0.1:8757), API & MuseScore CLI bridge
    ├── index.html              # Single-page web UI (Local GPU Engine, Cloud Mode, auth, progress)
    ├── local_engine.py         # Stdlib bridge & LocalJobManager for the local GPU piano engine
    ├── pianoscore.py           # Grand-staff engraver: smooth tempo map, Viterbi rhythm, biomech playability, MusicXML 4.0
    ├── engine/
    │   ├── piano_engine.py     # yt-dlp/Spotify fetcher, BS-RoFormer 6-stem, anti-bleed filter & pipeline runner
    │   ├── ensemble.py         # 3-model ensemble (Transkun V2 + ByteDance + Sony hFT) & meter-aware Beat This! DP
    │   ├── bs_roformer.py      # BS-RoFormer SW neural architecture
    │   ├── attend.py           # Attention backend for BS-RoFormer
    │   └── hft/                # Sony hFT-Transformer model & inference code
    ├── sgauth.py               # Songscription Supabase auth manager (anonymous, OAuth, password, OTP, cookie)
    ├── transcribe_job.py       # Songscription v1 API client & chunked cloud JobManager
    ├── stitch.py               # Dynamic segment planner, onset-aligned MIDI stitcher & ScoreModel stitcher
    ├── inscript_convert.py     # Songscription inscript/26 JSON -> MusicXML 4.0 & MuseScore MSCX/MSCZ
    ├── pianosynth.py           # Pure-Python MIDI parser + additive piano synthesizer -> MP3
    ├── test_pianoscore.py      # Regression tests for engraving, smooth tempo, pedal cleanup & MuseScore CLI
    ├── test_stitch.py          # Regression tests for chunk planning, drift alignment & stitching
    └── test_tie.py             # Regression tests for ties, ornaments, grand staff & MSCZ wrapping
```

---

## 🧪 Running Tests

```bash
python app/test_pianoscore.py
python app/test_stitch.py
python app/test_tie.py
```

---

## ❓ Troubleshooting

- **MuseScore CLI not found:** Install [MuseScore Studio 4](https://musescore.org/) in the default path (`C:\Program Files\MuseScore 4\bin\MuseScore4.exe` on Windows, or `mscore`/`MuseScore4` in `PATH` on macOS/Linux). Without MuseScore, the built-in converter and `pianosynth.py` handle exports automatically.
- **Port `8757` already in use:** Change `HOST, PORT = "127.0.0.1", 8757` in `app/server.py` and restart.
- **OAuth redirects to `songscription.ai` instead of `127.0.0.1`:** Use the **Browser Cookie** tab in the Sign-In modal and paste the `sb-idyyvscbgssdnwfqaufc-auth-token` cookie value.
- **Reset login session:** Click **Sign out** in the UI or delete `app/session.json`.

---

## 🔒 Privacy & Disclaimer

- **100% Local:** The web UI and Local GPU Piano Engine run entirely on your machine (`127.0.0.1`). Personal session cookies (`app/session.json`), local model weights (`app/.models/`), and job caches (`app/.engine_jobs/`) are git-ignored and never uploaded.
- **Disclaimer:** Independent, unofficial tool for personal and educational use. Not affiliated with or endorsed by Songscription. Please respect copyright laws and platform Terms of Service.
