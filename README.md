<div align="center">

# 🎧 Songscription Downloader

**Local web app to download Songscription scores as MIDI, MSCZ, MSCX, MusicXML 4.0, Piano MP3, and Original MP3 — optimized for MuseScore Studio 4.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)](#installation)
[![MuseScore 4](https://img.shields.io/badge/MuseScore-Studio%204%20Ready-1A70B8)](https://musescore.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## ✨ Features

- **6 export formats** from a single Songscription score link:
  - 🎵 **Original MP3** — full-length original audio recording directly from the score source
  - 🎹 **MIDI (`.mid`)** — exact raw `transcription.mid` from Songscription, byte-for-byte
  - 🎼 **MSCZ (`.mscz`)** — compressed MuseScore Studio 4 score (grand staff, voices, ties, fingerings, ornaments, dynamics)
  - 📝 **MSCX (`.mscx`)** — uncompressed MuseScore XML score for direct editing
  - 🔊 **Piano MP3** — piano playback render of the transcription (MuseScore SoundFont or built-in additive piano synth)
  - 📄 **MusicXML 4.0 (`.musicxml`)** — universal sheet music exchange format for MuseScore, Sibelius, Finale, and Dorico
- **Zero required dependencies** for MIDI, MusicXML, MSCZ, MSCX, and Original MP3 (Python standard library only).
- **MuseScore Studio 4 auto-detection** — if MuseScore 3/4 is installed, it automatically upgrades `.mscz`/`.mscx` export and SoundFont MP3 rendering; otherwise, the built-in converter and synthesizer handle everything seamlessly.
- **Anonymous & Signed-In modes** — works out of the box for public/shared links, or sign in with your Songscription account (Google/Apple OAuth, Email & Password, Email OTP, or Browser Cookie) to access private and full-length scores.
- **100% local & private** — runs on `127.0.0.1:8757` and communicates only with `www.songscription.ai` and Songscription's Supabase auth/storage endpoints.

---

## 📦 Export Formats Overview

| Format | Extension | Source / Engine | Best For |
| --- | --- | --- | --- |
| **Original MP3** | `.mp3` | Direct stream from Songscription storage | Full-length original audio track |
| **MIDI** | `.mid` | Original Songscription `transcription.mid` | DAWs, Synthesia, VST pianos |
| **MSCZ** | `.mscz` | MuseScore CLI (if installed) or built-in writer | Opening & printing in MuseScore Studio 4 |
| **MSCX** | `.mscx` | MuseScore CLI (if installed) or built-in writer | Direct XML editing in MuseScore Studio 4 |
| **Piano MP3** | `.mp3` | MuseScore SoundFont render or built-in `numpy` + `lameenc` synth | Listening to the transcribed piano part |
| **MusicXML** | `.musicxml` | Built-in `inscript/26` → MusicXML 4.0 converter | Sibelius, Finale, Dorico, MuseScore |

---

## 🛠 Requirements

- **Python 3.10 or newer** — [Download Python](https://www.python.org/downloads/) *(Windows users: check **"Add python.exe to PATH"** during installation)*
- **Optional (recommended for Piano MP3 without MuseScore):**
  - `numpy >= 1.24` and `lameenc >= 1.6` (`pip install -r requirements.txt`)
- **Optional (recommended for best `.mscz` / `.mscx` / Piano MP3 quality):**
  - [MuseScore Studio 4](https://musescore.org/) (or MuseScore 3) installed on your system

---

## 🚀 Installation

### 1. Download the repository

Clone with Git:

```bash
git clone https://github.com/Xa3ro5/SongscriptionDL.git
cd SongscriptionDL
```

Or click **Code → Download ZIP** on GitHub and extract the archive.

### 2. Install optional MP3 dependencies *(optional)*

If you do not have MuseScore installed and want the built-in **Piano MP3** synthesizer:

```bash
pip install -r requirements.txt
```

> **Note:** MIDI, MusicXML, MSCZ, MSCX, and Original MP3 work without installing any pip packages.

---

## ▶️ Running the App

### Windows

Double-click **`Start.bat`**, or run in Command Prompt / PowerShell:

```bat
cd app
python server.py
```

### macOS / Linux

```bash
chmod +x start.sh
./start.sh
```

Or manually:

```bash
cd app
python3 server.py
```

When the server starts, you will see:

```text
SongscriptionDL running:  http://127.0.0.1:8757
  MP3 engine: OK
  MuseScore CLI: C:\Program Files\MuseScore 4\bin\MuseScore4.exe
```

Open **[http://127.0.0.1:8757](http://127.0.0.1:8757)** in your browser.

---

## 📖 Step-by-Step Tutorial

### Downloading a public / shared score

1. Open a score on [songscription.ai](https://www.songscription.ai/) and copy its URL from the browser address bar. It looks like:
   ```text
   https://www.songscription.ai/scores/xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
   ```
2. Open **[http://127.0.0.1:8757](http://127.0.0.1:8757)** in your browser.
3. Paste the score link into the input field and click **Load score** (or press `Enter`).
4. Once loaded, the app shows the score title, measure count, and duration.
5. Click any of the 6 format cards (**Original MP3**, **MIDI**, **MSCZ**, **MSCX**, **Piano MP3**, **MusicXML**) to download the file immediately.

### Signing in for private or full-length scores

By default, the app runs in **Anonymous mode**, which works for any public/shared score link.

If you want to download **your private scores** or **full-length (>30s) transcriptions** from your Songscription account:

1. Click **Sign in to Songscription** in the top card.
2. Choose one of the 4 supported sign-in methods:
   - **Sign in with Google / Apple** — opens the standard OAuth popup.
   - **Email & Password** — signs in directly via Songscription's Supabase Auth.
   - **Email Code (OTP)** — for passwordless accounts; requests a 6-digit login code to your email.
   - **Browser Cookie *(recommended fallback)*** — if OAuth redirects to `songscription.ai` instead of back to `127.0.0.1`:
     1. Log in to [www.songscription.ai](https://www.songscription.ai/) in your browser.
     2. Open DevTools (`F12`) → **Application** (Chrome/Edge) or **Storage** (Firefox) → **Cookies** → `https://www.songscription.ai`.
     3. Find the cookie named `sb-idyyvscbgssdnwfqaufc-auth-token` and copy its **Value** (starts with `base64-...`).
     4. Paste it into the **Browser Cookie** tab in Songscription Downloader and click **Save session**.

Your session is stored locally in `app/session.json` (git-ignored) and refreshed automatically. Click **Sign out** at any time to delete `app/session.json` and return to anonymous mode.

---

## 🎼 MuseScore Studio 4 Integration

When MuseScore is installed, the server automatically detects it at startup:

- **Windows:** `C:\Program Files\MuseScore 4\bin\MuseScore4.exe` (or `.cmd` / MuseScore 3)
- **macOS / Linux:** `MuseScore4`, `mscore4`, `musescore4`, `mscore`, or `musescore` in your `PATH`

With MuseScore CLI available:
- **MSCZ / MSCX** files are converted natively via MuseScore CLI from the rebuilt MusicXML 4.0 score.
- **Piano MP3** is rendered using MuseScore's built-in SoundFont for much higher audio quality.

Without MuseScore installed:
- **MSCZ / MSCX** are generated directly by the built-in `inscript_convert.py` writer (grand staff, voices, cross-bar ties, fingerings, ornaments, articulations, slurs, hairpins, pedal, 8va, grace notes, accidentals, and clef changes).
- **Piano MP3** falls back to the built-in `pianosynth.py` additive piano synthesizer (`numpy` + `lameenc`).

---

## 🧩 How It Works & Project Structure

Songscription's web viewer fetches score assets through `/api/transcription/<uuid>/score-variants` and `/api/score/<token>` using a Supabase session cookie. This app replicates that exact flow locally:

```text
SongscriptionDL/
├── Start.bat               # Windows one-click launcher
├── start.sh                # macOS / Linux launcher
├── requirements.txt        # Optional MP3 synth dependencies (numpy, lameenc)
├── LICENSE                 # MIT License
├── README.md
└── app/
    ├── server.py           # Local HTTP server (127.0.0.1:8757), API & MuseScore CLI bridge
    ├── index.html          # Single-page web UI (dark theme, auth panel, format cards)
    ├── sgauth.py           # Supabase session manager (anonymous, OAuth PKCE, password, OTP, cookie)
    ├── inscript_convert.py # Songscription inscript/26 JSON -> MusicXML 4.0 & MuseScore MSCX/MSCZ
    ├── pianosynth.py       # Pure-Python MIDI parser + additive piano synthesizer -> MP3
    └── test_tie.py         # Regression test suite for notation & tie conversion
```

### Running Tests

```bash
python app/test_tie.py
```

Expected output:

```text
musicxml ties: ['start', 'stop'] tied: ['start', 'stop'] | xml well-formed OK
mscx spanners: [('next', '1/4'), ('prev', '-1/4')] | mscx well-formed OK
in-bar split + grand staff + wrap_mscz OK
durations: ['36', '12', '12', '36', '48'] | divisions: 12
ornaments, articulations, arpeggio, fermata, tremolo, slur, glissando, hairpin, pedal, 8va, grace, accidentals, clefs OK
```

---

## ❓ Troubleshooting & FAQ

### Why is my downloaded sheet music / MIDI only ~30 seconds long?
Scores created on **Songscription's Free plan** are truncated to ~30 seconds on Songscription's servers during transcription — the remaining notes do not exist in their data. Full-length notation is only available for scores transcribed on a paid plan or trial. You can still download the **full-length original audio** using the **Original MP3** button.

### Piano MP3 says `MP3 needs MuseScore CLI or numpy+lameenc`
Either install MuseScore Studio 4 or run:
```bash
pip install -r requirements.txt
```
Then restart the server.

### Google / Apple OAuth redirects to `songscription.ai` instead of `127.0.0.1`
Supabase OAuth redirect allowlists can redirect back to the main site. Use the **Browser Cookie** tab instead (see [Signing in for private or full-length scores](#signing-in-for-private-or-full-length-scores)).

### Port `8757` is already in use
Edit `HOST, PORT = "127.0.0.1", 8757` in `app/server.py` to another free port (for example `8758`) and restart.

### How do I reset my login / session?
Click **Sign out** in the web UI, or delete `app/session.json`.

---

## 🔒 Privacy & Disclaimer

- **Privacy:** Everything runs locally on `127.0.0.1`. Your credentials and cookies are never sent anywhere except directly to `www.songscription.ai` and Songscription's Supabase endpoints (`idyyvscbgssdnwfqaufc.supabase.co` / `supabase.playanything.com`).
- **Disclaimer:** This project is an independent, unofficial tool for personal and educational use. It is not affiliated with, endorsed by, or connected to Songscription. Please respect copyright laws and Songscription's Terms of Service.
