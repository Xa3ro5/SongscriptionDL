<div align="center">

# 🎧 Songscription Downloader

**Local web app to transcribe full songs from YouTube, Instagram & TikTok via Songscription (with automatic tier-aware chunking and seamless stitching), or download existing Songscription scores as MIDI, MSCZ, MSCX, MusicXML 4.0, Piano MP3, and Original MP3 — optimized for MuseScore Studio 4.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)](#installation)
[![MuseScore 4](https://img.shields.io/badge/MuseScore-Studio%204%20Ready-1A70B8)](https://musescore.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## ✨ Features

- **Full-song transcription from YouTube, Instagram & TikTok links** — paste any YouTube (`watch`, `youtu.be`, `shorts`, `live`, `music.youtube.com`), Instagram, or TikTok music URL directly into the app.
- **Dynamic tier-aware chunking** — queries your active Songscription tier (`/v1/me/transcription-limits`) and automatically splits longer tracks into balanced, overlapping segments that fit safely inside your per-chunk limit (e.g., 30s on Free, 120s on Pro). Unknown-duration links (Instagram/TikTok) expand dynamically after Part 1 finishes.
- **Seamless overlap-aligned stitching** — merges all transcribed segments into one continuous, glitch-free MIDI file and one unified `ScoreModel` using note-onset drift alignment, clean seam selection, cross-seam sustained-note merging, overlap deduplication, and bar-aligned notation stitching.
- **Full Songscription transcription settings modal** *(remembered in browser `localStorage`)*:
  - **14 instruments:** Piano, Acoustic Guitar, Bass Guitar, Double Bass, Violin, Flute, Tenor Sax, Trumpet, Drums, Vocals, Piano + Vocals, Lead Sheet, Piano Accompaniment, and Multi-Instrument.
  - **Transcription modes:** Direct Transcription (instrument in audio) or Cover / Arrangement (arrange full song, for supported instruments).
  - **Musical controls:** Difficulty / Complexity (5 levels from Adaptive to Advanced), Time Signature (`Auto` or `4/4`, `3/4`, `6/8`, `2/4`, `2/2`, `12/8`, `5/4`, `7/8`), Key Signature (`Auto` or any major / relative minor key), Piano Fingerings toggle, and Lyrics Mode (`Auto`, `None`, or `Manual` for vocal instruments).
  - **Live job progress:** Real-time progress bar, per-segment status chips, and one-click cancellation.
- **6 export formats** for both stitched full-song transcriptions and existing `songscription.ai` score links:
  - 🎵 **Original MP3** — full-length original audio recording directly from the score source
  - 🎹 **MIDI (`.mid`)** — exact raw `transcription.mid` from Songscription (or seamlessly stitched full-song MIDI)
  - 🎼 **MSCZ (`.mscz`)** — compressed MuseScore Studio 4 score (grand staff, voices, ties, fingerings, ornaments, dynamics)
  - 📝 **MSCX (`.mscx`)** — uncompressed MuseScore XML score for direct editing
  - 🔊 **Piano MP3** — piano playback render of the transcription (MuseScore SoundFont or built-in additive piano synth)
  - 📄 **MusicXML 4.0 (`.musicxml`)** — universal sheet music exchange format for MuseScore, Sibelius, Finale, and Dorico
- **Zero required dependencies** for transcription, stitching, MIDI, MusicXML, MSCZ, MSCX, and Original MP3 (Python standard library only).
- **MuseScore Studio 4 auto-detection** — if MuseScore 3/4 is installed, it automatically upgrades `.mscz`/`.mscx` export and SoundFont MP3 rendering; otherwise, the built-in converter and synthesizer handle everything seamlessly.
- **Anonymous & Signed-In modes** — works out of the box anonymously, or sign in with your Songscription account (Google/Apple OAuth, Email & Password, Email OTP, or Browser Cookie) for private scores, full-length existing scores, and larger per-chunk tier limits.
- **100% local & private** — runs locally on `127.0.0.1:8757`.

---

## 📦 Export Formats Overview

| Format | Extension | Source / Engine | Best For |
| --- | --- | --- | --- |
| **Original MP3** | `.mp3` | Direct stream from Songscription storage | Full-length original audio track |
| **MIDI** | `.mid` | Original `transcription.mid` or seamlessly stitched multi-segment MIDI | DAWs, Synthesia, VST pianos |
| **MSCZ** | `.mscz` | MuseScore CLI (if installed) or built-in writer | Opening & printing in MuseScore Studio 4 |
| **MSCX** | `.mscx` | MuseScore CLI (if installed) or built-in writer | Direct XML editing in MuseScore Studio 4 |
| **Piano MP3** | `.mp3` | MuseScore SoundFont render or built-in `numpy` + `lameenc` synth | Listening to the transcribed piano part |
| **MusicXML** | `.musicxml` | Built-in `inscript/26` → MusicXML 4.0 converter (single or stitched `ScoreModel`) | Sibelius, Finale, Dorico, MuseScore |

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

> **Note:** Full-song transcription, stitching, MIDI, MusicXML, MSCZ, MSCX, and Original MP3 work without installing any pip packages.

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

### Option A: Transcribing a full song from YouTube, Instagram, or TikTok

1. Copy a music link from **YouTube** (`youtube.com/watch?v=...`, `youtu.be/...`, Shorts, Live, or YouTube Music), **Instagram**, or **TikTok**.
2. Open **[http://127.0.0.1:8757](http://127.0.0.1:8757)** in your browser.
3. Paste the link into the input box and click **Analyze / Load** (or press `Enter`).
4. The app fetches the track's title, thumbnail, and duration (for YouTube), checks your active Songscription tier, and opens the **Songscription Transcription Settings** modal with a preview of the dynamic segment plan.
5. Configure your transcription options:
   - Edit the **Song title** if desired
   - Pick the **Instrument**, **Transcription Mode** (Direct vs. Cover / Arrangement), **Difficulty / Complexity**, **Time Signature**, and **Key Signature**
   - Toggle **Include piano fingerings** (for piano instruments) or choose a **Lyrics Mode** (for vocal instruments)
6. Click **Save & Convert Full Song**.
7. Track live per-segment progress in the progress card (`submitting` → `transcribing` → `downloading` → `stitching`). You can click **Cancel** at any time.
8. Once stitching finishes, click any of the 6 format cards (**Original MP3**, **MIDI**, **MSCZ**, **MSCX**, **Piano MP3**, **MusicXML**) to download the complete stitched song.

### Option B: Downloading an existing Songscription score

1. Open a score on [songscription.ai](https://www.songscription.ai/) and copy its URL from the browser address bar:
   ```text
   https://www.songscription.ai/scores/xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
   ```
   *(Links using `/transcribe/<uuid>` and `/t/<uuid>` are also supported.)*
2. Open **[http://127.0.0.1:8757](http://127.0.0.1:8757)**, paste the URL, and click **Analyze / Load**.
3. Once loaded, the app shows the score title, measure count, and duration.
4. Click any of the 6 format cards to download immediately.

### Signing in for private scores & higher tier limits

By default, the app runs in **Anonymous mode**, which works for public/shared Songscription scores and free-tier chunked transcriptions.

Sign in with your Songscription account to unlock **private scores**, **full-length existing transcriptions**, and **larger per-chunk durations** (for example, 120s/chunk on Pro instead of 30s/chunk on Free, reducing the number of segments needed):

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

## 🔗 How Dynamic Chunking & Seamless Stitching Work

1. **Tier-aware segment planning (`stitch.plan_segments`):**
   - Reads `max_transcription_length` from Songscription's `/v1/me/transcription-limits` endpoint and applies a small safety margin so rounding never triggers a server-side hard crop.
   - Divides the song into evenly balanced chunks (avoiding tiny leftover tail chunks) with a 2–4 second overlap between consecutive segments.
   - For Instagram/TikTok links where upfront duration is unavailable, transcribes Part 1 first, estimates full track length from the returned audio stream, and schedules all remaining segments automatically.
2. **Seamless MIDI stitching (`stitch.stitch_midis`):**
   - Aligns adjacent chunks in their overlap window using note-onset cross-correlation to recover audio crop drift to within milliseconds.
   - Selects the cleanest seam point inside the overlap, merges notes sustained across the boundary (without cutting them short or duplicating them), and deduplicates overlapping notes and pedal events.
3. **Bar-aligned notation stitching (`stitch.stitch_models`):**
   - Uses the MIDI-refined seam timestamps to trim and join each chunk's `ScoreModel` at the nearest aligned measure boundary.
   - Rebuilds measures, voices, and fingerings into a single unified `ScoreModel` for clean MusicXML 4.0, MSCZ, and MSCX export.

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

## 🧩 Project Structure & Tests

```text
SongscriptionDL/
├── Start.bat               # Windows one-click launcher
├── start.sh                # macOS / Linux launcher
├── requirements.txt        # Optional MP3 synth dependencies (numpy, lameenc)
├── LICENSE                 # MIT License
├── README.md
└── app/
    ├── server.py           # Local HTTP server (127.0.0.1:8757), API & MuseScore CLI bridge
    ├── index.html          # Single-page web UI (auth, settings modal, live job progress, format cards)
    ├── sgauth.py           # Supabase session manager (anonymous, OAuth PKCE, password, OTP, cookie)
    ├── transcribe_job.py   # Songscription v1 API client, YouTube/social resolver & background JobManager
    ├── stitch.py           # Dynamic segment planner, onset-aligned MIDI stitcher & ScoreModel stitcher
    ├── inscript_convert.py # Songscription inscript/26 JSON -> MusicXML 4.0 & MuseScore MSCX/MSCZ
    ├── pianosynth.py       # Pure-Python MIDI parser + additive piano synthesizer -> MP3
    ├── test_tie.py         # Regression tests for notation, ties & MuseScore conversion
    └── test_stitch.py      # Regression tests for chunk planning, MIDI drift alignment & score stitching
```

### Running Tests

```bash
python app/test_tie.py
python app/test_stitch.py
```

Expected output:

```text
musicxml ties: ['start', 'stop'] tied: ['start', 'stop'] | xml well-formed OK
mscx spanners: [('next', '1/4'), ('prev', '-1/4')] | mscx well-formed OK
in-bar split + grand staff + wrap_mscz OK
durations: ['36', '12', '12', '36', '48'] | divisions: 12
ornaments, articulations, arpeggio, fermata, tremolo, slur, glissando, hairpin, pedal, 8va, grace, accidentals, clefs OK
```

```text
  [OK] plan_segments: free=10 segs, pro=3 segs ([82.7, 82.7, 82.7])
  [OK] stitch_midis: recovered 115.0ms drift (true 115.0ms), seam note dur=2.00s, total=59.9s
  [OK] stitch_models: 8+8 bars (2-bar overlap) -> 14 bars, 56 MusicXML notes, 56 MSCX notes
  [OK] detect_link: YouTube, Shorts/Music, Instagram, TikTok, Songscription
ALL STITCH TESTS PASSED
```

---

## ❓ Troubleshooting & FAQ

### Why is an existing downloaded Songscription score only ~30 seconds long?
Scores created directly on **Songscription's Free plan** are truncated to ~30 seconds on Songscription's servers — the remaining notes do not exist in that score's data. You can still download the **full-length original audio** using **Original MP3**, or paste the original **YouTube / Instagram / TikTok link** into Songscription Downloader to transcribe and stitch the full song automatically.

### Stitched download says `stitched job not found in memory`
Completed stitched songs are cached in server memory for the current session. Download the formats you need before stopping or restarting `server.py`.

### Why does an Instagram or TikTok link show `Length: detected automatically`?
Unlike YouTube, Instagram and TikTok links do not always expose track duration upfront. The app transcribes Part 1 first, detects the full audio length from the returned stream, and schedules the remaining segments automatically.

### Piano MP3 says `MP3 needs MuseScore CLI or numpy+lameenc`
Either install MuseScore Studio 4 or run:
```bash
pip install -r requirements.txt
```
Then restart the server.

### Google / Apple OAuth redirects to `songscription.ai` instead of `127.0.0.1`
Supabase OAuth redirect allowlists can redirect back to the main site. Use the **Browser Cookie** tab instead (see [Signing in for private scores & higher tier limits](#signing-in-for-private-scores--higher-tier-limits)).

### Port `8757` is already in use
Edit `HOST, PORT = "127.0.0.1", 8757` in `app/server.py` to another free port (for example `8758`) and restart.

### How do I reset my login / session?
Click **Sign out** in the web UI, or delete `app/session.json`.

---

## 🔒 Privacy & Disclaimer

- **Privacy:** Everything runs locally on `127.0.0.1`. Your credentials and cookies are never sent anywhere except directly to `www.songscription.ai`, Songscription's transcription API (`api.playanything.com/v1`), and Songscription's Supabase endpoints (`idyyvscbgssdnwfqaufc.supabase.co` / `supabase.playanything.com`). When pasting a YouTube link, the server also fetches public title/duration/thumbnail metadata from `www.youtube.com`.
- **Disclaimer:** This project is an independent, unofficial tool for personal and educational use. It is not affiliated with, endorsed by, or connected to Songscription. Please respect copyright laws and Songscription's Terms of Service.
