#!/usr/bin/env python3
"""
Local SOTA Piano Transcription Engine (GPU-accelerated).

Pipeline:
  1. Acquire audio from ANY source:
     - YouTube / YouTube Music / SoundCloud / TikTok / Instagram / Bandcamp / any yt-dlp URL
     - Spotify track URLs (resolved via public Spotify metadata -> closest YouTube official audio match)
     - Direct audio/video files on disk (MP3, WAV, FLAC, M4A, OGG, MP4, ...)
  2. Detect & separate all 6 instruments with BS-RoFormer-SW-Fixed:
     [bass, drums, other, vocals, guitar, piano]
     - Measures RMS energy & active duration of every instrument.
     - Automatically detects Solo Piano (uses clean original audio directly, zero separation artifacts).
     - For multi-instrument songs, isolates ONLY the piano stem and suppresses cross-stem bleed
       from vocals, drums, bass, guitar, and synths/strings.
  3. Track beats, downbeats, and tempo map with Beat This! on the full original mix
     (drums/bass groove keeps the rhythmic grid locked even for syncopated piano parts).
  4. Transcribe piano notes (onset, offset, pitch, velocity) + sustain pedal (CC64) with
     Transkun V2 (Transformer + Neural Semi-CRF).
  5. Cross-stem bleed rejection filters out any phantom notes caused by residual non-piano leak.
  6. Exports:
     - original.mp3        (original audio)
     - piano_stem.mp3      (isolated clean piano stem, when separated)
     - performance.mid     (1:1 expressive performance MIDI with exact timing, velocity & sustain pedal)
     - transcription.json  (structured notes + pedals + beats + downbeats + detected instruments for pianoscore.py)
     - result.json         (summary & file paths)
"""

import argparse
import gc
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(ENGINE_DIR)
MODELS_DIR = os.path.join(APP_DIR, ".models")
ROFORMER_DIR = os.path.join(MODELS_DIR, "bs_roformer_sw")
YT_COOKIES_FILE = os.path.join(APP_DIR, "yt_cookies.txt")
YT_CONFIG_FILE = os.path.join(APP_DIR, "yt_config.json")


def _yt_auth_opts():
    """Return user-configured yt-dlp cookie options (100% local, user-supplied)."""
    opts = {}
    try:
        if os.path.exists(YT_CONFIG_FILE):
            cfg = json.load(open(YT_CONFIG_FILE, "r", encoding="utf-8"))
            mode = cfg.get("mode")
            if mode == "cookies_file" and os.path.exists(YT_COOKIES_FILE):
                opts["cookiefile"] = YT_COOKIES_FILE
                return opts
            if mode == "browser" and cfg.get("browser"):
                opts["cookiesfrombrowser"] = (str(cfg["browser"]),)
                return opts
            if mode == "none":
                return opts
    except Exception:
        pass
    if os.path.exists(YT_COOKIES_FILE) and os.path.getsize(YT_COOKIES_FILE) > 20:
        opts["cookiefile"] = YT_COOKIES_FILE
    return opts

STEM_NAMES = ["bass", "drums", "other", "vocals", "guitar", "piano"]
STEM_LABELS = {
    "piano": "Piano",
    "vocals": "Vocals",
    "drums": "Drums",
    "bass": "Bass",
    "guitar": "Guitar",
    "other": "Other / Synths / Strings",
}
SR = 44100
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

SPOTIFY_TRACK_RE = re.compile(
    r"(?:open\.spotify\.com/(?:intl-[a-z-]+/)?track/|spotify:track:)([A-Za-z0-9]{22})"
)


# ------------------------------------------------------------------ utilities

def _ensure_env_path():
    """Put venv Scripts dir (deno, etc.) on PATH for yt-dlp."""
    scripts = os.path.dirname(sys.executable)
    cur = os.environ.get("PATH", "")
    if scripts and scripts not in cur:
        os.environ["PATH"] = scripts + os.pathsep + cur


def _ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _write_progress(out_dir, stage, progress, detail="", extra=None):
    if not out_dir:
        return
    payload = {
        "stage": stage,
        "progress": round(max(0.0, min(1.0, float(progress))), 4),
        "detail": detail,
        "updatedAt": round(time.time(), 2),
    }
    if extra:
        payload.update(extra)
    tmp = os.path.join(out_dir, "progress.json.tmp")
    dst = os.path.join(out_dir, "progress.json")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, dst)
    except Exception:
        pass


def _pick_device(requested="auto"):
    import torch
    if requested == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _free_gpu():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ Spotify & URL inspection

def _fetch_spotify_track_meta(url):
    """Extract track title, artist, exact duration, thumbnail from public Spotify embed + oEmbed."""
    import requests

    m = SPOTIFY_TRACK_RE.search(url)
    if not m:
        raise ValueError("Invalid Spotify track link")
    tid = m.group(1)
    canonical = f"https://open.spotify.com/track/{tid}"
    embed_url = f"https://open.spotify.com/embed/track/{tid}"
    title = None
    artist = None
    duration = None
    thumbnail = None

    # 1. Embed page __NEXT_DATA__ (exact track name, artists list, duration in ms, cover art)
    try:
        r = requests.get(embed_url, headers={"User-Agent": UA}, timeout=15)
        if r.ok:
            mn = re.search(r'__NEXT_DATA__[^>]*>(.*?)</script>', r.text)
            if mn:
                nd = json.loads(mn.group(1))
                ent = nd.get("props", {}).get("pageProps", {}).get("state", {}).get("data", {}).get("entity") or {}
                title = (ent.get("name") or ent.get("title") or "").strip() or None
                arts = [a.get("name").strip() for a in (ent.get("artists") or []) if a.get("name")]
                if arts:
                    artist = ", ".join(arts[:2])
                dur_ms = ent.get("duration")
                if dur_ms:
                    duration = int(round(float(dur_ms) / 1000.0))
                imgs = ((ent.get("visualIdentity") or {}).get("image") or [])
                if imgs:
                    thumbnail = imgs[0].get("url")
    except Exception:
        pass

    # 2. Public oEmbed fallback (title + thumbnail)
    if not title or not thumbnail:
        try:
            r = requests.get("https://open.spotify.com/oembed", params={"url": canonical},
                             headers={"User-Agent": UA}, timeout=12)
            if r.ok:
                oj = r.json()
                if not title:
                    title = (oj.get("title") or "").strip() or None
                if not thumbnail:
                    thumbnail = oj.get("thumbnail_url")
        except Exception:
            pass

    if not title:
        raise ValueError("Could not read Spotify track title (is the link a valid public track?)")

    full_title = f"{artist} - {title}" if artist and artist.lower() not in title.lower() else title
    query = f"{artist} {title} official audio" if artist else f"{title} official audio"
    return {
        "kind": "spotify",
        "platform": "Spotify",
        "url": canonical,
        "track_id": tid,
        "title": full_title,
        "track_title": title,
        "artist": artist or "",
        "duration": duration,
        "thumbnail": thumbnail,
        "search_query": query,
    }


def _resolve_spotify_to_youtube(sp_meta):
    """Find best matching YouTube video for a Spotify track using duration + title scoring."""
    import yt_dlp

    _ensure_env_path()
    q = sp_meta["search_query"]
    target_dur = sp_meta.get("duration")
    wants_live = "live" in sp_meta["title"].lower()
    wants_remix = "remix" in sp_meta["title"].lower()
    wants_cover = "cover" in sp_meta["title"].lower()

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        "noplaylist": True,
    }
    ydl_opts.update(_yt_auth_opts())
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        res = ydl.extract_info(f"ytsearch5:{q}", download=False)
    entries = [e for e in (res.get("entries") or []) if e and e.get("id")]
    if not entries:
        raise RuntimeError(f"Could not find a YouTube match for Spotify track: {sp_meta['title']}")

    def score(entry):
        s = 0.0
        et = (entry.get("title") or "").lower()
        ed = entry.get("duration")
        if target_dur and ed:
            diff = abs(float(ed) - float(target_dur))
            s -= diff * 2.0
            if diff <= 5:
                s += 30.0
            elif diff <= 12:
                s += 15.0
        if "official audio" in et or "provided to youtube" in et:
            s += 20.0
        if " - topic" in (entry.get("channel") or entry.get("uploader") or "").lower():
            s += 25.0
        if (not wants_live) and ("live" in et or "concert" in et):
            s -= 25.0
        if (not wants_remix) and ("remix" in et or "nightcore" in et or "slowed" in et or "sped up" in et):
            s -= 35.0
        if (not wants_cover) and ("cover" in et or "karaoke" in et or "tutorial" in et or "synthesia" in et):
            s -= 30.0
        return s

    best = max(entries, key=score)
    vid = best["id"]
    return f"https://www.youtube.com/watch?v={vid}", best.get("title"), best.get("duration")


def inspect_url(url):
    """Fast metadata lookup for YouTube, Spotify, SoundCloud, TikTok, Instagram, or any yt-dlp URL."""
    _ensure_env_path()
    u = (url or "").strip()
    if SPOTIFY_TRACK_RE.search(u):
        meta = _fetch_spotify_track_meta(u)
        return {
            "ok": True,
            "kind": "spotify",
            "platform": "Spotify",
            "url": meta["url"],
            "title": meta["title"],
            "duration": meta["duration"],
            "thumbnail": meta["thumbnail"],
            "note": "Spotify track will be matched to official YouTube audio automatically.",
        }

    import yt_dlp
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": 15,
    }
    ydl_opts.update(_yt_auth_opts())
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(u, download=False)
    if not info:
        raise RuntimeError("Could not extract media info from URL")
    if "entries" in info and info["entries"]:
        info = info["entries"][0]
    ext_key = info.get("extractor_key") or info.get("extractor") or "Web Audio"
    plat_map = {
        "Youtube": "YouTube",
        "Soundcloud": "SoundCloud",
        "TikTok": "TikTok",
        "Instagram": "Instagram",
        "Bandcamp": "Bandcamp",
        "Vimeo": "Vimeo",
        "Generic": "Audio URL",
    }
    platform = plat_map.get(ext_key, ext_key)
    dur = info.get("duration")
    if dur is not None:
        try:
            dur = float(dur)
        except (TypeError, ValueError):
            dur = None
    return {
        "ok": True,
        "kind": platform.lower().replace(" ", "_"),
        "platform": platform,
        "url": info.get("webpage_url") or u,
        "title": (info.get("title") or f"{platform} Track").strip(),
        "duration": dur,
        "thumbnail": info.get("thumbnail"),
    }


# ------------------------------------------------------------------ Stage 1: Audio download & decode

def _run_ffmpeg(args):
    exe = _ffmpeg_exe()
    r = subprocess.run([exe, "-y", "-hide_banner", "-loglevel", "error"] + args,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.decode('utf-8', 'replace')[:400]}")


def acquire_audio(url, file_path, out_dir):
    """Download URL (or read local file) -> decode 44.1 kHz stereo float32 WAV + original.mp3."""
    _ensure_env_path()
    os.makedirs(out_dir, exist_ok=True)
    wav_path = os.path.join(out_dir, "mix_44k.wav")
    orig_mp3 = os.path.join(out_dir, "original.mp3")
    meta_info = {"title": None, "platform": "Local File", "resolvedUrl": None}

    if file_path:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Input audio file not found: {file_path}")
        src_path = file_path
        meta_info["title"] = os.path.splitext(os.path.basename(file_path))[0]
        _write_progress(out_dir, "downloading", 0.08, "Decoding uploaded audio...")
    else:
        dl_url = (url or "").strip()
        if SPOTIFY_TRACK_RE.search(dl_url):
            _write_progress(out_dir, "downloading", 0.02, "Reading Spotify track metadata & matching official audio...")
            sp_meta = _fetch_spotify_track_meta(dl_url)
            meta_info["title"] = sp_meta["title"]
            meta_info["platform"] = "Spotify"
            yt_url, yt_title, _ = _resolve_spotify_to_youtube(sp_meta)
            meta_info["resolvedUrl"] = yt_url
            meta_info["matchedTitle"] = yt_title
            dl_url = yt_url
            _write_progress(out_dir, "downloading", 0.05, f"Downloading matched audio ({yt_title or sp_meta['title']})...")
        else:
            _write_progress(out_dir, "downloading", 0.04, "Downloading best quality audio stream...")

        import yt_dlp
        dl_tpl = os.path.join(out_dir, "raw_dl.%(ext)s")

        def _hook(d):
            if d.get("status") == "downloading":
                tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                got = d.get("downloaded_bytes") or 0
                frac = (got / tot) if tot else 0.3
                _write_progress(out_dir, "downloading", 0.05 + 0.08 * min(frac, 1.0),
                                f"Downloading audio... {int(frac * 100)}%")

        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": dl_tpl,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "ffmpeg_location": os.path.dirname(_ffmpeg_exe()),
            "progress_hooks": [_hook],
        }
        ydl_opts.update(_yt_auth_opts())
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(dl_url, download=True)
            if "entries" in info and info["entries"]:
                info = info["entries"][0]
            src_path = ydl.prepare_filename(info)
            if not meta_info["title"]:
                meta_info["title"] = (info.get("title") or "Piano Track").strip()
            if meta_info["platform"] == "Local File":
                meta_info["platform"] = info.get("extractor_key") or "Web Audio"

        if not os.path.exists(src_path):
            # yt-dlp may have merged to a slightly different extension
            cands = [os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.startswith("raw_dl.")]
            if not cands:
                raise RuntimeError("Download completed but output audio file was not found")
            src_path = cands[0]

    _write_progress(out_dir, "downloading", 0.14, "Converting to 44.1 kHz studio WAV...")
    _run_ffmpeg(["-i", src_path, "-vn", "-ac", "2", "-ar", str(SR), "-c:a", "pcm_f32le", wav_path])
    _run_ffmpeg(["-i", wav_path, "-vn", "-ac", "2", "-ar", str(SR), "-b:a", "192k", orig_mp3])

    # Remove raw downloaded container if we created it
    if not file_path and os.path.exists(src_path) and os.path.dirname(os.path.abspath(src_path)) == os.path.abspath(out_dir):
        try:
            os.remove(src_path)
        except Exception:
            pass

    import soundfile as sf
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if sr != SR:
        import soxr
        audio = soxr.resample(audio, sr, SR)
    meta_info["duration"] = round(len(audio) / float(SR), 3)
    return audio, wav_path, orig_mp3, meta_info


# ------------------------------------------------------------------ Stage 2: BS-RoFormer 6-stem separation

def _ensure_roformer_weights():
    yaml_path = os.path.join(ROFORMER_DIR, "BS-Rofo-SW-Fixed.yaml")
    ckpt_path = os.path.join(ROFORMER_DIR, "BS-Rofo-SW-Fixed.ckpt")
    if os.path.exists(yaml_path) and os.path.exists(ckpt_path):
        return yaml_path, ckpt_path
    os.makedirs(ROFORMER_DIR, exist_ok=True)
    from huggingface_hub import hf_hub_download
    hf_hub_download("Acapellas/BS-RoFormer-SW-6stem-ckpt", "BS-Rofo-SW-Fixed.yaml", local_dir=ROFORMER_DIR)
    hf_hub_download("Acapellas/BS-RoFormer-SW-6stem-ckpt", "BS-Rofo-SW-Fixed.ckpt", local_dir=ROFORMER_DIR)
    return yaml_path, ckpt_path


def _rms_db(x):
    import numpy as np
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))
    return 20.0 * math.log10(max(rms, 1e-6))


def _active_seconds(x, frame_len=882, thresh_db=-38.0):
    """Count seconds where 20ms frame RMS exceeds thresh_db."""
    import numpy as np
    mono = x.mean(axis=1) if x.ndim == 2 else x
    n_frames = len(mono) // frame_len
    if n_frames <= 0:
        return 0.0
    frames = mono[:n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    return round(float(np.sum(db > thresh_db) * frame_len / SR), 1)


def separate_six_stems(audio_np, device, out_dir, allow_solo_shortcut=True):
    """Run BS-RoFormer-SW-Fixed (6 stems: bass, drums, other, vocals, guitar, piano)
    with overlap-add fading for artifact-free separation in < 1.5 GB VRAM.
    When allow_solo_shortcut=True and the track is > 28s, probes two 8s slices first:
    if pure solo piano (< 5% non-piano energy, < -34 dBFS), skips full separation (5x faster!)."""
    import numpy as np
    import torch
    import yaml

    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)
    from engine.bs_roformer import BSRoformer

    _write_progress(out_dir, "separating", 0.16, "Loading BS-RoFormer 6-stem model (piano, vocals, drums, bass, guitar, other)...")
    yaml_path, ckpt_path = _ensure_roformer_weights()
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    model = BSRoformer(**dict(cfg["model"])).to(device).eval()
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=False)
    del sd

    # audio_np shape: (N, 2) -> tensor (2, N)
    n_samples = audio_np.shape[0]
    mix = audio_np.T.astype(np.float32, copy=False)  # (2, N)
    chunk_size = 352800  # 8s stereo -> ~1.24 GB peak VRAM with fp16 autocast
    use_amp = (device == "cuda")

    def _infer_chunk(seg_np):
        x = torch.from_numpy(seg_np).unsqueeze(0).to(device)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y = model(x)
        else:
            y = model(x)
        return y.squeeze(0).float().cpu().numpy()

    # Fast 2-slice probe for solo piano detection on tracks > 28s
    if allow_solo_shortcut and n_samples > int(chunk_size * 3.5):
        _write_progress(out_dir, "separating", 0.18, "Probing instruments (bass, drums, vocals, guitar, other, piano)...")
        probe_starts = [int(n_samples * 0.22), int(n_samples * 0.62)]
        probe_energies = {name: 0.0 for name in STEM_NAMES}
        probe_max_db = {name: -120.0 for name in STEM_NAMES}
        with torch.inference_mode():
            for ps_idx in probe_starts:
                ps_idx = min(ps_idx, n_samples - chunk_size)
                y_p = _infer_chunk(mix[:, ps_idx:ps_idx + chunk_size])
                for i, name in enumerate(STEM_NAMES):
                    arr = y_p[i].T
                    probe_energies[name] += float(np.mean(np.square(arr, dtype=np.float64)))
                    probe_max_db[name] = max(probe_max_db[name], _rms_db(arr))
        tot_pe = sum(probe_energies.values()) + 1e-12
        non_p_pct = sum(100.0 * probe_energies[k] / tot_pe for k in STEM_NAMES if k != "piano")
        max_other_db = max(probe_max_db[k] for k in STEM_NAMES if k != "piano")
        if non_p_pct < 5.0 and max_other_db < -34.0 and probe_max_db["piano"] > -40.0:
            del model
            _free_gpu()
            instruments = []
            for name in STEM_NAMES:
                pct = round(100.0 * probe_energies[name] / tot_pe, 1)
                db = round(probe_max_db[name], 1)
                instruments.append({
                    "name": name,
                    "label": STEM_LABELS[name],
                    "pct": pct,
                    "db": db,
                    "activeSec": _active_seconds(audio_np) if name == "piano" else 0.0,
                    "present": (name == "piano"),
                    "used": (name == "piano"),
                })
            return audio_np, np.zeros_like(audio_np), instruments, True

    # Full-track 6-stem separation: 25% overlap (2.0s) with 12.5% linear crossfade
    step = int(chunk_size * 0.75)
    border = chunk_size - step

    # Reflect-pad edges so start & end of song have zero boundary artifacts
    pad_left = min(border, max(0, n_samples - 1))
    pad_right = min(border, max(0, n_samples - 1))
    if n_samples < chunk_size:
        mix_pad = np.pad(mix, ((0, 0), (0, chunk_size - n_samples)), mode="constant")
        pad_left = 0
    else:
        mix_pad = np.pad(mix, ((0, 0), (pad_left, pad_right)), mode="reflect")
    total_len = mix_pad.shape[1]

    # Raised linear fade window for seamless overlap-add
    fade_len = border // 2
    win = np.ones(chunk_size, dtype=np.float32)
    win[:fade_len] = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    win[-fade_len:] = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    out_stems = np.zeros((6, 2, total_len), dtype=np.float32)
    weight_sum = np.zeros((1, 1, total_len), dtype=np.float32)

    starts = list(range(0, max(1, total_len - chunk_size + 1), step))
    if starts[-1] + chunk_size < total_len:
        starts.append(max(0, total_len - chunk_size))
    n_chunks = len(starts)

    with torch.inference_mode():
        for idx, st in enumerate(starts):
            _write_progress(
                out_dir, "separating",
                0.20 + 0.32 * (idx / max(1, n_chunks)),
                f"Separating 6 instruments (BS-RoFormer SW): chunk {idx + 1}/{n_chunks}...",
            )
            seg = mix_pad[:, st:st + chunk_size]
            orig_l = seg.shape[1]
            if orig_l < chunk_size:
                seg = np.pad(seg, ((0, 0), (0, chunk_size - orig_l)), mode="constant")
            y_np = _infer_chunk(seg)  # (6, 2, chunk_size)

            w = win.copy()
            if idx == 0:
                w[:fade_len] = 1.0
            if idx == n_chunks - 1:
                w[-fade_len:] = 1.0
            out_stems[:, :, st:st + orig_l] += y_np[:, :, :orig_l] * w[:orig_l]
            weight_sum[:, :, st:st + orig_l] += w[:orig_l]

    del model
    _free_gpu()

    out_stems /= np.maximum(weight_sum, 1e-6)
    out_stems = out_stems[:, :, pad_left:pad_left + n_samples]

    # Analyze all 6 stems
    stems = {}
    energies = {}
    for i, name in enumerate(STEM_NAMES):
        s_arr = out_stems[i].T  # (N, 2)
        stems[name] = s_arr
        energies[name] = float(np.mean(np.square(s_arr, dtype=np.float64)))
    total_e = sum(energies.values()) + 1e-12

    instruments = []
    for name in STEM_NAMES:
        pct = round(100.0 * energies[name] / total_e, 1)
        db = round(_rms_db(stems[name]), 1)
        act = _active_seconds(stems[name])
        instruments.append({
            "name": name,
            "label": STEM_LABELS[name],
            "pct": pct,
            "db": db,
            "activeSec": act,
            "present": (pct >= 3.0 and db > -36.0 and act >= 1.5),
            "used": (name == "piano"),
        })

    non_piano_pct = sum(ins["pct"] for ins in instruments if ins["name"] != "piano")
    strong_other = any(ins["pct"] >= 10.0 and ins["db"] > -28.0 for ins in instruments if ins["name"] != "piano")
    is_solo_piano = (non_piano_pct < 12.0 and not strong_other)

    piano_stem = stems["piano"]
    non_piano = np.zeros_like(piano_stem)
    for name in STEM_NAMES:
        if name != "piano":
            non_piano += stems[name]

    return piano_stem, non_piano, instruments, is_solo_piano


def compute_stem_envelopes(piano_stem, non_piano):
    """Compute 20ms frame dB envelopes for piano vs non-piano stems without
    chopping the piano waveform (preserving continuous decay envelopes for Transkun V2)."""
    import numpy as np

    hop = 882  # 20 ms at 44.1 kHz
    n = piano_stem.shape[0]
    nf = max(1, (n + hop - 1) // hop)
    pad = nf * hop - n

    p_mono = np.pad(piano_stem.mean(axis=1), (0, pad))
    o_mono = np.pad(non_piano.mean(axis=1), (0, pad))

    p_rms = np.sqrt(np.mean(p_mono.reshape(nf, hop) ** 2, axis=1) + 1e-12)
    o_rms = np.sqrt(np.mean(o_mono.reshape(nf, hop) ** 2, axis=1) + 1e-12)
    p_db = 20.0 * np.log10(np.maximum(p_rms, 1e-6))
    o_db = 20.0 * np.log10(np.maximum(o_rms, 1e-6))
    ratio_db = p_db - o_db
    return p_db, ratio_db


# ------------------------------------------------------------------ Stage 3 & 4: 3-Model Ensemble + DP Beat Tracker

def run_ensemble_transcription(piano_audio_44k, mix_audio_44k, device, out_dir, quality="max"):
    """Run 3-model SOTA piano ensemble (Transkun V2 + ByteDance High-Res + Sony hFT-Transformer)
    with acoustic frame-curve offset verification + tempo-consistent DP Beat This! tracker."""
    import soxr
    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)
    from engine import ensemble

    _write_progress(out_dir, "transcribing", 0.56, "Model 1/3: Transkun V2 (Transformer + Neural Semi-CRF)...")
    tk_notes, tk_pedals = ensemble.run_transkun(piano_audio_44k, device=device)

    bd_notes = bd_pedals = bd_frames = hft_notes = hft_mpe = None
    if quality != "fast":
        mono16 = soxr.resample(piano_audio_44k.mean(axis=1), SR, 16000)
        _write_progress(out_dir, "transcribing", 0.68, "Model 2/3: ByteDance High-Res CRNN (100fps offsets & sustain pedal)...")
        bd_notes, bd_pedals, bd_frames = ensemble.run_bytedance(mono16, device=device)

        _write_progress(out_dir, "transcribing", 0.78, "Model 3/3: Sony hFT-Transformer (99.6% precision verifier)...")
        hft_notes, hft_mpe = ensemble.run_hft(mono16, device=device)

    _write_progress(out_dir, "transcribing", 0.85, "Fusing 3-model consensus notes & verifying acoustic note durations...")
    notes, pedals, ens_stats = ensemble.fuse_ensemble(
        tk_notes, tk_pedals, bd_notes, bd_pedals, bd_frames, hft_notes, hft_mpe
    )

    _write_progress(out_dir, "beats", 0.89, "Tracking tempo-consistent beats & downbeats (Beat This! DP)...")
    beats, downbeats, beat_stats = ensemble.track_beats_dp(mix_audio_44k, notes=notes, device=device)
    return notes, pedals, beats, downbeats, ens_stats, beat_stats


def filter_bleed_notes(notes, p_db, ratio_db, mode="auto"):
    """Reject phantom Transkun notes triggered by non-piano bleed in dense mixes,
    without touching genuine quiet piano passages."""
    if mode == "off" or p_db is None or ratio_db is None:
        return notes, 0
    hop_s = 882.0 / SR  # 0.02 s
    nf = len(p_db)
    kept = []
    dropped = 0
    for row in notes:
        st, en, pitch, vel = row
        dur = en - st
        i0 = max(0, min(nf - 1, int(st / hop_s)))
        i1 = max(i0 + 1, min(nf, int(min(en, st + 0.14) / hop_s) + 1))
        seg_p = float(max(p_db[i0:i1]))
        seg_r = float(max(ratio_db[i0:i1]))
        drop = False
        if mode == "strict":
            if seg_p < -42.0 or (seg_r < -15.0 and vel < 55) or (seg_r < -22.0 and vel < 75) or (dur < 0.045 and vel < 42):
                drop = True
        else:
            if seg_p < -48.0 or (seg_r < -20.0 and vel < 38) or (seg_p < -40.0 and seg_r < -16.0 and vel < 52):
                drop = True
        if drop:
            dropped += 1
        else:
            kept.append(row)
    return kept, dropped


def write_performance_midi(notes, pedals, out_path):
    """Write exact 1:1 expressive performance MIDI with sustain pedal (CC64)."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(resolution=960)
    inst = pretty_midi.Instrument(program=0, name="Acoustic Grand Piano")
    for st, en, pitch, vel in notes:
        inst.notes.append(pretty_midi.Note(
            velocity=max(1, min(127, int(vel))),
            pitch=int(pitch),
            start=float(st),
            end=max(float(st) + 0.015, float(en)),
        ))
    for p0, p1 in pedals:
        inst.control_changes.append(pretty_midi.ControlChange(64, 127, float(p0)))
        inst.control_changes.append(pretty_midi.ControlChange(64, 0, max(float(p0) + 0.02, float(p1))))
    pm.instruments.append(inst)
    pm.write(out_path)


# ------------------------------------------------------------------ main runner

def run_pipeline(args):
    import soundfile as sf

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    device = _pick_device(args.device)
    t0 = time.time()

    try:
        audio, wav_path, orig_mp3, meta = acquire_audio(args.url, args.file, out_dir)
        title = (args.title or "").strip() or meta.get("title") or "Piano Transcription"

        # Stage 2: Instrument recognition + piano stem isolation
        instruments = []
        is_solo_piano = False
        stem_used = "original_mix"
        piano_stem_mp3 = None
        p_db = None
        ratio_db = None

        if args.stem_mode == "solo":
            piano_for_transkun = audio
            is_solo_piano = True
            instruments = [{"name": "piano", "label": "Piano", "pct": 100.0,
                            "db": round(_rms_db(audio), 1), "activeSec": _active_seconds(audio),
                            "present": True, "used": True}]
            _write_progress(out_dir, "separating", 0.52, "Solo piano mode — using pristine original audio directly",
                            {"instruments": instruments, "isSoloPiano": True})
        else:
            piano_stem, non_piano, instruments, is_solo_piano = separate_six_stems(
                audio, device, out_dir, allow_solo_shortcut=(args.stem_mode == "auto")
            )
            _write_progress(out_dir, "separating", 0.53,
                            "Solo piano detected — using clean original audio" if (is_solo_piano and args.stem_mode == "auto")
                            else "Isolated clean piano stem (all other instruments excluded)",
                            {"instruments": instruments, "isSoloPiano": is_solo_piano})

            if is_solo_piano and args.stem_mode == "auto":
                piano_for_transkun = audio
                stem_used = "original_mix"
            else:
                stem_used = "piano_stem"
                piano_for_transkun = piano_stem
                p_db, ratio_db = compute_stem_envelopes(piano_stem, non_piano)
                # Save isolated piano stem MP3 so the user can listen/verify 1:1 separation!
                stem_wav = os.path.join(out_dir, "piano_stem.wav")
                piano_stem_mp3 = os.path.join(out_dir, "piano_stem.mp3")
                sf.write(stem_wav, piano_for_transkun, SR, subtype="PCM_16")
                _run_ffmpeg(["-i", stem_wav, "-ac", "2", "-ar", str(SR), "-b:a", "192k", piano_stem_mp3])
                try:
                    os.remove(stem_wav)
                except Exception:
                    pass

        # Stage 3 & 4: 3-Model Ensemble (Transkun V2 + ByteDance High-Res + Sony hFT) + DP Beat This!
        notes, pedals, beats, downbeats, ens_stats, beat_stats = run_ensemble_transcription(
            piano_for_transkun, audio, device, out_dir, quality=args.quality
        )

        # Stage 5: Cross-stem bleed note filtering
        bleed_filtered = 0
        if stem_used == "piano_stem":
            notes, bleed_filtered = filter_bleed_notes(notes, p_db, ratio_db, mode=args.bleed_filter)

        if not notes:
            raise RuntimeError(
                "No piano notes were detected in this track. "
                "If this song has no piano (or only very soft synth/electric piano), try switching Stem Mode to 'Solo / Full Mix'."
            )

        _write_progress(out_dir, "finalizing", 0.91, "Splitting Left/Right hands & musical phrasing (PM2S)...",
                        {"instruments": instruments, "isSoloPiano": is_solo_piano})
        if APP_DIR not in sys.path:
            sys.path.insert(0, APP_DIR)
        from engine import ensemble as _ens
        pm2s_out = _ens.run_pm2s(notes)

        _write_progress(out_dir, "finalizing", 0.94, "Building 1:1 performance MIDI & score data...",
                        {"instruments": instruments, "isSoloPiano": is_solo_piano})

        perf_mid = os.path.join(out_dir, "performance.mid")
        write_performance_midi(notes, pedals, perf_mid)

        # Clean up large intermediate WAV to save disk space
        try:
            if os.path.exists(wav_path):
                os.remove(wav_path)
        except Exception:
            pass

        transcription = {
            "title": title,
            "duration": meta["duration"],
            "platform": meta["platform"],
            "resolvedUrl": meta.get("resolvedUrl"),
            "matchedTitle": meta.get("matchedTitle"),
            "device": device,
            "elapsedSec": round(time.time() - t0, 1),
            "stemMode": args.stem_mode,
            "stemUsed": stem_used,
            "isSoloPiano": is_solo_piano,
            "instruments": instruments,
            "ensemble": ens_stats,
            "beatStats": beat_stats,
            "bleedFilteredCount": bleed_filtered,
            "notes": notes,
            "hands": pm2s_out["hands"] if pm2s_out else None,
            "pm2sKeys": pm2s_out["keys"] if pm2s_out else None,
            "pm2sTimeSig": pm2s_out["timeSig"] if pm2s_out else None,
            "pedals": pedals,
            "beats": beats,
            "downbeats": downbeats,
        }
        trans_json = os.path.join(out_dir, "transcription.json")
        with open(trans_json, "w", encoding="utf-8") as f:
            json.dump(transcription, f)

        result = {
            "ok": True,
            "title": title,
            "duration": meta["duration"],
            "platform": meta["platform"],
            "matchedTitle": meta.get("matchedTitle"),
            "device": device,
            "elapsedSec": transcription["elapsedSec"],
            "stemUsed": stem_used,
            "isSoloPiano": is_solo_piano,
            "instruments": instruments,
            "ensemble": ens_stats,
            "beatStats": beat_stats,
            "pm2sUsed": bool(pm2s_out),
            "pm2sTimeSig": pm2s_out["timeSig"] if pm2s_out else None,
            "noteCount": len(notes),
            "pedalCount": len(pedals),
            "beatCount": len(beats),
            "bleedFilteredCount": bleed_filtered,
            "files": {
                "originalMp3": orig_mp3,
                "pianoStemMp3": piano_stem_mp3,
                "performanceMid": perf_mid,
                "transcriptionJson": trans_json,
            },
        }
        res_json = os.path.join(out_dir, "result.json")
        with open(res_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        _write_progress(out_dir, "done", 1.0, f"Done in {result['elapsedSec']}s — {len(notes)} piano notes",
                        {"instruments": instruments, "isSoloPiano": is_solo_piano})
        print(json.dumps(result))
    except Exception as e:
        _write_progress(out_dir, "error", 0.0, str(e))
        print(json.dumps({"ok": False, "error": str(e)}))
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description="Local SOTA Piano Transcription Engine")
    p.add_argument("--inspect", help="Inspect URL metadata and print JSON")
    p.add_argument("--transcribe", action="store_true", help="Run full piano transcription pipeline")
    p.add_argument("--url", help="Audio/video URL (YouTube, Spotify, SoundCloud, TikTok, Instagram, ...)")
    p.add_argument("--file", help="Local audio/video file path")
    p.add_argument("--out-dir", help="Output directory for job artifacts")
    p.add_argument("--title", default="", help="Track title override")
    p.add_argument("--stem-mode", default="auto", choices=["auto", "isolate", "solo"])
    p.add_argument("--bleed-filter", default="auto", choices=["auto", "strict", "off"])
    p.add_argument("--quality", default="max", choices=["max", "fast"])
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = p.parse_args()

    if args.inspect:
        try:
            print(json.dumps(inspect_url(args.inspect)))
        except Exception as e:
            print(json.dumps({"ok": False, "error": str(e)}))
            sys.exit(1)
        return

    if args.transcribe:
        if not args.out_dir or (not args.url and not args.file):
            print(json.dumps({"ok": False, "error": "--transcribe requires --out-dir and (--url or --file)"}))
            sys.exit(1)
        run_pipeline(args)
        return

    p.print_help()


if __name__ == "__main__":
    main()
