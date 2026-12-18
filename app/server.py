#!/usr/bin/env python3
"""
Songscription Free Downloader - local web app (no paid plan needed).

Flow:
  1. Paste a songscription.ai/scores/<uuid> link into the UI.
  2. The app pulls the score's open assets (anonymous API):
       - transcription.mid   (official transcription MIDI, raw + expressive)
       - transcription.musicxml (inscript/26 notation JSON)
  3. Download buttons:
       - MIDI      -> official .mid, byte-identical passthrough
       - MusicXML  -> rebuilt notation (accurate, from inscript JSON)
       - .mscz     -> MuseScore container built from the same notation
       - MP3       -> rendered from the official MIDI (numpy + lameenc)

Run:  python server.py   then open http://127.0.0.1:8757
Stdlib only for the server; numpy+lameenc optional (MP3), MuseScore CLI
optional (verified-converter upgrade path).
"""

import base64
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import urllib.error
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, quote

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import inscript_convert as ic  # noqa: E402
import local_engine as le  # noqa: E402
import sgauth  # noqa: E402
import stitch  # noqa: E402
import transcribe_job as tj  # noqa: E402
try:
    import pianosynth  # noqa: E402
    AUDIO_OK = pianosynth.HAS_AUDIO
except Exception:
    AUDIO_OK = False

HOST, PORT = "127.0.0.1", 8757
SITE = "https://www.songscription.ai"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SongscriptionDL/1.0",
      "Accept": "*/*"}

# uuid4-shaped ids or merged/local job ids
UUID_RE = re.compile(r"scores/([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})")
JOB_ID_RE = re.compile(r"^(?:job|loc)-[0-9a-f]{12}$")

_store = {}          # sid or job_id -> prepared dict
_lock = threading.Lock()


def http_get(url, timeout=30, binary=False):
    """GET with the anonymous Supabase session; one automatic re-auth retry."""
    def _once():
        req = urllib.request.Request(url, headers={**UA, **sgauth.auth_headers()})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
        return data if binary else data.decode("utf-8", "replace")

    try:
        return _once()
    except urllib.error.HTTPError as e:
        if e.code == 401:
            sgauth.get_session(force_refresh=True)
            return _once()
        raise


def score_asset_b64(file_path: str) -> str:
    """Songscription storage addressing: unpadded base64('audio-files\\n' + file_path)."""
    return base64.b64encode(("audio-files\n" + file_path).encode()).decode().rstrip("=")


def fetch_score_assets(sid: str):
    """Anonymous pull of the variant manifest, inscript JSON and official MIDI."""
    variants = json.loads(http_get(f"{SITE}/api/transcription/{sid}/score-variants"))
    files = variants.get("files", [])

    midi_path = musicxml_path = audio_path = None
    title = None
    for f in files:
        ft = f.get("file_type")
        if ft == "midi" and not midi_path:
            midi_path = f["file_path"]
        elif ft == "musicxml" and not musicxml_path:
            musicxml_path = f["file_path"]
            title = f.get("display_name")
        elif ft == "processed_audio" and not audio_path:
            audio_path = f["file_path"]

    inscript = None
    if musicxml_path:
        tok = quote(score_asset_b64(musicxml_path), safe="")
        raw = http_get(f"{SITE}/api/score/{tok}")
        try:
            inscript = json.loads(raw)
        except json.JSONDecodeError:
            raw2 = http_get(f"{SITE}/api/score/{tok}/performance")
            try:
                inscript = json.loads(raw2)
            except json.JSONDecodeError:
                inscript = None

    midi_bytes = None
    if midi_path:
        tok = quote(score_asset_b64(midi_path), safe="")
        midi_bytes = http_get(f"{SITE}/api/score/{tok}/performance", binary=True)
        if not midi_bytes.startswith(b"MThd"):
            midi_bytes = http_get(f"{SITE}/api/score/{tok}", binary=True)
        if not midi_bytes.startswith(b"MThd"):
            midi_bytes = None

    # full original audio lives in the same bucket, readable with the anon session
    orig_audio = None
    orig_bytes = 0
    if audio_path:
        try:
            s = sgauth.get_session()
            obj = f"https://supabase.playanything.com/storage/v1/object/audio-files/{audio_path}"
            req = urllib.request.Request(obj, headers={
                "apikey": sgauth.ANON_KEY, "authorization": f"Bearer {s['access_token']}",
                "Range": "bytes=0-2"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.read(3) == b"ID3":
                    orig_audio = obj  # streaming URL (server proxies it on download)
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr:
                        try:
                            orig_bytes = int(cr.rsplit("/", 1)[1])
                        except ValueError:
                            pass
        except Exception:
            orig_audio = None

    return {"title": re.sub(r"\s+", " ", title or "Songscription score").strip(), "variants": files,
            "midi_path": midi_path, "musicxml_path": musicxml_path,
            "audio_path": audio_path, "inscript": inscript, "midi": midi_bytes,
            "orig_audio_url": orig_audio, "orig_bytes": orig_bytes}


def prepare(sid: str):
    with _lock:
        hit = _store.get(sid)
    if hit:
        return hit
    data = fetch_score_assets(sid)
    data["sid"] = sid
    model = None
    if data["inscript"] and isinstance(data["inscript"].get("score"), dict):
        overrides = (data["inscript"].get("engineSettings") or {}).get("overrides") or {}
        show_fing = overrides.get("display.fingerings") != "off"
        model = ic.build_from_score(data["inscript"]["score"], title=data["title"],
                                    show_fingerings=show_fing)
    data["model"] = model
    data["musicxml"] = ic.model_to_musicxml(model) if model else None
    with _lock:
        _store[sid] = data
    return data


def summarize_score(sid: str, data: dict):
    model = data.get("model")
    ss = data.get("score_summary") or {}
    n_bars = ss.get("bars") or 0
    notated_secs = ss.get("seconds")
    if model is not None:
        n_bars = 0
        while True:
            s, _l = ic._bar_span(model, n_bars)
            if s >= model.end:
                break
            n_bars += 1
        if model.tempos:
            bpm = model.tempos[-1][1]
            notated_secs = float(model.end) * 4 / bpm * 60 if bpm else None
    has_orig_file = bool(data.get("orig_audio_path") and os.path.exists(data["orig_audio_path"]))
    has_stem_file = bool(data.get("piano_stem_path") and os.path.exists(data["piano_stem_path"]))
    can_musescore = bool(data.get("musicxml") and musescore_cli_available())
    caps = {
        "midi": bool(data.get("midi")),
        "scoremidi": bool(data.get("score_midi")),
        "musicxml": bool(data.get("musicxml")),
        "mscz": (model is not None) or can_musescore,
        "mscx": (model is not None) or can_musescore,
        "mp3": bool(data.get("midi")),
        "songmp3": bool(data.get("orig_audio_url") or has_orig_file),
        "pianostem": has_stem_file,
    }
    full_secs = None
    if data.get("orig_bytes"):
        full_secs = int(round(data["orig_bytes"] * 8 / 192000))
    return {
        "id": sid,
        "engine": data.get("engine") or "songscription",
        "title": data["title"],
        "platform": data.get("platform"),
        "matchedTitle": data.get("matchedTitle"),
        "hasModel": (model is not None) or bool(data.get("musicxml")),
        "bars": n_bars if n_bars else None,
        "seconds": round(notated_secs) if notated_secs else None,
        "fullSeconds": full_secs,
        "key": ss.get("key"),
        "time": ss.get("time"),
        "tempo": ss.get("tempo"),
        "notes": ss.get("notes"),
        "rightHand": ss.get("rightHand"),
        "leftHand": ss.get("leftHand"),
        "instruments": data.get("instruments") or None,
        "isSoloPiano": data.get("isSoloPiano"),
        "stemUsed": data.get("stemUsed"),
        "bleedFilteredCount": data.get("bleedFilteredCount"),
        "ensemble": data.get("ensemble"),
        "elapsedSec": data.get("elapsedSec"),
        "device": data.get("device"),
        "caps": caps,
        "stitchedChunks": len(data.get("chunks") or []) if data.get("chunks") else None,
        "seams": data.get("seams") or None,
    }


def store_merged_score(job_id: str, merged_data: dict):
    with _lock:
        _store[job_id] = merged_data
    return summarize_score(job_id, merged_data)


_jobs = tj.JobManager(fetch_score_assets, store_merged_score)
_local_jobs = le.LocalJobManager(store_merged_score)

YT_COOKIES_FILE = os.path.join(HERE, "yt_cookies.txt")
YT_CONFIG_FILE = os.path.join(HERE, "yt_config.json")
ALLOWED_BROWSERS = {"edge", "chrome", "firefox", "brave", "opera", "vivaldi", "chromium"}


def yt_auth_info():
    cfg = {}
    if os.path.exists(YT_CONFIG_FILE):
        try:
            cfg = json.load(open(YT_CONFIG_FILE, "r", encoding="utf-8"))
        except Exception:
            cfg = {}
    has_file = os.path.exists(YT_COOKIES_FILE) and os.path.getsize(YT_COOKIES_FILE) > 20
    lines = 0
    if has_file:
        try:
            with open(YT_COOKIES_FILE, "r", encoding="utf-8", errors="replace") as f:
                lines = sum(1 for ln in f if ln.strip() and not ln.lstrip().startswith("#"))
        except Exception:
            lines = 0
    mode = cfg.get("mode") or ("cookies_file" if has_file else "none")
    if mode == "cookies_file" and not has_file:
        mode = "none"
    browser = cfg.get("browser") if mode == "browser" else ""
    return {
        "mode": mode,
        "browser": browser,
        "hasCookiesFile": has_file,
        "cookieCount": lines,
        "connected": mode in ("cookies_file", "browser"),
    }


def save_yt_auth(body: dict):
    mode = (body.get("mode") or "none").strip().lower()
    if mode == "none":
        for p in (YT_COOKIES_FILE, YT_CONFIG_FILE):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
        return yt_auth_info()
    if mode == "browser":
        br = (body.get("browser") or "").strip().lower()
        if br not in ALLOWED_BROWSERS:
            raise ValueError(f"Unsupported browser '{br}'. Choose one of: {', '.join(sorted(ALLOWED_BROWSERS))}")
        with open(YT_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump({"mode": "browser", "browser": br}, f)
        return yt_auth_info()
    if mode == "cookies_file":
        raw = (body.get("cookies") or "").strip()
        if not raw:
            raise ValueError("Paste or upload your YouTube cookies.txt first.")
        # Normalize Netscape header if missing
        valid_lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if not valid_lines:
            raise ValueError("No cookie entries found. Export cookies in Netscape cookies.txt format.")
        if not raw.startswith("# Netscape HTTP Cookie File") and not raw.startswith("# HTTP Cookie File"):
            raw = "# Netscape HTTP Cookie File\n" + raw
        with open(YT_COOKIES_FILE, "w", encoding="utf-8") as f:
            f.write(raw + "\n")
        with open(YT_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump({"mode": "cookies_file"}, f)
        return yt_auth_info()
    raise ValueError("Invalid mode (expected 'browser', 'cookies_file', or 'none').")


def find_musescore():
    """Locate a MuseScore 4/3 CLI binary, if present (preferred .mscz/.mscx converter)."""
    cands = [
        r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe",
        r"C:\Program Files\MuseScore 4\bin\MuseScore4.cmd",
        r"C:\Program Files\MuseScore 3\bin\MuseScore3.exe",
    ]
    for c in cands:
        if os.path.exists(c):
            return c
    for name in ("MuseScore4", "mscore4", "musescore4", "mscore", "musescore"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _musescore_run(exe, args, timeout_s):
    """Run the MuseScore CLI; True iff it exited cleanly."""
    try:
        r = subprocess.run([exe] + args, timeout=timeout_s,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return r.returncode == 0
    except Exception:
        return False


_cli_ok = None  # tri-state cache: None = untested, True/False = probe result


def musescore_cli_available():
    """Probe via `--score-meta` on a real 4-note MIDI (exit code = healthy CLI)."""
    global _cli_ok
    if _cli_ok is None:
        exe = find_musescore()
        if not exe:
            _cli_ok = False
            return False
        try:
            with tempfile.TemporaryDirectory() as td:
                mid = os.path.join(td, "probe.mid")
                open(mid, "wb").write(_PROBE_MIDI)
                _cli_ok = _musescore_run(exe, ["--score-meta", mid], 30)
        except Exception:
            _cli_ok = False
    return _cli_ok


# minimal valid single-note SMF (format 0, 1 track, PPQ 480: note C4 on/off)
def _make_probe_midi():
    def vlq(v):
        out = bytearray()
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                out.insert(0, b | 0x80)
            else:
                out.insert(0, b)
                return bytes(out)

    trk = bytearray()
    trk += vlq(0) + b"\xFF\x51\x03\x07\xA1\x20"       # tempo 120
    trk += vlq(0) + b"\xC0\x00"                        # program 0
    trk += vlq(0) + b"\x90\x3C\x64"                    # note on C4
    trk += vlq(480) + b"\x80\x3C\x00"                  # note off (half second)
    trk += vlq(0) + b"\xFF\x2F\x00"                    # end of track
    head = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
    return head + b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)


_PROBE_MIDI = _make_probe_midi()


def _export_via_musescore(musicxml_str: str, stem: str, ext: str):
    """Native conversion via MuseScore CLI to .mscz or .mscx; returns bytes or None."""
    if not musescore_cli_available():
        return None
    exe = find_musescore()
    try:
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, stem + ".musicxml")
            dst = os.path.join(td, stem + "." + ext)
            with open(src, "w", encoding="utf-8") as f:
                f.write(musicxml_str)
            ok = _musescore_run(exe, ["-o", dst, src], 120)
            if ok and os.path.exists(dst) and os.path.getsize(dst) > 500:
                with open(dst, "rb") as f:
                    return f.read()
    except Exception:
        return None
    return None


def mscz_via_musescore(musicxml_str: str, stem: str):
    return _export_via_musescore(musicxml_str, stem, "mscz")


def mscx_via_musescore(musicxml_str: str, stem: str):
    return _export_via_musescore(musicxml_str, stem, "mscx")


def mp3_via_musescore(midi_bytes: bytes, stem: str):
    """High-quality render (MuseScore SoundFont) of the transcription MIDI."""
    if not musescore_cli_available():
        return None
    exe = find_musescore()
    try:
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, stem + ".mid")
            dst = os.path.join(td, stem + ".mp3")
            with open(src, "wb") as f:
                f.write(midi_bytes)
            ok = _musescore_run(exe, ["-o", dst, src], 180)
            if ok and os.path.exists(dst) and os.path.getsize(dst) > 10000:
                with open(dst, "rb") as f:
                    return f.read()
    except Exception:
        return None
    return None


class Handler(BaseHTTPRequestHandler):
    server_version = "SongscriptionDL/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (self.address_string(), fmt % args))

    # ------------- helpers -------------
    def _send(self, code, body, ctype="text/plain; charset=utf-8", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    # ------------- routing -------------
    def do_GET(self):
        u = urlparse(self.path)
        parts = [p for p in u.path.split("/") if p]

        if u.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
            return

        if parts[:2] == ["auth", "oauth"] and len(parts) == 3:
            provider = parts[2].lower()
            try:
                redir = f"http://{HOST}:{PORT}/auth/callback"
                url = sgauth.oauth_url(provider, redir)
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            self.send_response(302)
            self.send_header("Location", url)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return

        if parts == ["auth", "callback"]:
            qs = parse_qs(u.query)
            err = (qs.get("error_description") or qs.get("error") or [""])[0]
            code = (qs.get("code") or [""])[0]
            if err:
                return self._send(400, f"<!doctype html><meta charset=utf-8><body style='font-family:system-ui;background:#0e1116;color:#ff8b8b;padding:24px'><h3>Sign-in error</h3><p>{err}</p></body>".encode(), "text/html; charset=utf-8")
            if code:
                try:
                    sgauth.exchange_pkce(code)
                    with _lock:
                        _store.clear()
                    html = ("<!doctype html><meta charset=utf-8><body style='font-family:system-ui;background:#0e1116;color:#7ee2a8;padding:24px'>"
                            "<h3>Signed in to Songscription</h3><p>You can close this window.</p>"
                            "<script>if(window.opener){window.opener.postMessage({type:'sg-auth-ok'},'*');window.close();}else{location.href='/';}</script></body>")
                    return self._send(200, html.encode(), "text/html; charset=utf-8")
                except Exception as e:
                    return self._send(400, f"<!doctype html><meta charset=utf-8><body style='font-family:system-ui;background:#0e1116;color:#ff8b8b;padding:24px'><h3>Sign-in failed</h3><p>{e}</p></body>".encode(), "text/html; charset=utf-8")
            # Implicit flow (#access_token=...&refresh_token=...)
            html = (
                "<!doctype html><meta charset=utf-8><body style='font-family:system-ui;background:#0e1116;color:#e8edf4;padding:24px'>"
                "<p id=m>Completing sign-in…</p><script>"
                "(async()=>{"
                "const p=new URLSearchParams(location.hash.replace(/^#/,''));"
                "const at=p.get('access_token'),rt=p.get('refresh_token');"
                "if(!at&&!rt){document.getElementById('m').textContent='No tokens received in callback.';return;}"
                "const r=await fetch('/api/auth/callback',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({access_token:at||'',refresh_token:rt||''})});"
                "if(r.ok){if(window.opener){window.opener.postMessage({type:'sg-auth-ok'},'*');window.close();}else{location.href='/';}}"
                "else{const j=await r.json().catch(()=>({}));document.getElementById('m').textContent='Sign-in failed: '+(j.error||r.status);}"
                "})();</script></body>"
            )
            return self._send(200, html.encode(), "text/html; charset=utf-8")

        if parts[:1] == ["api"]:
            if parts[1:] == ["health"]:
                self._json({"ok": True, "audio": AUDIO_OK,
                            "musescore": bool(find_musescore()),
                            "localEngine": le.engine_info(),
                            "auth": sgauth.session_info()})
                return
            if parts[1:] == ["auth"]:
                self._json(sgauth.session_info())
                return
            if parts[1:] == ["yt-auth"]:
                self._json(yt_auth_info())
                return
            if parts[1:] == ["limits"]:
                try:
                    lim = tj.get_transcription_limits()
                except Exception as e:
                    return self._json({"error": str(e)}, 502)
                self._json({
                    "limits": lim,
                    "instruments": tj.INSTRUMENTS,
                    "difficulties": tj.DIFFICULTIES,
                })
                return
            if len(parts) == 4 and parts[1:3] == ["transcribe", "status"]:
                jid = parts[3]
                job = _local_jobs.get_job(jid) if jid.startswith("loc-") else _jobs.get_job(jid)
                if not job:
                    return self._json({"error": "job not found"}, 404)
                return self._json(job)
            return self._json({"error": "unknown endpoint"}, 404)

        # /download/<uuid_or_job_id>/<fmt>
        if parts[:1] == ["download"] and len(parts) == 3:
            sid, fmt = parts[1], parts[2]
            is_job = bool(JOB_ID_RE.fullmatch(sid))
            if not is_job and not UUID_RE.fullmatch("scores/" + sid):
                return self._json({"error": "invalid score id"}, 400)
            try:
                if is_job:
                    with _lock:
                        data = _store.get(sid)
                    if not data:
                        return self._json({"error": "stitched job not found in memory (restart cleared it)"}, 404)
                else:
                    data = prepare(sid)
            except urllib.error.HTTPError as e:
                return self._json({"error": f"Songscription HTTP {e.code} – "
                                            f"check the link / connection"}, 502)
            except Exception as e:
                return self._json({"error": f"prepare failed: {e}"}, 500)

            fname_base = re.sub(r"[^A-Za-z0-9 _\-\.()&]", "_", data["title"])[:80] or "score"

            if fmt == "midi":
                mb = data.get("midi")
                if not mb:
                    return self._json({"error": "MIDI not available for this score"}, 404)
                return self._send(200, mb, "audio/midi",
                                  {"Content-Disposition": f'attachment; filename="{fname_base}.mid"'})

            if fmt == "score-midi":
                mb = data.get("score_midi")
                if not mb:
                    return self._json({"error": "Score MIDI not available for this score"}, 404)
                return self._send(200, mb, "audio/midi",
                                  {"Content-Disposition": f'attachment; filename="{fname_base} (score).mid"'})

            if fmt == "musicxml":
                if not data.get("musicxml"):
                    return self._json({"error": "MusicXML not derivable for this score"}, 404)
                return self._send(200, data["musicxml"].encode("utf-8"),
                                  "application/vnd.recordare.musicxml+xml",
                                  {"Content-Disposition": f'attachment; filename="{fname_base}.musicxml"'})

            if fmt == "mscz":
                if not data.get("model") and not data.get("musicxml"):
                    return self._json({"error": "mscz not derivable for this score"}, 404)
                stem = re.sub(r"[^A-Za-z0-9_\-]", "_", fname_base) or "score"
                mscz = mscz_via_musescore(data["musicxml"], stem) if data.get("musicxml") else None
                source = "MuseScore CLI"
                if mscz is None:
                    if not data.get("model"):
                        return self._json({"error": "MSCZ requires MuseScore 4 CLI for local engine scores"}, 500)
                    mscz = ic.wrap_mscz(ic.model_to_mscx(data["model"]), inner_name=stem)
                    source = "built-in writer"
                return self._send(200, mscz, "application/x-musescore",
                                  {"Content-Disposition": f'attachment; filename="{fname_base}.mscz"',
                                   "X-Converted-By": source})

            if fmt == "mscx":
                if not data.get("model") and not data.get("musicxml"):
                    return self._json({"error": "mscx not derivable for this score"}, 404)
                stem = re.sub(r"[^A-Za-z0-9_\-]", "_", fname_base) or "score"
                mscx = mscx_via_musescore(data["musicxml"], stem) if data.get("musicxml") else None
                source = "MuseScore CLI"
                if mscx is None:
                    if not data.get("model"):
                        return self._json({"error": "MSCX requires MuseScore 4 CLI for local engine scores"}, 500)
                    mscx = ic.model_to_mscx(data["model"]).encode("utf-8")
                    source = "built-in writer"
                return self._send(200, mscx, "application/xml; charset=utf-8",
                                  {"Content-Disposition": f'attachment; filename="{fname_base}.mscx"',
                                   "X-Converted-By": source})

            if fmt == "piano-stem":
                sp = data.get("piano_stem_path")
                if not sp or not os.path.exists(sp):
                    return self._json({"error": "Isolated piano stem not available for this track"}, 404)
                with open(sp, "rb") as f:
                    blob = f.read()
                return self._send(200, blob, "audio/mpeg",
                                  {"Content-Disposition": f'attachment; filename="{fname_base} (piano stem).mp3"'})

            if fmt == "song-mp3":
                lp = data.get("orig_audio_path")
                if lp and os.path.exists(lp):
                    with open(lp, "rb") as f:
                        blob = f.read()
                    return self._send(200, blob, "audio/mpeg",
                                      {"Content-Disposition": f'attachment; filename="{fname_base} (original).mp3"'})
                url = data.get("orig_audio_url")
                if not url:
                    return self._json({"error": "Original audio not available for this score"}, 404)
                try:
                    s = sgauth.get_session()
                    req = urllib.request.Request(url, headers={
                        "apikey": sgauth.ANON_KEY,
                        "authorization": f"Bearer {s['access_token']}"})
                    with urllib.request.urlopen(req, timeout=180) as r:
                        blob = r.read()
                except urllib.error.HTTPError as e:
                    if e.code == 401:
                        sgauth.get_session(force_refresh=True)
                        return self._json({"error": "Session expired, please try again"}, 503)
                    return self._json({"error": f"audio fetch HTTP {e.code}"}, 502)
                return self._send(200, blob, "audio/mpeg",
                                  {"Content-Disposition": f'attachment; filename="{fname_base} (original).mp3"'})

            if fmt == "mp3":
                mb = data.get("midi")
                if not mb:
                    return self._json({"error": "MP3 needs the MIDI source (unavailable)"}, 404)
                stem = re.sub(r"[^A-Za-z0-9_\-]", "_", fname_base) or "score"
                # preferred: MuseScore SoundFont render (much better piano)
                mp3 = mp3_via_musescore(mb, stem)
                if mp3:
                    return self._send(200, mp3, "audio/mpeg",
                                      {"Content-Disposition": f'attachment; filename="{fname_base}.mp3"',
                                       "X-Rendered-By": "MuseScore"})
                if not AUDIO_OK:
                    return self._json({"error": "MP3 needs MuseScore CLI or numpy+lameenc"}, 500)
                try:
                    # align raw-performance timing to the notated score length
                    scale = 1.0
                    if data.get("model") is not None:
                        rq = pianosynth.raw_quarters(mb)
                        nq = float(data["model"].end) * 4
                        if rq and nq > 0:
                            scale = nq / rq
                    mp3, dur = pianosynth.synth_mp3(mb, bpm_scale=scale)
                except Exception as e:
                    return self._json({"error": f"synth failed: {e}"}, 500)
                return self._send(200, mp3, "audio/mpeg",
                                  {"Content-Disposition": f'attachment; filename="{fname_base}.mp3"',
                                   "X-Rendered-By": "builtin-synth"})

            return self._json({"error": "unknown format"}, 400)

        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/auth/login":
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln) or b"{}")
            except Exception:
                return self._json({"error": "bad request body"}, 400)
            try:
                if body.get("cookie"):
                    info = sgauth.login_cookie(body["cookie"])
                else:
                    info = sgauth.login_password(body.get("email", ""), body.get("password", ""))
            except ValueError as e:
                return self._json({"error": str(e)}, 401)
            except Exception as e:
                return self._json({"error": f"Sign-in failed: {e}"}, 502)
            with _lock:
                _store.clear()
            return self._json(info)

        if u.path == "/api/auth/callback":
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln) or b"{}")
                info = sgauth.login_tokens(body.get("access_token", ""), body.get("refresh_token", ""))
            except ValueError as e:
                return self._json({"error": str(e)}, 401)
            except Exception as e:
                return self._json({"error": f"OAuth callback failed: {e}"}, 502)
            with _lock:
                _store.clear()
            return self._json(info)

        if u.path == "/api/auth/otp":
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln) or b"{}")
                res = sgauth.send_otp(body.get("email", ""))
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            except Exception as e:
                return self._json({"error": f"Failed to send code: {e}"}, 502)
            return self._json(res)

        if u.path == "/api/auth/verify":
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln) or b"{}")
                info = sgauth.verify_otp(body.get("email", ""), body.get("token", ""))
            except ValueError as e:
                return self._json({"error": str(e)}, 401)
            except Exception as e:
                return self._json({"error": f"Verification failed: {e}"}, 502)
            with _lock:
                _store.clear()
            return self._json(info)

        if u.path == "/api/auth/logout":
            info = sgauth.logout()
            with _lock:
                _store.clear()
            return self._json(info)

        if u.path == "/api/yt-auth":
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln) or b"{}")
                info = save_yt_auth(body)
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            except Exception as e:
                return self._json({"error": f"Failed to save YouTube auth: {e}"}, 500)
            return self._json(info)

        if u.path == "/api/yt-auth/test":
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln) or b"{}") if ln > 0 else {}
                test_url = (body.get("url") or "https://www.youtube.com/watch?v=4Tr0otuiQuU").strip()
                res = le.inspect_any_url(test_url, timeout=30)
                return self._json({"ok": True, "title": res.get("title"), "duration": res.get("duration")})
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 400)

        if u.path == "/api/inspect-link":
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln) or b"{}")
            except Exception:
                return self._json({"error": "bad request body"}, 400)
            url = (body.get("url") or "").strip()
            info = tj.detect_link(url)
            loc_eng = le.engine_info()
            if info["kind"] == "empty":
                return self._json({"error": "Paste a YouTube, Spotify, SoundCloud, TikTok, Instagram, any music URL, or Songscription link."}, 400)
            if info["kind"] == "songscription":
                return self._json({"kind": "songscription", "score_id": info["score_id"], "url": url})

            if info["kind"] == "unknown":
                if not loc_eng["available"]:
                    return self._json({"error": "Unsupported link. Install the local piano engine (app/.engine) for Spotify, SoundCloud, and other URLs."}, 400)
                if not re.match(r"^(https?://|spotify:)", url, re.I):
                    return self._json({"error": "Link must start with http://, https://, or spotify:"}, 400)
                try:
                    umeta = le.inspect_any_url(url)
                except Exception as e:
                    return self._json({"error": f"Could not read link: {e}"}, 400)
                return self._json({
                    "kind": umeta.get("kind", "universal"),
                    "source": "LOCAL",
                    "platform": umeta.get("platform", "Web Audio"),
                    "url": umeta.get("url") or url,
                    "title": umeta.get("title") or "Piano Track",
                    "duration": umeta.get("duration"),
                    "thumbnail": umeta.get("thumbnail"),
                    "note": umeta.get("note"),
                    "localOnly": True,
                    "localEngine": loc_eng,
                    "instruments": tj.INSTRUMENTS,
                    "difficulties": tj.DIFFICULTIES,
                })

            meta = {"title": f"{info['platform_name']} Audio", "duration": None, "thumbnail": None}
            if info["kind"] == "youtube":
                meta = tj.fetch_youtube_metadata(info["url"], info.get("video_id", ""))

            try:
                lim = tj.get_transcription_limits()
                rec = lim["recommended"]
            except Exception:
                rec = {
                    "transcription_type": "free",
                    "max_transcription_length": 30,
                    "max_youtube_length": 900,
                    "remaining_count": -1,
                    "limit_description": "Free tier (fallback)",
                }

            max_len = float(rec.get("max_transcription_length") or 30)
            dur = meta.get("duration")
            segs = stitch.plan_segments(dur, max_len) if dur else []
            return self._json({
                "kind": info["kind"],
                "source": info["source"],
                "platform": info["platform_name"],
                "url": info["url"],
                "title": meta["title"],
                "duration": dur,
                "thumbnail": meta.get("thumbnail"),
                "localOnly": False,
                "localEngine": loc_eng,
                "tier": {
                    "type": rec.get("transcription_type", "free"),
                    "maxChunkSeconds": max_len,
                    "maxYoutubeSeconds": rec.get("max_youtube_length", 900),
                    "remainingCount": rec.get("remaining_count", -1),
                    "description": rec.get("limit_description", ""),
                },
                "segments": segs,
                "instruments": tj.INSTRUMENTS,
                "difficulties": tj.DIFFICULTIES,
            })

        if u.path == "/api/transcribe/start":
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln) or b"{}")
            except Exception:
                return self._json({"error": "bad request body"}, 400)
            url = (body.get("url") or "").strip()
            engine = (body.get("engine") or "local").strip().lower()
            settings = body.get("settings") or {}
            title = (body.get("title") or "").strip()

            if engine == "local":
                if not url:
                    return self._json({"error": "Missing URL."}, 400)
                platform = (body.get("platform") or "Web Audio").strip()
                try:
                    job = _local_jobs.start_job(
                        url=url,
                        title=title or f"{platform} Track",
                        platform=platform,
                        settings=settings,
                    )
                except Exception as e:
                    return self._json({"error": str(e)}, 500)
                return self._json(job)

            info = tj.detect_link(url)
            if info["kind"] not in ("youtube", "instagram", "tiktok"):
                return self._json({"error": "Songscription Cloud only supports YouTube, Instagram, and TikTok links. Use the Local Piano Engine for Spotify, SoundCloud, and other sources."}, 400)
            title = title or f"{info['platform_name']} Track"
            duration = body.get("duration")
            if duration is not None:
                try:
                    duration = float(duration)
                except (TypeError, ValueError):
                    duration = None
            try:
                lim = tj.get_transcription_limits()
                rec = lim["recommended"]
            except Exception:
                rec = {"transcription_type": "free", "max_transcription_length": 30}
            max_len = float(rec.get("max_transcription_length") or 30)
            tier_label = f"{rec.get('transcription_type', 'free')} ({int(max_len)}s/chunk)"
            job = _jobs.start_job(
                url=info["url"],
                title=title,
                source=info["source"],
                duration=duration,
                max_chunk_seconds=max_len,
                settings=settings,
                tier_label=tier_label,
            )
            return self._json(job)

        if u.path == "/api/transcribe/upload":
            if not le.engine_info()["available"]:
                return self._json({"error": "Local piano engine is not installed (app/.engine missing)."}, 500)
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                if ln <= 0 or ln > 250 * 1024 * 1024:
                    return self._json({"error": "Upload must be between 1 byte and 250 MB."}, 400)
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename") or "upload.mp3")
                safe_name = re.sub(r"[^A-Za-z0-9 _\-\.()]", "_", os.path.basename(raw_name))[:120] or "upload.mp3"
                qs = parse_qs(u.query)
                title = (qs.get("title") or [os.path.splitext(safe_name)[0]])[0].strip() or "Uploaded Piano Track"
                settings = {
                    "stemMode": (qs.get("stemMode") or ["auto"])[0],
                    "bleedFilter": (qs.get("bleedFilter") or ["auto"])[0],
                    "quality": (qs.get("quality") or ["max"])[0],
                    "timeSig": (qs.get("timeSig") or ["auto"])[0],
                    "keySig": (qs.get("keySig") or ["auto"])[0],
                    "allowTriplets": (qs.get("allowTriplets") or ["1"])[0] != "0",
                    "allow32nd": (qs.get("allow32nd") or ["0"])[0] == "1",
                    "pedalFill": (qs.get("pedalFill") or ["1"])[0] != "0",
                    "pedalClean": (qs.get("pedalClean") or ["1"])[0] != "0",
                }
                up_dir = os.path.join(le.JOBS_ROOT, "_uploads")
                os.makedirs(up_dir, exist_ok=True)
                ext = os.path.splitext(safe_name)[1] or ".audio"
                dst = os.path.join(up_dir, f"up_{os.getpid()}_{int(time.time()*1000)}{ext}")
                rem = ln
                with open(dst, "wb") as f:
                    while rem > 0:
                        chunk = self.rfile.read(min(rem, 1024 * 1024))
                        if not chunk:
                            break
                        f.write(chunk)
                        rem -= len(chunk)
                job = _local_jobs.start_job(
                    file_path=dst,
                    title=title,
                    platform="Local File",
                    settings=settings,
                )
                return self._json(job)
            except Exception as e:
                return self._json({"error": f"Upload failed: {e}"}, 500)

        if u.path.startswith("/api/transcribe/cancel/"):
            jid = u.path.rsplit("/", 1)[-1]
            ok = _local_jobs.cancel_job(jid) if jid.startswith("loc-") else _jobs.cancel_job(jid)
            return self._json({"ok": ok}, 200 if ok else 404)

        if u.path == "/api/prepare":
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln) or b"{}")
            except Exception:
                return self._json({"error": "bad request body"}, 400)
            url = (body.get("url") or "").strip()
            m = UUID_RE.search(url)
            if not m:
                m_sg = tj.SG_SCORE_RE.search(url)
                if m_sg:
                    sid = m_sg.group(1).lower()
                else:
                    return self._json({"error": "Link does not look like songscription.ai/scores/... "
                                                "(expected a score UUID)."}, 400)
            else:
                sid = m.group(1).lower()
            try:
                data = prepare(sid)
            except urllib.error.HTTPError as e:
                return self._json({"error": f"Songscription returned HTTP {e.code}"}, 502)
            except Exception as e:
                return self._json({"error": f"Download failed: {e}"}, 500)

            return self._json(summarize_score(sid, data))
        return self._json({"error": "unknown endpoint"}, 404)


def main():
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    le_info = le.engine_info()
    print(f"SongscriptionDL running:  http://{HOST}:{PORT}")
    print(f"  MP3 engine: {'OK' if AUDIO_OK else 'missing numpy/lameenc (pip install numpy lameenc)'}")
    print(f"  MuseScore CLI: {find_musescore() or 'not found (own .mscz writer will be used)'}")
    if le_info["available"]:
        dev = f"CUDA ({le_info['gpu']})" if le_info["cuda"] else "CPU"
        print(f"  Local Piano Engine (BS-RoFormer 6-stem + Transkun V2 + Beat This!): OK — {dev}")
    else:
        print("  Local Piano Engine: not installed (app/.engine missing)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("bye")


if __name__ == "__main__":
    main()
