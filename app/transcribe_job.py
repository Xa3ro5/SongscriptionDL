#!/usr/bin/env python3
"""Songscription transcription API client, YouTube/social link resolver,
dynamic tier-aware chunk scheduler, and background job manager.

Communicates directly with:
  - https://api.playanything.com/v1  (Songscription transcription backend)
  - https://idyyvscbgssdnwfqaufc.supabase.co  (upload_attempts tracker)
  - https://www.youtube.com  (title & duration metadata)

Stdlib only.
"""

from datetime import datetime, timezone
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import inscript_convert as ic
import sgauth
import stitch

API_BASE = "https://api.playanything.com/v1"
CLIENT_PRODUCT = "songscription"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

# Matches Songscription's exact instrument IDs
INSTRUMENTS = [
    {"id": "piano", "label": "Piano", "supportsCover": True, "supportsFingerings": True, "supportsLyrics": False},
    {"id": "guitar", "label": "Acoustic Guitar", "supportsCover": True, "supportsFingerings": False, "supportsLyrics": False},
    {"id": "bass_guitar", "label": "Bass Guitar", "supportsCover": True, "supportsFingerings": False, "supportsLyrics": False},
    {"id": "bass", "label": "Double Bass", "supportsCover": True, "supportsFingerings": False, "supportsLyrics": False},
    {"id": "violin", "label": "Violin", "supportsCover": True, "supportsFingerings": False, "supportsLyrics": False},
    {"id": "flute", "label": "Flute", "supportsCover": True, "supportsFingerings": False, "supportsLyrics": False},
    {"id": "saxophone", "label": "Tenor Sax", "supportsCover": True, "supportsFingerings": False, "supportsLyrics": False},
    {"id": "trumpet", "label": "Trumpet", "supportsCover": True, "supportsFingerings": False, "supportsLyrics": False},
    {"id": "drums", "label": "Drums", "supportsCover": True, "supportsFingerings": False, "supportsLyrics": False},
    {"id": "vocals", "label": "Vocals", "supportsCover": True, "supportsFingerings": False, "supportsLyrics": True},
    {"id": "piano_vocal", "label": "Piano + Vocals", "supportsCover": True, "supportsFingerings": True, "supportsLyrics": True},
    {"id": "lead_sheet", "label": "Lead Sheet", "supportsCover": True, "supportsFingerings": False, "supportsLyrics": True},
    {"id": "piano_accompaniment", "label": "Piano Accompaniment", "supportsCover": False, "supportsFingerings": True, "supportsLyrics": False},
    {"id": "multitrack", "label": "Multi-Instrument", "supportsCover": False, "supportsFingerings": False, "supportsLyrics": False},
]

DIFFICULTIES = [
    {"value": 0, "label": "Adaptive (Auto)", "desc": "Matches the original piece complexity"},
    {"value": 1, "label": "Beginner-Intermediate", "desc": "Simplified playable arrangement"},
    {"value": 3, "label": "Intermediate", "desc": "Balanced chords and melody"},
    {"value": 5, "label": "Intermediate-Advanced", "desc": "Richer harmonies and voicings"},
    {"value": 7, "label": "Advanced", "desc": "Full detail and complex passages"},
]

YT_ID_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?.*?v=|shorts/|embed/|live/)|youtu\.be/|music\.youtube\.com/watch\?.*?v=)([A-Za-z0-9_-]{11})"
)
SG_SCORE_RE = re.compile(
    r"songscription\.ai/(?:scores|transcribe|t)/([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)


# ---------------------------------------------------------------------------
# Link detection & metadata fetching
# ---------------------------------------------------------------------------

def detect_link(url: str):
    """Classify a pasted URL as songscription, youtube, instagram, tiktok, or unknown."""
    u = (url or "").strip()
    if not u:
        return {"kind": "empty", "url": ""}

    m_sg = SG_SCORE_RE.search(u)
    if m_sg:
        return {"kind": "songscription", "score_id": m_sg.group(1).lower(), "url": u}

    m_yt = YT_ID_RE.search(u)
    if m_yt:
        vid = m_yt.group(1)
        return {
            "kind": "youtube",
            "source": "YOUTUBE",
            "video_id": vid,
            "url": f"https://www.youtube.com/watch?v={vid}",
            "platform_name": "YouTube",
        }

    low = u.lower()
    if "instagram.com/" in low or "instagr.am/" in low:
        return {"kind": "instagram", "source": "INSTAGRAM", "url": u, "platform_name": "Instagram"}
    if "tiktok.com/" in low or "vm.tiktok.com/" in low:
        return {"kind": "tiktok", "source": "TIKTOK", "url": u, "platform_name": "TikTok"}

    return {"kind": "unknown", "url": u}


def fetch_youtube_metadata(canonical_url: str, video_id: str = ""):
    """Fetch YouTube title and exact duration in seconds using stdlib only."""
    title = None
    duration = None
    thumbnail = f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg" if video_id else None

    # 1. Watch page -> ytInitialPlayerResponse.videoDetails
    try:
        req = urllib.request.Request(
            canonical_url,
            headers={
                "User-Agent": UA,
                "Accept-Language": "en-US,en;q=0.9",
                "Cookie": "CONSENT=YES+cb",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            html = r.read().decode("utf-8", "replace")

        m_len = re.search(r'"lengthSeconds"\s*:\s*"(\d+)"', html)
        if m_len:
            duration = int(m_len.group(1))
        m_title = re.search(r'"videoDetails"\s*:\s*\{[^}]*?"title"\s*:\s*"((?:[^"\\]|\\.)*)"', html)
        if m_title:
            title = json.loads('"' + m_title.group(1) + '"')
    except Exception:
        pass

    # 2. Fallback to oEmbed for title if needed
    if not title:
        try:
            oembed_url = "https://www.youtube.com/oembed?format=json&url=" + urllib.parse.quote(canonical_url, safe="")
            req = urllib.request.Request(oembed_url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=10) as r:
                j = json.loads(r.read().decode("utf-8", "replace"))
                title = j.get("title")
                if not thumbnail and j.get("thumbnail_url"):
                    thumbnail = j["thumbnail_url"]
        except Exception:
            pass

    return {
        "title": title or (f"YouTube Video ({video_id})" if video_id else "YouTube Audio"),
        "duration": duration,
        "thumbnail": thumbnail,
    }


# ---------------------------------------------------------------------------
# Songscription v1 & Supabase API helpers
# ---------------------------------------------------------------------------

def _v1_request(method: str, path: str, payload=None, timeout=55):
    """Call https://api.playanything.com/v1/<path> with Bearer auth and auto-refresh."""
    def _once():
        s = sgauth.get_session()
        headers = {
            "Authorization": f"Bearer {s['access_token']}",
            "x-client-product": CLIENT_PRODUCT,
            "Accept": "application/json",
            "User-Agent": UA,
        }
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(API_BASE + path, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return json.loads(raw.decode("utf-8", "replace")) if raw else {}

    try:
        return _once()
    except urllib.error.HTTPError as e:
        if e.code == 401:
            sgauth.get_session(force_refresh=True)
            return _once()
        body_txt = e.read().decode("utf-8", "replace")
        try:
            err_j = json.loads(body_txt)
        except Exception:
            err_j = {"error": body_txt or f"HTTP {e.code}"}
        raise RuntimeError(f"Songscription API HTTP {e.code}: {err_j.get('error') or err_j.get('message') or err_j.get('code') or body_txt[:200]}") from e


def get_transcription_limits():
    """Fetch the current user's Songscription tier & max chunk length dynamically."""
    res = _v1_request("GET", "/me/transcription-limits", timeout=20)
    opts = res.get("available_options") or []
    rec = res.get("recommended")
    if not rec:
        rec = next((o for o in opts if o.get("remaining_count", 0) > 0 or o.get("remaining_count") == -1),
                   opts[0] if opts else None)
    if not rec:
        rec = {
            "transcription_type": "free",
            "max_transcription_length": 30,
            "max_audio_length": 1200,
            "max_youtube_length": 900,
            "remaining_count": -1,
            "limit_description": "Free tier",
        }
    return {
        "user_id": res.get("user_id"),
        "recommended": rec,
        "available_options": opts,
    }


def _supabase_rest(method: str, path: str, payload=None, extra_headers=None):
    """Call Supabase PostgREST with the active user session."""
    def _once():
        s = sgauth.get_session()
        headers = {
            "apikey": sgauth.ANON_KEY,
            "Authorization": f"Bearer {s['access_token']}",
            "Content-Type": "application/json",
            "User-Agent": UA,
        }
        if extra_headers:
            headers.update(extra_headers)
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(sgauth.SUPABASE_URL + "/rest/v1" + path,
                                     data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read()
            return json.loads(raw.decode("utf-8", "replace")) if raw else None

    try:
        return _once()
    except urllib.error.HTTPError as e:
        if e.code == 401:
            sgauth.get_session(force_refresh=True)
            return _once()
        body_txt = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"Supabase upload_attempts HTTP {e.code}: {body_txt[:200]}") from e


def _clean_song_name(display_name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9\-\s]", "", display_name or "song")
    s = re.sub(r"\s+", "-", s.strip())[:60] or "song"
    return s + ".mp3"


def resolve_instrument_id(instrument: str, mode: str) -> str:
    base = (instrument or "piano").strip()
    if mode == "cover" and not base.endswith("_cover"):
        info = next((x for x in INSTRUMENTS if x["id"] == base), None)
        if info and info.get("supportsCover"):
            return base + "_cover"
    return base


def submit_chunk_transcription(source: str, source_url: str, display_name: str,
                               settings: dict, crop_start: float, crop_end: float,
                               source_duration: float = None):
    """Register an upload_attempt and start a Songscription v1 transcription for one segment."""
    s = sgauth.get_session()
    user = s.get("user") or {}
    user_id = user.get("id")
    is_anon = bool(user.get("is_anonymous", not sgauth.session_info().get("loggedIn")))
    if not user_id:
        raise RuntimeError("No active Songscription user ID in session.")

    req_id = str(uuid.uuid4())
    instrument = resolve_instrument_id(settings.get("instrument", "piano"), settings.get("mode", "direct"))
    now_iso = datetime.now(timezone.utc).isoformat()
    song_name = _clean_song_name(display_name)

    # 1. Start attempt in Supabase upload_attempts
    _supabase_rest(
        "POST",
        "/upload_attempts?on_conflict=request_id",
        payload={
            "request_id": req_id,
            "state": "UPLOADING",
            "user_id": user_id,
            "source": source,
            "instrument": instrument,
            "song_name": song_name,
            "display_name": display_name,
            "source_url": source_url,
            "is_anonymous": is_anon,
            "updated_at": now_iso,
        },
        extra_headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
    )

    # 2. Mark uploaded
    _supabase_rest(
        "PATCH",
        f"/upload_attempts?request_id=eq.{req_id}",
        payload={
            "state": "UPLOADED",
            "folder_path": f"uploads/{user_id}/{req_id}",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        },
        extra_headers={"Prefer": "return=minimal"},
    )

    # 3. Start transcription via /v1/transcriptions
    body = {
        "request_id": req_id,
        "instrument": instrument,
        "crop_start_seconds": round(float(crop_start), 2),
        "crop_end_seconds": round(float(crop_end), 2),
    }
    ks = (settings.get("key_signature") or "").strip()
    if ks and ks.lower() != "auto":
        body["key_signature"] = ks
    ts = (settings.get("time_signature") or "").strip()
    if ts and ts.lower() != "auto":
        body["time_signature"] = ts
    diff = settings.get("difficulty_level")
    if diff is not None and diff != "":
        try:
            body["difficulty_level"] = int(diff)
        except (TypeError, ValueError):
            pass
    lm = (settings.get("lyrics_mode") or "").strip()
    if lm and lm != "none":
        body["lyrics_mode"] = lm
        if lm == "manual" and (settings.get("lyrics") or "").strip():
            body["lyrics"] = settings["lyrics"].strip()
    if settings.get("opens_with_fingerings"):
        body["opens_with_fingerings"] = True
    if source_duration is not None and source_duration > 0:
        body["source_duration_seconds"] = round(float(source_duration), 2)

    resp = _v1_request("POST", "/transcriptions", payload=body, timeout=55)
    return req_id, resp


def poll_transcription_status(request_id: str, cancel_event: threading.Event = None,
                              timeout_s: float = 360.0, poll_interval: float = 2.5):
    """Poll /v1/transcriptions/{request_id}/status until completed or failed."""
    deadline = time.time() + timeout_s
    last_state = "RECEIVED"
    while time.time() < deadline:
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("Cancelled by user")
        try:
            st = _v1_request("GET", f"/transcriptions/{request_id}/status", timeout=20)
            state = (st.get("state") or "").upper()
            last_state = state or last_state
            if state in ("SUCCESS", "COMPLETED", "DONE"):
                return state
            if state in ("FAILED", "ERROR", "CANCELLED", "REJECTED"):
                raise RuntimeError(f"Songscription transcription failed (state={state})")
        except RuntimeError as e:
            if "failed (state=" in str(e):
                raise
            # Transient polling error: retry until deadline
        time.sleep(poll_interval)
    raise RuntimeError(f"Timed out waiting for Songscription (last state={last_state})")


# ---------------------------------------------------------------------------
# Background Job Manager
# ---------------------------------------------------------------------------

class JobManager:
    """Manages active & completed chunked transcription jobs."""

    def __init__(self, fetch_assets_fn, store_merged_fn):
        self._fetch_assets = fetch_assets_fn
        self._store_merged = store_merged_fn
        self._jobs = {}
        self._lock = threading.Lock()

    def start_job(self, url: str, title: str, source: str, duration: float,
                  max_chunk_seconds: float, settings: dict, tier_label: str = ""):
        job_id = "job-" + uuid.uuid4().hex[:12]
        cancel_ev = threading.Event()

        if duration and duration > 0:
            segs = stitch.plan_segments(duration, max_chunk_seconds)
        else:
            # Unknown duration (e.g. Instagram/TikTok): start with first safe chunk,
            # then expand dynamically after chunk 0 reports source duration.
            safe_max = max(8.0, float(max_chunk_seconds) - min(1.5, float(max_chunk_seconds) * 0.05))
            segs = [{
                "index": 0,
                "start": 0.0,
                "end": round(safe_max, 2),
                "duration": round(safe_max, 2),
                "overlap_prev": 0.0,
                "overlap_next": 0.0,
            }]

        seg_states = [{
            "index": s["index"],
            "start": s["start"],
            "end": s["end"],
            "state": "pending",
            "request_id": None,
            "error": None,
        } for s in segs]

        job = {
            "id": job_id,
            "url": url,
            "title": title or "Songscription Track",
            "source": source,
            "duration": duration,
            "max_chunk_seconds": max_chunk_seconds,
            "tier_label": tier_label,
            "settings": dict(settings),
            "status": "running",
            "message": f"Starting transcription ({len(seg_states)} segment{'s' if len(seg_states) != 1 else ''})…",
            "progress": 0,
            "segments": seg_states,
            "result": None,
            "seams": [],
            "error": None,
            "created_at": time.time(),
            "_cancel": cancel_ev,
        }
        with self._lock:
            self._jobs[job_id] = job

        t = threading.Thread(target=self._run_job, args=(job_id,), daemon=True)
        t.start()
        return self.get_job(job_id)

    def get_job(self, job_id: str):
        with self._lock:
            j = self._jobs.get(job_id)
            if not j:
                return None
            return {k: v for k, v in j.items() if not k.startswith("_")}

    def cancel_job(self, job_id: str):
        with self._lock:
            j = self._jobs.get(job_id)
            if not j:
                return False
            j["_cancel"].set()
            if j["status"] == "running":
                j["status"] = "cancelled"
                j["message"] = "Cancelled."
            return True

    def _update(self, job_id: str, **kwargs):
        with self._lock:
            j = self._jobs.get(job_id)
            if j:
                j.update(kwargs)

    def _run_job(self, job_id: str):
        with self._lock:
            job = self._jobs[job_id]
            cancel_ev = job["_cancel"]

        completed_chunks = []
        idx = 0
        try:
            while True:
                with self._lock:
                    segs = job["segments"]
                    if idx >= len(segs):
                        break
                    seg = segs[idx]
                    total_n = len(segs)

                if cancel_ev.is_set():
                    self._update(job_id, status="cancelled", message="Cancelled by user.")
                    return

                seg["state"] = "submitting"
                self._update(
                    job_id,
                    message=f"Segment {idx + 1}/{total_n} ({seg['start']:.0f}s–{seg['end']:.0f}s): submitting to Songscription…",
                    progress=int((idx / max(1, total_n)) * 90),
                )

                part_title = job["title"] if total_n == 1 else f"{job['title']} (Part {idx + 1}/{total_n})"
                req_id, _ = submit_chunk_transcription(
                    source=job["source"],
                    source_url=job["url"],
                    display_name=part_title,
                    settings=job["settings"],
                    crop_start=seg["start"],
                    crop_end=seg["end"],
                    source_duration=job["duration"],
                )
                seg["request_id"] = req_id
                seg["state"] = "transcribing"
                self._update(
                    job_id,
                    message=f"Segment {idx + 1}/{total_n} ({seg['start']:.0f}s–{seg['end']:.0f}s): transcribing on Songscription…",
                    progress=int(((idx + 0.35) / max(1, total_n)) * 90),
                )

                poll_transcription_status(req_id, cancel_event=cancel_ev)

                seg["state"] = "downloading"
                self._update(
                    job_id,
                    message=f"Segment {idx + 1}/{total_n}: fetching transcription assets…",
                    progress=int(((idx + 0.8) / max(1, total_n)) * 90),
                )

                # Retry asset fetch briefly in case score-variants lags completion by 1-2s
                assets = None
                last_err = None
                for attempt in range(6):
                    try:
                        assets = self._fetch_assets(req_id)
                        if assets.get("midi") or assets.get("inscript"):
                            break
                    except Exception as e:
                        last_err = e
                    time.sleep(1.5)
                if not assets or (not assets.get("midi") and not assets.get("inscript")):
                    raise RuntimeError(f"Segment {idx + 1} completed but score assets were unavailable ({last_err or 'empty'})")

                model = None
                if assets.get("inscript") and isinstance(assets["inscript"].get("score"), dict):
                    show_fing = bool(job["settings"].get("opens_with_fingerings", True))
                    model = ic.build_from_score(assets["inscript"]["score"], title=part_title,
                                                show_fingerings=show_fing)

                completed_chunks.append({
                    "index": idx,
                    "request_id": req_id,
                    "crop_start": seg["start"],
                    "crop_end": seg["end"],
                    "midi": assets.get("midi"),
                    "model": model,
                    "orig_audio_url": assets.get("orig_audio_url"),
                    "orig_bytes": assets.get("orig_bytes", 0),
                })
                seg["state"] = "done"

                # If duration was unknown initially, detect full duration from chunk 0's audio
                if idx == 0 and not job["duration"] and assets.get("orig_bytes"):
                    est_dur = round(assets["orig_bytes"] * 8 / 192000.0, 2)
                    if est_dur > seg["end"] + 1.5:
                        job["duration"] = est_dur
                        rest = stitch.plan_segments(est_dur, job["max_chunk_seconds"])
                        # Keep chunk 0 as-is and append remaining segments starting after chunk 0's overlap
                        overlap = min(4.0, max(2.0, job["max_chunk_seconds"] * 0.10))
                        rem_start = max(0.0, seg["end"] - overlap)
                        rem_segs = stitch.plan_segments(est_dur - rem_start, job["max_chunk_seconds"])
                        with self._lock:
                            for k, rs in enumerate(rem_segs, start=1):
                                job["segments"].append({
                                    "index": k,
                                    "start": round(rem_start + rs["start"], 2),
                                    "end": round(min(est_dur, rem_start + rs["end"]), 2),
                                    "state": "pending",
                                    "request_id": None,
                                    "error": None,
                                })

                idx += 1

            # Stitch all completed chunks seamlessly
            self._update(job_id, status="stitching", progress=93,
                         message=f"Stitching {len(completed_chunks)} segments seamlessly…")

            merged_midi, seam_info = stitch.stitch_midis(completed_chunks)
            merged_model = stitch.stitch_models(completed_chunks, title=job["title"], seam_info=seam_info)
            merged_musicxml = ic.model_to_musicxml(merged_model) if merged_model else None

            # Pick full original audio URL if available (from chunk 0)
            orig_audio_url = next((c["orig_audio_url"] for c in completed_chunks if c.get("orig_audio_url")), None)
            orig_bytes = next((c["orig_bytes"] for c in completed_chunks if c.get("orig_bytes")), 0)

            merged_data = {
                "sid": job_id,
                "title": job["title"],
                "midi": merged_midi,
                "model": merged_model,
                "musicxml": merged_musicxml,
                "orig_audio_url": orig_audio_url,
                "orig_bytes": orig_bytes,
                "chunks": [c["request_id"] for c in completed_chunks],
                "seams": seam_info,
            }
            summary = self._store_merged(job_id, merged_data)

            self._update(
                job_id,
                status="done",
                progress=100,
                message="Done! Full stitched song is ready to download.",
                result=summary,
                seams=seam_info,
            )

        except Exception as e:
            with self._lock:
                if idx < len(job["segments"]) and job["segments"][idx]["state"] != "done":
                    job["segments"][idx]["state"] = "error"
                    job["segments"][idx]["error"] = str(e)
            self._update(job_id, status="error", error=str(e), message=f"Failed: {e}")
