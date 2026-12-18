#!/usr/bin/env python3
"""
Stdlib bridge between server.py and the local GPU/CPU piano transcription engine
(app/.engine + app/engine/piano_engine.py + app/pianoscore.py).

Handles:
  - Engine availability & GPU detection
  - Universal URL inspection (YouTube, Spotify, SoundCloud, TikTok, Instagram, Bandcamp, etc.)
  - Background transcription jobs with live progress, instrument detection badges, and cancellation
  - Engraving via pianoscore.py -> MusicXML 4.0 + 1:1 Performance MIDI + Quantized Score MIDI
"""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pianoscore  # noqa: E402

ENGINE_SCRIPT = os.path.join(HERE, "engine", "piano_engine.py")
JOBS_ROOT = os.path.join(HERE, ".engine_jobs")

SPOTIFY_RE = re.compile(r"(?:open\.spotify\.com/(?:intl-[a-z-]+/)?track/|spotify:track:)([A-Za-z0-9]{22})")


def find_engine_python():
    """Return path to the local engine venv Python if installed, else None."""
    cands = [
        os.path.join(HERE, ".engine", "Scripts", "python.exe"),
        os.path.join(HERE, ".engine", "bin", "python"),
    ]
    for p in cands:
        if os.path.exists(p) and os.path.exists(ENGINE_SCRIPT):
            return p
    return None


_engine_info_cache = None


def engine_info():
    """Check whether local SOTA piano engine is ready and whether CUDA GPU is available."""
    global _engine_info_cache
    if _engine_info_cache is not None:
        return dict(_engine_info_cache)
    py = find_engine_python()
    if not py:
        _engine_info_cache = {"available": False, "cuda": False, "gpu": None, "python": None}
        return dict(_engine_info_cache)
    cuda = False
    gpu = None
    try:
        r = subprocess.run(
            [py, "-c",
             "import json, torch; print(json.dumps({'cuda': torch.cuda.is_available(), "
             "'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30,
        )
        if r.returncode == 0:
            j = json.loads(r.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
            cuda = bool(j.get("cuda"))
            gpu = j.get("gpu")
    except Exception:
        pass
    _engine_info_cache = {"available": True, "cuda": cuda, "gpu": gpu, "python": py}
    return dict(_engine_info_cache)


def inspect_any_url(url: str, timeout: int = 25):
    """Inspect any URL (YouTube, Spotify, SoundCloud, TikTok, Instagram, Bandcamp, etc.)
    using the local engine's yt-dlp + Spotify resolver."""
    py = find_engine_python()
    if not py:
        raise RuntimeError("Local piano engine venv is not installed (app/.engine missing).")
    r = subprocess.run(
        [py, ENGINE_SCRIPT, "--inspect", url],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
    )
    out = r.stdout.decode("utf-8", "replace").strip()
    lines = [ln for ln in out.splitlines() if ln.strip().startswith("{")]
    if not lines:
        err = r.stderr.decode("utf-8", "replace").strip()[:300]
        raise RuntimeError(err or "Could not inspect URL")
    data = json.loads(lines[-1])
    if not data.get("ok"):
        raise RuntimeError(data.get("error") or "URL inspection failed")
    return data


def _cleanup_old_jobs(max_age_sec: int = 3600 * 6):
    if not os.path.isdir(JOBS_ROOT):
        return
    now = time.time()
    try:
        for name in os.listdir(JOBS_ROOT):
            p = os.path.join(JOBS_ROOT, name)
            if os.path.isdir(p) and now - os.path.getmtime(p) > max_age_sec:
                shutil.rmtree(p, ignore_errors=True)
    except Exception:
        pass


class LocalJobManager:
    """Runs local BS-RoFormer + Beat This! + Transkun V2 + pianoscore jobs asynchronously."""

    def __init__(self, store_score_fn):
        self.store_score = store_score_fn
        self._lock = threading.Lock()
        self._jobs = {}
        self._procs = {}
        self._cancels = {}

    def start_job(self, url: str = "", file_path: str = "", title: str = "",
                  platform: str = "Web Audio", settings: dict = None):
        py = find_engine_python()
        if not py:
            raise RuntimeError("Local piano engine is not installed (app/.engine).")
        _cleanup_old_jobs()
        os.makedirs(JOBS_ROOT, exist_ok=True)
        job_id = "loc-" + uuid.uuid4().hex[:12]
        out_dir = os.path.join(JOBS_ROOT, job_id)
        os.makedirs(out_dir, exist_ok=True)

        cfg = dict(settings or {})
        job = {
            "job_id": job_id,
            "engine": "local",
            "title": (title or "Piano Transcription").strip(),
            "platform": platform,
            "url": url,
            "status": "starting",
            "stage": "starting",
            "progress": 0.01,
            "detail": "Starting local piano engine...",
            "instruments": [],
            "isSoloPiano": None,
            "error": None,
            "result": None,
            "created_at": time.time(),
            "settings": cfg,
            "out_dir": out_dir,
        }
        ev = threading.Event()
        with self._lock:
            self._jobs[job_id] = job
            self._cancels[job_id] = ev

        t = threading.Thread(target=self._run, args=(job_id, py, url, file_path, cfg), daemon=True)
        t.start()
        return self.get_job(job_id)

    def get_job(self, job_id: str):
        with self._lock:
            j = self._jobs.get(job_id)
            if not j:
                return None
            out = dict(j)
            out.pop("out_dir", None)
            return out

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancels.get(job_id)
            proc = self._procs.get(job_id)
            j = self._jobs.get(job_id)
        if not ev:
            return False
        ev.set()
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        if j and j["status"] not in ("done", "error"):
            with self._lock:
                j["status"] = "cancelled"
                j["detail"] = "Cancelled by user"
        return True

    def _update(self, job_id: str, **kw):
        with self._lock:
            j = self._jobs.get(job_id)
            if j:
                j.update(kw)

    def _run(self, job_id: str, py: str, url: str, file_path: str, cfg: dict):
        with self._lock:
            j = self._jobs[job_id]
            out_dir = j["out_dir"]
            ev = self._cancels[job_id]

        stem_mode = cfg.get("stemMode") or "auto"
        if stem_mode not in ("auto", "isolate", "solo"):
            stem_mode = "auto"
        bleed_filter = cfg.get("bleedFilter") or "auto"
        if bleed_filter not in ("auto", "strict", "off"):
            bleed_filter = "auto"
        quality = cfg.get("quality") or "max"
        if quality not in ("max", "fast"):
            quality = "max"
        device = cfg.get("device") or "auto"
        if device not in ("auto", "cuda", "cpu"):
            device = "auto"

        cmd = [
            py, ENGINE_SCRIPT, "--transcribe",
            "--out-dir", out_dir,
            "--title", j["title"],
            "--stem-mode", stem_mode,
            "--bleed-filter", bleed_filter,
            "--quality", quality,
            "--device", device,
        ]
        if file_path:
            cmd += ["--file", file_path]
        else:
            cmd += ["--url", url]

        prog_file = os.path.join(out_dir, "progress.json")
        stdout_path = os.path.join(out_dir, "engine_stdout.log")
        stderr_path = os.path.join(out_dir, "engine_stderr.log")

        try:
            with open(stdout_path, "wb") as fout, open(stderr_path, "wb") as ferr:
                proc = subprocess.Popen(cmd, stdout=fout, stderr=ferr)
                with self._lock:
                    self._procs[job_id] = proc

                while proc.poll() is None:
                    if ev.is_set():
                        try:
                            proc.terminate()
                            proc.wait(timeout=5)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                        self._update(job_id, status="cancelled", detail="Cancelled by user")
                        return
                    if os.path.exists(prog_file):
                        try:
                            with open(prog_file, "r", encoding="utf-8") as pf:
                                pj = json.load(pf)
                            self._update(
                                job_id,
                                status="running",
                                stage=pj.get("stage", "running"),
                                progress=min(0.94, float(pj.get("progress", 0.05)) * 0.94),
                                detail=pj.get("detail", ""),
                                instruments=pj.get("instruments") or j.get("instruments") or [],
                                isSoloPiano=pj.get("isSoloPiano", j.get("isSoloPiano")),
                            )
                        except Exception:
                            pass
                    time.sleep(0.45)

            if ev.is_set():
                self._update(job_id, status="cancelled", detail="Cancelled by user")
                return

            res_path = os.path.join(out_dir, "result.json")
            if proc.returncode != 0 or not os.path.exists(res_path):
                err_msg = ""
                try:
                    with open(stdout_path, "r", encoding="utf-8", errors="replace") as f:
                        for ln in reversed(f.read().splitlines()):
                            if ln.strip().startswith("{"):
                                ej = json.loads(ln.strip())
                                if ej.get("error"):
                                    err_msg = ej["error"]
                                    break
                except Exception:
                    pass
                if not err_msg and os.path.exists(stderr_path):
                    with open(stderr_path, "r", encoding="utf-8", errors="replace") as f:
                        tail = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
                        err_msg = tail[-1] if tail else f"Engine exited with code {proc.returncode}"
                raise RuntimeError(err_msg or f"Local engine failed (exit code {proc.returncode})")

            with open(res_path, "r", encoding="utf-8") as f:
                res = json.load(f)

            self._update(
                job_id,
                stage="engraving",
                progress=0.96,
                detail="Quantizing rhythms, splitting hands & engraving grand-staff sheet music...",
                instruments=res.get("instruments") or [],
                isSoloPiano=res.get("isSoloPiano"),
            )

            trans_path = res["files"]["transcriptionJson"]
            with open(trans_path, "r", encoding="utf-8") as f:
                trans_data = json.load(f)

            engrave_opts = {
                "time_sig": cfg.get("timeSig") or "auto",
                "key_sig": cfg.get("keySig") or "auto",
                "allow_triplets": bool(cfg.get("allowTriplets", True)),
                "allow_32nd": bool(cfg.get("allow32nd", False)),
                "pedal_fill": bool(cfg.get("pedalFill", True)),
                "pedal_clean": bool(cfg.get("pedalClean", True)),
                "max_voices": int(cfg.get("maxVoices", 2)),
            }
            score = pianoscore.engrave(trans_data, title=res["title"], opts=engrave_opts)

            perf_mid_bytes = open(res["files"]["performanceMid"], "rb").read()
            orig_mp3_path = res["files"].get("originalMp3")
            piano_stem_path = res["files"].get("pianoStemMp3")

            stored = {
                "sid": job_id,
                "engine": "local",
                "title": res["title"],
                "platform": res.get("platform"),
                "matchedTitle": res.get("matchedTitle"),
                "model": None,
                "musicxml": score.musicxml,
                "midi": perf_mid_bytes,          # 1:1 expressive performance MIDI (exact ms + pedal)
                "score_midi": score.midi,        # Beat-quantized grand-staff RH/LH score MIDI
                "orig_audio_path": orig_mp3_path,
                "piano_stem_path": piano_stem_path,
                "orig_bytes": os.path.getsize(orig_mp3_path) if orig_mp3_path and os.path.exists(orig_mp3_path) else None,
                "score_summary": score.summary,
                "instruments": res.get("instruments") or [],
                "isSoloPiano": res.get("isSoloPiano"),
                "stemUsed": res.get("stemUsed"),
                "bleedFilteredCount": res.get("bleedFilteredCount", 0),
                "ensemble": res.get("ensemble"),
                "elapsedSec": res.get("elapsedSec"),
                "device": res.get("device"),
            }
            summary = self.store_score(job_id, stored)
            self._update(
                job_id,
                status="done",
                stage="done",
                progress=1.0,
                detail=f"Completed in {res.get('elapsedSec')}s — {score.summary['notes']} piano notes, {score.summary['bars']} bars ({score.summary['key']}, {score.summary['time']}, {score.summary['tempo']} BPM)",
                result=summary,
            )
        except Exception as e:
            self._update(job_id, status="error", stage="error", error=str(e), detail=f"Error: {e}")
        finally:
            with self._lock:
                self._procs.pop(job_id, None)
            # Delete uploaded temporary input file if it lived in out_dir
            if file_path and os.path.exists(file_path) and os.path.dirname(os.path.abspath(file_path)) == os.path.abspath(out_dir):
                try:
                    os.remove(file_path)
                except Exception:
                    pass
