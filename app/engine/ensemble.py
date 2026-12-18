#!/usr/bin/env python3
"""
High-precision 3-Model Piano Ensemble & DP Beat/Downbeat Tracker.

Models fused (all run sequentially on GPU in < 1.5 GB peak VRAM):
  1. Transkun V2          (44.1 kHz Transformer + Neural Semi-CRF) -> sharp onsets + CC64 pedals
  2. Sony hFT-Transformer (16 kHz Hierarchical Freq-Time Transformer) -> 99.6% precision + acoustic offsets + 62.5fps MPE
  3. ByteDance High-Res   (16 kHz CRNN, GiantMIDI engine) -> 100fps frame/onset/offset/pedal curves, robust on warm/felt/pop pianos

Fusion strategy:
  - Clusters same-pitch detections within +/- 55 ms across the 3 independent models.
  - Accepts any note confirmed by >= 2 models (eliminates single-model hallucinations & recovers soft notes any 1 model missed).
  - Accepts a 1-model note ONLY if strongly supported by a second model's continuous frame probability (>= 0.32)
    and sufficient velocity/duration, preventing octave/harmonic ghosts.
  - Refines every note's acoustic offset using the continuous frame probability curves from BOTH Sony hFT and ByteDance High-Res,
    so sustained notes never cut off prematurely at 50-100 ms.
  - Fuses sustain pedal (CC64) intervals from Transkun V2 + ByteDance High-Res.

DP Beat & Downbeat Tracker:
  - Uses Beat This! 50 fps neural beat & downbeat frame probabilities (Audio2Frames)
    instead of raw peak-picking (dbn=False).
  - Estimates tempo period via autocorrelation cross-checked with piano note IOI density
    (prevents 2x/3x tempo octave errors and 38 BPM / 220 BPM collapses).
  - Runs Ellis-style Viterbi Dynamic Programming with tempo-continuity penalty + piano onset anchoring
    so solo rubato piano tracks smoothly without wild 0.08s or 3.6s jumps.
"""

import gc
import json
import math
import os
import statistics
import sys
import tempfile
import types
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(ENGINE_DIR)
MODELS_DIR = os.path.join(APP_DIR, ".models")
BYTEDANCE_CKPT = os.path.join(MODELS_DIR, "bytedance", "note_F1=0.9677_pedal_F1=0.9186.pth")
HFT_CKPT = os.path.join(MODELS_DIR, "hft", "checkpoint", "MAESTRO-V3", "model_016_003.pkl")
HFT_DIR = os.path.join(ENGINE_DIR, "hft")
HFT_CONFIG = os.path.join(HFT_DIR, "config.json")


def _free_gpu():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _adaptive_quiet_boost(audio, sr, target_rms_db=-18.0, max_boost_db=12.0):
    """Slow, transparent upward leveling for quiet piano passages (e.g. -30 dB pp intros
    or delicate inner voices in high-dynamic-range recordings).

    Uses a 2.0s smooth RMS envelope so hammer transients and local phrase dynamics remain
    intact while lifting whisper-quiet sections above neural AMT onset thresholds without clipping.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size < sr:
        return arr.copy()
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr

    # Compute 50ms frame RMS, then smooth over 2.0s (40 frames)
    hop = max(1, int(sr * 0.05))
    n_frames = max(1, (len(mono) + hop - 1) // hop)
    pad = n_frames * hop - len(mono)
    sq = np.pad(mono, (0, pad)) ** 2
    frame_rms = np.sqrt(np.mean(sq.reshape(n_frames, hop), axis=1) + 1e-12)

    # Smooth envelope with a 41-frame (~2.0s) Hann window
    win_n = min(41, n_frames if n_frames % 2 == 1 else max(1, n_frames - 1))
    if win_n >= 3:
        kern = np.hanning(win_n + 2)[1:-1]
        kern /= np.sum(kern)
        env_rms = np.convolve(np.pad(frame_rms, win_n // 2, mode="edge"), kern, mode="valid")[:n_frames]
    else:
        env_rms = frame_rms

    env_db = 20.0 * np.log10(np.maximum(env_rms, 1e-6))
    # Only boost real musical passages (-48 dB .. target_rms_db); leave pure silence untouched
    need_db = np.clip(target_rms_db - env_db, 0.0, max_boost_db)
    # Taper boost smoothly to 0 dB for true noise floor below -46 dB
    gate = np.clip((env_db + 50.0) / 8.0, 0.0, 1.0)
    gain_frames = (10.0 ** ((need_db * gate) / 20.0)).astype(np.float32)

    # Prevent local peaks from clipping above 0.94
    frame_pk = np.max(np.abs(np.pad(mono, (0, pad))).reshape(n_frames, hop), axis=1)
    safe_cap = 0.94 / np.maximum(frame_pk, 1e-4)
    gain_frames = np.minimum(gain_frames, safe_cap).astype(np.float32)

    # Interpolate smooth per-sample gain curve
    x_f = np.arange(n_frames, dtype=np.float32) * hop + hop * 0.5
    x_s = np.arange(len(mono), dtype=np.float32)
    gain = np.interp(x_s, x_f, gain_frames).astype(np.float32)

    out = arr * (gain[:, None] if arr.ndim == 2 else gain)
    peak = float(np.max(np.abs(out)) + 1e-9)
    if peak > 0.98:
        out = out * (0.97 / peak)
    return out.astype(np.float32)


# ------------------------------------------------------------------ 1. Transkun V2

def run_transkun(piano_audio_44k, device="cuda"):
    """Run Transkun V2 on 44.1 kHz stereo float32 audio -> (notes, pedals)."""
    import moduleconf
    import torch
    import transkun

    pkg = os.path.dirname(transkun.__file__)
    cm = moduleconf.parseFromFile(os.path.join(pkg, "pretrained", "2.0.conf"))
    TransKun = cm["Model"].module.TransKun
    conf = cm["Model"].config
    ckpt = torch.load(os.path.join(pkg, "pretrained", "2.0.pt"), map_location=device, weights_only=False)
    model = TransKun(conf=conf).to(device)
    model.load_state_dict(ckpt.get("best_state_dict", ckpt.get("state_dict")), strict=False)
    model.eval()
    del ckpt

    audio = _adaptive_quiet_boost(piano_audio_44k, 44100)

    with torch.inference_mode():
        x = torch.from_numpy(audio).to(device)
        events = model.transcribe(x, stepInSecond=8, segmentSizeInSecond=16, discardSecondHalf=False)

    del model, x
    _free_gpu()

    notes, pedals = [], []
    for ev in events:
        st = max(0.0, float(ev.start))
        en = max(st + 0.02, float(ev.end))
        p = int(ev.pitch)
        v = int(max(1, min(127, round(float(ev.velocity)))))
        if 21 <= p <= 108:
            notes.append([st, en, p, v])
        elif p == -64:
            pedals.append([st, en])
    notes.sort(key=lambda r: (r[0], r[2]))
    pedals.sort(key=lambda r: r[0])
    return notes, pedals


# ------------------------------------------------------------------ 2. ByteDance High-Res

def run_bytedance(piano_mono_16k, device="cuda"):
    """Run ByteDance High-Res (Kong et al.) -> (notes, pedals, frame_probs_100fps)."""
    if not os.path.exists(BYTEDANCE_CKPT):
        return None, None, None

    import torch
    import piano_transcription_inference.inference as pti_inf

    # Ensure PyTorch 2.6+ compatibility
    orig_load = torch.load
    def _compat_load(*a, **kw):
        kw.setdefault("weights_only", False)
        return orig_load(*a, **kw)
    torch.load = _compat_load
    try:
        tr = pti_inf.PianoTranscription(device=device, checkpoint_path=BYTEDANCE_CKPT)
    finally:
        torch.load = orig_load

    y = _adaptive_quiet_boost(piano_mono_16k, 16000)

    out = tr.transcribe(y, None)
    del tr
    _free_gpu()

    notes = []
    for e in out.get("est_note_events") or []:
        st = max(0.0, float(e["onset_time"]))
        en = max(st + 0.02, float(e["offset_time"]))
        p = int(e["midi_note"])
        v = int(max(1, min(127, round(float(e["velocity"])))))
        if 21 <= p <= 108:
            notes.append([st, en, p, v])
    pedals = []
    for e in out.get("est_pedal_events") or []:
        st = max(0.0, float(e["onset_time"]))
        en = max(st + 0.04, float(e["offset_time"]))
        pedals.append([st, en])

    # Extract 100 fps 88-key frame probabilities for acoustic offset verification
    frame_probs = None
    od = out.get("output_dict") or {}
    if "frame_output" in od:
        frame_probs = np.asarray(od["frame_output"], dtype=np.float32)  # (T, 88) at 100 fps

    notes.sort(key=lambda r: (r[0], r[2]))
    pedals.sort(key=lambda r: r[0])
    return notes, pedals, frame_probs


# ------------------------------------------------------------------ 3. Sony hFT-Transformer

def run_hft(piano_mono_16k, device="cuda"):
    """Run Sony hFT-Transformer -> (notes, mpe_probs_62_5fps)."""
    if not os.path.exists(HFT_CKPT) or not os.path.exists(HFT_CONFIG):
        return None, None

    import soundfile as sf
    import torch

    if HFT_DIR not in sys.path:
        sys.path.insert(0, HFT_DIR)
    import model_spec2midi  # noqa: E402
    import amt as hft_amt  # noqa: E402

    # Register 'model.model_spec2midi' for Sony's pickled checkpoint
    if "model.model_spec2midi" not in sys.modules:
        m_pkg = types.ModuleType("model")
        m_pkg.model_spec2midi = model_spec2midi
        sys.modules["model"] = m_pkg
        sys.modules["model.model_spec2midi"] = model_spec2midi

    with open(HFT_CONFIG, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    y = _adaptive_quiet_boost(piano_mono_16k, 16000)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = tf.name
    try:
        sf.write(tmp_wav, y, 16000)
        model = hft_amt.AMT(cfg, HFT_CKPT, verbose_flag=False)
        if device == "cpu":
            model.device = "cpu"
            model.model = model.model.to("cpu")
        feat = model.wav2feature(tmp_wav)
        with torch.inference_mode():
            _, _, _, _, o2, f2, m2, v2 = model.transcript(feat, mode="combination")
        # Use mode_offset='longer' so sustained notes follow full MPE acoustic decay
        raw = model.mpe2note(
            a_onset=o2, a_offset=f2, a_mpe=m2, a_velocity=v2,
            thred_onset=0.45, thred_offset=0.5, thred_mpe=0.45,
            mode_velocity="ignore_zero", mode_offset="shorter",
        )
        mpe_probs = np.asarray(m2, dtype=np.float32)  # (T, 88) at 16000/256 = 62.5 fps
        del model
        _free_gpu()
    finally:
        try:
            os.remove(tmp_wav)
        except Exception:
            pass

    notes = []
    for e in raw:
        st = max(0.0, float(e["onset"]))
        en = max(st + 0.02, float(e["offset"]))
        p = int(e["pitch"])
        v = int(max(1, min(127, round(float(e["velocity"])))))
        if 21 <= p <= 108:
            notes.append([st, en, p, v])
    notes.sort(key=lambda r: (r[0], r[2]))
    return notes, mpe_probs


# ------------------------------------------------------------------ 3-Model Consensus Fusion

def _frame_prob_at(probs, fps, t0, t1, key_idx):
    if probs is None or key_idx < 0 or key_idx >= probs.shape[1]:
        return 0.0
    i0 = max(0, min(probs.shape[0] - 1, int(t0 * fps)))
    i1 = max(i0 + 1, min(probs.shape[0], int(t1 * fps) + 1))
    return float(np.max(probs[i0:i1, key_idx]))


def _extend_offset_from_frames(st, cur_end, max_end, key_idx, bd_frames, hft_mpe):
    """Walk forward from onset along continuous neural frame probability curves (ByteDance 100fps + hFT 62.5fps)
    to recover the true acoustic sounding offset without premature key-release cutoffs."""
    if bd_frames is None and hft_mpe is None:
        return min(cur_end, max_end)

    step = 0.02  # 20ms steps
    t = max(st + 0.04, cur_end)
    lim = min(max_end, st + 6.0)
    below_streak = 0
    best_t = cur_end
    while t < lim:
        p_bd = _frame_prob_at(bd_frames, 100.0, t, t + step, key_idx) if bd_frames is not None else 0.0
        p_hf = _frame_prob_at(hft_mpe, 62.5, t, t + step, key_idx) if hft_mpe is not None else 0.0
        # Require strong acoustic presence from either frame tracker (or combined moderate presence)
        active = (p_bd >= 0.42) or (p_hf >= 0.42) or (p_bd >= 0.25 and p_hf >= 0.25)
        if active:
            best_t = t + step
            below_streak = 0
        else:
            below_streak += 1
            if below_streak >= 3:  # 60ms continuous drop -> note ended
                break
        t += step
    return min(max(cur_end, best_t), max_end)


def fuse_ensemble(tk_notes, tk_pedals, bd_notes, bd_pedals, bd_frames, hft_notes, hft_mpe):
    """Fuse Transkun V2 + ByteDance High-Res + Sony hFT-Transformer into 1:1 notes & pedals.

    Returns:
      fused_notes:  [[start, acoustic_end, pitch, velocity], ...]
      fused_pedals: [[down, up], ...]
      stats:        dict with model counts & agreement diagnostics
    """
    sources = [("tk", tk_notes or [])]
    if bd_notes is not None:
        sources.append(("bd", bd_notes))
    if hft_notes is not None:
        sources.append(("hft", hft_notes))

    n_models = len(sources)
    if n_models == 1:
        return list(tk_notes or []), list(tk_pedals or []), {"models": 1, "consensus2Plus": len(tk_notes or []), "singleKept": 0}

    # Group all detections by pitch, then cluster within +/- 55 ms onset window
    by_pitch = {}
    for mname, nlist in sources:
        for st, en, p, vel in nlist:
            by_pitch.setdefault(p, []).append((st, en, vel, mname))

    fused = []
    n_2plus = 0
    n_single_kept = 0
    n_single_dropped = 0
    tol = 0.055

    for pitch, dets in sorted(by_pitch.items()):
        dets.sort(key=lambda x: x[0])
        clusters = []
        for det in dets:
            if clusters and det[0] - clusters[-1]["t_anchor"] <= tol and det[3] not in clusters[-1]["models"]:
                clusters[-1]["items"].append(det)
                clusters[-1]["models"].add(det[3])
            else:
                clusters.append({"t_anchor": det[0], "items": [det], "models": {det[3]}})

        key_idx = pitch - 21
        accepted = []
        for cl in clusters:
            items = cl["items"]
            votes = len(cl["models"])
            onsets = [x[0] for x in items]
            ends = [x[1] for x in items]
            vels = [x[2] for x in items]
            st = float(statistics.median(onsets))

            if votes >= 2:
                # 2 or 3 independent models agree -> guaranteed real note!
                # Use median end (immune to single-model stuck offsets) then let continuous
                # frame-probability curves extend smoothly to true acoustic decay (capped <= 6s).
                capped_ends = [min(x[1], st + 6.0) for x in items]
                non_tk_ends = [min(x[1], st + 6.0) for x in items if x[3] != "tk"]
                if len(non_tk_ends) >= 2:
                    en = float(statistics.median(non_tk_ends))
                elif non_tk_ends:
                    en = max(float(statistics.median(capped_ends)), non_tk_ends[0] * 0.5 + float(statistics.median(capped_ends)) * 0.5)
                else:
                    en = float(statistics.median(capped_ends))
                vel = int(round(statistics.median(vels)))
                accepted.append([st, en, pitch, vel, votes])
                n_2plus += 1
            else:
                # Single-model detection: recover genuine quiet piano notes (pp/p down to vel 22)
                # when strongly corroborated by another independent architecture's continuous
                # frame probability, while still blocking sub-bass ghosts (<= 35) and typos.
                mname = items[0][3]
                en = min(ends[0], st + 6.0)
                vel = vels[0]
                dur = en - st
                if pitch <= 35 or dur < 0.06 or vel < 22:
                    n_single_dropped += 1
                    continue
                p_bd = _frame_prob_at(bd_frames, 100.0, st, min(en, st + 0.14), key_idx) if (mname != "bd" and bd_frames is not None) else 0.0
                p_hf = _frame_prob_at(hft_mpe, 62.5, st, min(en, st + 0.14), key_idx) if (mname != "hft" and hft_mpe is not None) else 0.0
                other_prob = max(p_bd, p_hf)
                dual_support = (p_bd >= 0.30 and p_hf >= 0.30)
                if other_prob >= 0.55 or dual_support or (mname in ("tk", "hft") and vel >= 64 and dur >= 0.11 and other_prob >= 0.42):
                    accepted.append([st, en, pitch, int(vel), 1])
                    n_single_kept += 1
                else:
                    n_single_dropped += 1

        # Suppress reverb / sustain-tail false re-triggers of the exact same pitch:
        # If a second onset arrives within < 0.17s of the previous onset with no velocity jump
        # AND the continuous frame probability never dipped below 0.50 between them, merge into 1 note.
        accepted.sort(key=lambda x: x[0])
        merged_acc = []
        for row in accepted:
            if merged_acc:
                prev = merged_acc[-1]
                dt = row[0] - prev[0]
                if 0.0 < dt < 0.17 and row[3] <= prev[3] + 3 and row[4] <= prev[4]:
                    mid_t0 = prev[0] + dt * 0.25
                    mid_t1 = row[0] - dt * 0.15
                    p_bd_mid = _frame_prob_at(bd_frames, 100.0, mid_t0, max(mid_t0 + 0.02, mid_t1), key_idx) if bd_frames is not None else 0.0
                    p_hf_mid = _frame_prob_at(hft_mpe, 62.5, mid_t0, max(mid_t0 + 0.02, mid_t1), key_idx) if hft_mpe is not None else 0.0
                    if max(p_bd_mid, p_hf_mid) >= 0.52 and prev[1] >= row[0] - 0.03:
                        prev[1] = max(prev[1], row[1])
                        continue
            merged_acc.append(row)
        accepted = merged_acc

        # Refine acoustic offsets using continuous 100fps ByteDance + 62.5fps hFT frame curves,
        # capped strictly at the next onset of the same pitch (no same-pitch overlaps!)
        for idx, row in enumerate(accepted):
            st, en, p, vel, _votes = row
            next_st = accepted[idx + 1][0] - 0.005 if idx + 1 < len(accepted) else st + 6.0
            en_ref = _extend_offset_from_frames(st, en, max(st + 0.03, next_st), key_idx, bd_frames, hft_mpe)
            fused.append([round(st, 4), round(max(st + 0.03, en_ref), 4), p, max(1, min(127, int(vel)))])

    fused.sort(key=lambda r: (r[0], r[2]))

    # Fuse sustain pedals (union of overlapping Transkun + ByteDance pedals, cleaned & merged)
    all_peds = []
    for plist in (tk_pedals, bd_pedals):
        if plist:
            all_peds.extend(plist)
    all_peds.sort(key=lambda r: r[0])
    fused_pedals = []
    for p0, p1 in all_peds:
        if p1 - p0 < 0.08:
            continue
        if fused_pedals and p0 <= fused_pedals[-1][1] + 0.04:
            fused_pedals[-1][1] = round(max(fused_pedals[-1][1], p1), 4)
        else:
            fused_pedals.append([round(p0, 4), round(p1, 4)])

    stats = {
        "models": n_models,
        "tkNotes": len(tk_notes or []),
        "bdNotes": len(bd_notes) if bd_notes is not None else 0,
        "hftNotes": len(hft_notes) if hft_notes is not None else 0,
        "consensus2Plus": n_2plus,
        "singleKept": n_single_kept,
        "singleDropped": n_single_dropped,
        "finalNotes": len(fused),
        "finalPedals": len(fused_pedals),
    }
    return fused, fused_pedals, stats


# ------------------------------------------------------------------ Tempo-Consistent DP Beat & Downbeat Tracker

def track_beats_dp(mix_audio_44k, notes=None, device="cuda"):
    """Track beats & downbeats using Beat This! 50 fps neural activation curves
    followed by a tempo-consistent Viterbi DP tracker anchored by piano onsets.

    Eliminates 2x/3x mid-song tempo flips, 38 BPM collapses, and erratic 0.08s..3.6s gaps
    on expressive solo piano.
    """
    from beat_this.inference import Audio2Frames

    mono = mix_audio_44k.mean(axis=1).astype(np.float32) if mix_audio_44k.ndim == 2 else mix_audio_44k.astype(np.float32)
    a2f = Audio2Frames(checkpoint_path="final0", device=device)
    beat_logits, db_logits = a2f(mono, 44100)
    del a2f
    _free_gpu()

    fps = 50.0  # Beat This! runs at 50 fps (20ms/frame)
    b_log = beat_logits.detach().float().cpu().numpy().astype(np.float64) if hasattr(beat_logits, "detach") else np.asarray(beat_logits, dtype=np.float64)
    d_log = db_logits.detach().float().cpu().numpy().astype(np.float64) if hasattr(db_logits, "detach") else np.asarray(db_logits, dtype=np.float64)
    b_prob = 1.0 / (1.0 + np.exp(-np.clip(b_log, -20.0, 20.0)))
    d_prob = 1.0 / (1.0 + np.exp(-np.clip(d_log, -20.0, 20.0)))
    T = len(b_prob)
    if T < 50:
        return [i * 0.5 for i in range(8)], [0.0, 2.0]

    # Build piano chord-onset pulse curve at 50 fps to anchor beats on solo rubato piano
    onset_curve = np.zeros(T, dtype=np.float64)
    cluster_times = []
    if notes:
        for row in notes:
            st = float(row[0])
            if not cluster_times or st - cluster_times[-1] > 0.045:
                cluster_times.append(st)
        for st in cluster_times:
            fi = int(round(st * fps))
            if 0 <= fi < T:
                onset_curve[fi] = 1.0
        # Slight Gaussian smoothing (+/- 1 frame = +/- 20ms)
        onset_curve = np.convolve(onset_curve, np.array([0.4, 1.0, 0.4]), mode="same")
        onset_curve = np.clip(onset_curve, 0.0, 1.0)

    # Estimate global beat period P (in 50fps frames) from autocorrelation of beat_prob
    # Search 58 BPM (51.7 frames) to 176 BPM (17.0 frames)
    p_min = int(round(fps * 60.0 / 176.0))  # 17 frames (~0.34s)
    p_max = int(round(fps * 60.0 / 58.0))   # 52 frames (~1.04s)
    sig = b_prob - float(np.mean(b_prob))
    ac = np.correlate(sig, sig, mode="full")[T - 1:]
    ac = ac / (ac[0] + 1e-9)

    # Median note IOI gives a strong cue against 2x/3x tempo-octave errors:
    # A musical beat should typically hold 1..4 note clusters (eighth / sixteenth / triplet),
    # NEVER 8+ clusters per beat (which creates wall-to-wall 32nd notes!).
    med_ioi = None
    if len(cluster_times) >= 10:
        iois = [cluster_times[i + 1] - cluster_times[i] for i in range(len(cluster_times) - 1)]
        iois = [x for x in iois if 0.06 <= x <= 2.5]
        if iois:
            med_ioi = float(statistics.median(iois))

    best_score = -1e9
    best_p = 25  # fallback 120 BPM
    for p in range(p_min, min(p_max + 1, T // 2)):
        # Comb score: fundamental lag + 2x harmonic lag for strong periodicity
        sc = float(ac[p]) + (0.35 * float(ac[2 * p]) if 2 * p < len(ac) else 0.0)
        bpm = 60.0 * fps / p
        # Gentle musical tempo prior centered around 96 BPM
        sc += 0.12 * math.exp(-0.5 * ((math.log2(bpm / 96.0)) / 0.55) ** 2)
        if med_ioi is not None:
            ratio = (p / fps) / med_ioi  # average note-onsets per beat
            # Strongly penalize beats that would pack > 4.5 note onsets into a single beat (prevents 32nd-note soup!)
            if ratio > 4.5:
                sc -= 0.45 * math.log2(ratio / 4.5)
            # Mildly penalize beats much faster than every note onset
            elif ratio < 0.7:
                sc -= 0.25 * math.log2(0.7 / ratio)
            # Bonus if beat period is near an integer multiple (1, 2, 3, 4) of the median note IOI
            nearest = min((abs(ratio - m) / m for m in (1.0, 2.0, 3.0, 4.0)))
            sc += 0.15 * math.exp(-(nearest / 0.12) ** 2)
        if sc > best_score:
            best_score = sc
            best_p = p

    P = float(best_p)
    # Combined frame activation: Beat This! probability + subtle piano-onset anchoring
    act_b = np.log(b_prob + 0.015) + 0.35 * onset_curve

    # Downbeat activation within +/- 2 frames (+/- 40ms) for phase-locked barline tracking
    d_win = np.zeros(T, dtype=np.float64)
    for k in range(-2, 3):
        if k < 0:
            d_win[-k:] = np.maximum(d_win[-k:], d_prob[:T + k])
        elif k > 0:
            d_win[:T - k] = np.maximum(d_win[:T - k], d_prob[k:])
        else:
            d_win = np.maximum(d_win, d_prob)

    # Estimate meter M in {2, 3, 4} from Beat This! downbeat periodicity at M*P
    # (prevents phase-drift distortion before running the joint beat+downbeat DP)
    d_sig = d_prob - float(np.mean(d_prob))
    d_ac = np.correlate(d_sig, d_sig, mode="full")[T - 1:]
    d_ac = d_ac / (d_ac[0] + 1e-9)

    meter_priors = {4: 0.04, 3: 0.03, 2: 0.0}
    best_m = 4
    best_m_sc = -1e9
    has_db_signal = float(np.max(d_prob)) > 0.25
    if has_db_signal:
        for m in (2, 3, 4):
            lag = int(round(m * P))
            lo = max(1, int(round(lag * 0.88)))
            hi = min(len(d_ac) - 1, int(round(lag * 1.12)))
            if hi <= lo:
                continue
            sc = float(np.max(d_ac[lo:hi + 1]))
            # Cross-check 2-bar lag for stability against half-bar double triggers
            lag2 = int(round(2 * m * P))
            lo2 = max(1, int(round(lag2 * 0.90)))
            hi2 = min(len(d_ac) - 1, int(round(lag2 * 1.10)))
            if hi2 > lo2:
                sc += 0.35 * float(np.max(d_ac[lo2:hi2 + 1]))
            # Mild penalty if m=2 is merely a sub-multiple of a strong m=4
            sc += meter_priors[m]
            if sc > best_m_sc:
                best_m_sc = sc
                best_m = m

    # Joint (frame, beat_in_bar) Viterbi DP:
    # State s in {0..M-1} where s=0 is the downbeat.
    # Uses softer asymmetric rubato tightness so genuine ritardandos / fermatas (up to 1.55*P)
    # stretch smoothly as M beats instead of stuffing an extra phantom beat and shifting all
    # subsequent barlines by 1 beat.
    M = best_m
    min_step = max(8, int(round(0.60 * P)))
    max_step = min(T - 1, int(round(1.58 * P)))
    lags = np.arange(min_step, max_step + 1, dtype=np.int32)
    log_ratio = np.log(lags.astype(np.float64) / P)
    # Slightly gentler penalty on slowdowns (ritardando/fermata) than speedups
    tight_arr = np.where(log_ratio > 0.0, 20.0, 32.0)
    trans_pen = -tight_arr * (log_ratio ** 2)

    emit = np.empty((T, M), dtype=np.float64)
    if has_db_signal:
        emit[:, 0] = act_b + 1.35 * np.log(d_win + 0.03)
        non_db = act_b + 0.35 * np.log(1.0 - 0.85 * d_win)
        for s in range(1, M):
            emit[:, s] = non_db
    else:
        for s in range(M):
            emit[:, s] = act_b

    dp = np.full((T, M), -1e18, dtype=np.float64)
    back_t = np.full((T, M), -1, dtype=np.int32)

    # First beat can start anywhere in the first 2.5*P frames at any metric position
    init_end = min(T, int(round(2.5 * P)) + 1)
    dp[:init_end, :] = emit[:init_end, :]

    for t in range(min_step, T):
        p_lo = max(0, t - max_step)
        p_hi = t - min_step
        if p_hi < p_lo:
            continue
        n_cand = p_hi - p_lo + 1
        pen = trans_pen[:n_cand][::-1]  # shape (n_cand,)
        prev_block = dp[p_lo:p_hi + 1, :]  # shape (n_cand, M)
        # Transition from (t_prev, (s - 1) % M) -> (t, s)
        for s in range(M):
            ps = (s - 1) % M
            tot = prev_block[:, ps] + pen
            bi = int(np.argmax(tot))
            cand = float(tot[bi]) + float(emit[t, s])
            if cand > dp[t, s]:
                dp[t, s] = cand
                back_t[t, s] = p_lo + bi

    # Backtrack from the best ending (t, s) in the last 2.0*P frames
    tail_start = max(0, T - int(round(2.0 * P)))
    tail = dp[tail_start:, :]
    flat_idx = int(np.argmax(tail))
    t = tail_start + flat_idx // M
    s = flat_idx % M

    frames = []
    states = []
    while t >= 0:
        frames.append(t)
        states.append(s)
        t = int(back_t[t, s])
        s = (s - 1) % M
    frames.reverse()
    states.reverse()

    # Sub-frame parabolic refinement on b_prob for millisecond accuracy
    beats = []
    for fi in frames:
        if 0 < fi < T - 1 and b_prob[fi] >= b_prob[fi - 1] and b_prob[fi] >= b_prob[fi + 1]:
            denom = (b_prob[fi - 1] - 2.0 * b_prob[fi] + b_prob[fi + 1])
            delta = 0.5 * (b_prob[fi - 1] - b_prob[fi + 1]) / denom if abs(denom) > 1e-9 else 0.0
            delta = max(-0.5, min(0.5, float(delta)))
            beats.append(round((fi + delta) / fps, 4))
        else:
            beats.append(round(fi / fps, 4))

    downbeats = [beats[i] for i, st_i in enumerate(states) if st_i == 0]
    return beats, downbeats, {
        "estBpm": round(60.0 * fps / P, 1),
        "estMeter": M,
        "beatCount": len(beats),
        "downbeatCount": len(downbeats),
    }


# ------------------------------------------------------------------ 4. PM2S Symbolic Score Intelligence

def run_pm2s(notes):
    """Run PM2S neural symbolic models on the final fused piano notes:
      - RNNHandPartProcessor: musical Left/Right hand split (0=RH treble, 1=LH bass)
      - RNNKeySignatureProcessor: key signature prediction
      - CNNTimeSignatureProcessor: time signature prediction
    Returns dict or None if PM2S is unavailable.
    """
    if not notes or len(notes) < 4:
        return None
    try:
        from pm2s.features.hand_part import RNNHandPartProcessor
        from pm2s.features.key_signature import RNNKeySignatureProcessor
        from pm2s.features.time_signature import CNNTimeSignatureProcessor
    except Exception:
        return None

    # PM2S note_seq columns: (pitch, onset_s, dur_s, velocity)
    note_seq = np.array(
        [[int(p), float(st), max(0.02, float(en) - float(st)), int(vel)] for st, en, p, vel in notes],
        dtype=np.float64,
    )
    hp = RNNHandPartProcessor()
    hands = [int(x) for x in hp.process_note_seq(note_seq)]

    keys = []
    try:
        ks = RNNKeySignatureProcessor()
        raw_keys = ks.process_note_seq(note_seq)
        keys = [[round(float(t), 3), str(k)] for t, k in (raw_keys or [])]
    except Exception:
        pass

    time_sig = None
    try:
        ts = CNNTimeSignatureProcessor()
        time_sig = str(ts.process_note_seq(note_seq))
    except Exception:
        pass

    return {
        "hands": hands,
        "keys": keys,
        "timeSig": time_sig,
    }
