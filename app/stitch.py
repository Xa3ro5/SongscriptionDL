#!/usr/bin/env python3
"""Dynamic segment planner and seamless MIDI + ScoreModel stitcher.

Combines multiple overlapping Songscription transcriptions of a single song
into one continuous, glitch-free MIDI file and one continuous ScoreModel
(for MusicXML / MSCZ / MSCX / MP3 export).

Stdlib only.
"""

from fractions import Fraction as F
import copy
import math
import struct
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import inscript_convert as ic


# ---------------------------------------------------------------------------
# Dynamic segment planning
# ---------------------------------------------------------------------------

def plan_segments(total_seconds: float, max_chunk_seconds: float):
    """Split a song of `total_seconds` into balanced overlapping chunks.

    - Respects `max_chunk_seconds` from the user's Songscription tier with a
      small safety margin so rounding never triggers a server-side hard crop.
    - Uses balanced segment lengths (avoids a tiny leftover tail chunk).
    - Adds an overlap window (2-4s depending on tier) between adjacent chunks
      so note-onset alignment and cross-seam sustained notes stitch cleanly.
    """
    total = float(total_seconds)
    cap = max(10.0, float(max_chunk_seconds))
    if total <= 0:
        return []

    # Leave a small margin below the tier cap to avoid server-side truncation.
    safety_margin = min(1.5, cap * 0.05)
    safe_max = max(8.0, cap - safety_margin)

    if total <= safe_max:
        return [{
            "index": 0,
            "start": 0.0,
            "end": round(total, 2),
            "duration": round(total, 2),
            "overlap_prev": 0.0,
            "overlap_next": 0.0,
        }]

    # Overlap between consecutive chunks: ~10% of cap, clamped to [2.0s, 4.0s]
    overlap = round(min(4.0, max(2.0, cap * 0.10)), 2)
    if overlap >= safe_max * 0.35:
        overlap = round(safe_max * 0.25, 2)

    usable_step = safe_max - overlap
    n_chunks = max(2, math.ceil((total - overlap) / usable_step))
    step = (total - overlap) / n_chunks

    segments = []
    for i in range(n_chunks):
        start = round(i * step, 2)
        if i == n_chunks - 1:
            end = round(total, 2)
        else:
            end = round(min(total, start + step + overlap), 2)
        # Ensure we never exceed safe_max due to rounding
        if end - start > safe_max:
            end = round(start + safe_max, 2)
        segments.append({
            "index": i,
            "start": start,
            "end": end,
            "duration": round(end - start, 2),
            "overlap_prev": round(segments[-1]["end"] - start, 2) if segments else 0.0,
            "overlap_next": 0.0,
        })
    for i in range(len(segments) - 1):
        segments[i]["overlap_next"] = round(max(0.0, segments[i]["end"] - segments[i + 1]["start"]), 2)
    return segments


# ---------------------------------------------------------------------------
# Low-level SMF MIDI parser & writer (stdlib only)
# ---------------------------------------------------------------------------

def _read_vlq(buf: bytes, pos: int):
    val = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, pos


def _write_vlq(val: int) -> bytes:
    val = max(0, int(val))
    out = bytearray([val & 0x7F])
    val >>= 7
    while val:
        out.insert(0, (val & 0x7F) | 0x80)
        val >>= 7
    return bytes(out)


def parse_midi_events(midi_bytes: bytes):
    """Parse an SMF file into absolute-second notes, pedals, tempos, time_sigs.

    Returns dict:
      ppq: int
      notes: list of dicts {onset, offset, pitch, vel, channel, program}
      pedals: list of dicts {time, channel, value}
      tempos: list of dicts {time, us_per_quarter}
      time_sigs: list of dicts {time, num, den, clocks, thirtyseconds}
      programs: dict channel -> program
      duration: float
    """
    if not midi_bytes or len(midi_bytes) < 14 or midi_bytes[:4] != b"MThd":
        raise ValueError("Invalid MIDI data")

    hdr_len = struct.unpack(">I", midi_bytes[4:8])[0]
    fmt, ntrks, division = struct.unpack(">HHH", midi_bytes[8:14])
    if division & 0x8000:
        ppq = 480
    else:
        ppq = division or 480

    pos = 8 + hdr_len
    raw_tempos = []      # (tick, us_per_quarter)
    raw_time_sigs = []   # (tick, num, den, clocks, thirtyseconds)
    raw_notes = []       # (onset_tick, offset_tick, pitch, vel, ch, prog)
    raw_pedals = []      # (tick, ch, val)
    programs = {}

    for _ in range(ntrks):
        if pos + 8 > len(midi_bytes) or midi_bytes[pos:pos + 4] != b"MTrk":
            break
        tlen = struct.unpack(">I", midi_bytes[pos + 4:pos + 8])[0]
        end = min(len(midi_bytes), pos + 8 + tlen)
        p = pos + 8
        tick = 0
        running = 0
        active = {}  # (ch, pitch) -> list of (onset_tick, vel, prog)
        ch_prog = {}

        while p < end:
            delta, p = _read_vlq(midi_bytes, p)
            tick += delta
            if p >= end:
                break
            status = midi_bytes[p]
            if status < 0x80:
                status = running
            else:
                p += 1
                if status < 0xF0:
                    running = status

            if status == 0xFF:
                if p >= end:
                    break
                mtype = midi_bytes[p]
                p += 1
                mlen, p = _read_vlq(midi_bytes, p)
                mdata = midi_bytes[p:p + mlen]
                p += mlen
                if mtype == 0x51 and len(mdata) == 3:
                    uspq = (mdata[0] << 16) | (mdata[1] << 8) | mdata[2]
                    if uspq > 0:
                        raw_tempos.append((tick, uspq))
                elif mtype == 0x58 and len(mdata) >= 4:
                    raw_time_sigs.append((tick, mdata[0], 1 << mdata[1], mdata[2], mdata[3]))
                elif mtype == 0x2F:
                    break
            elif status in (0xF0, 0xF7):
                slen, p = _read_vlq(midi_bytes, p)
                p += slen
            else:
                ev = status & 0xF0
                ch = status & 0x0F
                if ev in (0xC0, 0xD0):
                    if p >= end:
                        break
                    d1 = midi_bytes[p]
                    p += 1
                    if ev == 0xC0:
                        ch_prog[ch] = d1
                        programs.setdefault(ch, d1)
                else:
                    if p + 1 >= end:
                        break
                    d1 = midi_bytes[p]
                    d2 = midi_bytes[p + 1]
                    p += 2
                    if ev == 0x90 and d2 > 0:
                        active.setdefault((ch, d1), []).append((tick, d2, ch_prog.get(ch, 0)))
                    elif ev == 0x80 or (ev == 0x90 and d2 == 0):
                        stk = active.get((ch, d1))
                        if stk:
                            on_t, vel, prog = stk.pop(0)
                            if tick > on_t:
                                raw_notes.append((on_t, tick, d1, vel, ch, prog))
                    elif ev == 0xB0 and d1 == 64:
                        raw_pedals.append((tick, ch, d2))

        # Close any dangling notes at end of track
        for (ch, pitch), stk in active.items():
            for on_t, vel, prog in stk:
                off_t = max(tick, on_t + ppq // 4)
                raw_notes.append((on_t, off_t, pitch, vel, ch, prog))

        pos = end

    # Build tick -> seconds converter
    raw_tempos.sort(key=lambda x: x[0])
    tempo_map = []
    last_tick = 0
    last_sec = 0.0
    cur_uspq = 500000  # default 120 BPM
    for t_tick, uspq in raw_tempos:
        if t_tick > last_tick:
            last_sec += (t_tick - last_tick) * (cur_uspq / 1_000_000.0) / ppq
        if tempo_map and tempo_map[-1][0] == t_tick:
            tempo_map[-1] = (t_tick, last_sec, uspq)
        else:
            tempo_map.append((t_tick, last_sec, uspq))
        last_tick = t_tick
        cur_uspq = uspq
    if not tempo_map or tempo_map[0][0] > 0:
        tempo_map.insert(0, (0, 0.0, 500000))

    def tick_to_sec(t: int) -> float:
        lo, hi = 0, len(tempo_map) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if tempo_map[mid][0] <= t:
                lo = mid
            else:
                hi = mid - 1
        t0, s0, uspq = tempo_map[lo]
        return s0 + (t - t0) * (uspq / 1_000_000.0) / ppq

    notes = []
    max_sec = 0.0
    for on_t, off_t, pitch, vel, ch, prog in raw_notes:
        on_s = tick_to_sec(on_t)
        off_s = tick_to_sec(off_t)
        if off_s > max_sec:
            max_sec = off_s
        notes.append({
            "onset": on_s,
            "offset": off_s,
            "pitch": pitch,
            "vel": vel,
            "channel": ch,
            "program": prog,
        })
    notes.sort(key=lambda n: (n["onset"], n["pitch"]))

    pedals = [{"time": tick_to_sec(t), "channel": ch, "value": val}
              for t, ch, val in sorted(raw_pedals, key=lambda x: x[0])]
    tempos = [{"time": s0, "us_per_quarter": uspq} for _, s0, uspq in tempo_map]
    time_sigs = [{"time": tick_to_sec(t), "num": num, "den": den, "clocks": cl, "thirtyseconds": ts}
                 for t, num, den, cl, ts in sorted(raw_time_sigs, key=lambda x: x[0])]

    return {
        "ppq": ppq,
        "notes": notes,
        "pedals": pedals,
        "tempos": tempos,
        "time_sigs": time_sigs,
        "programs": programs,
        "duration": max_sec,
    }


def write_midi_events(notes, pedals=None, tempos=None, time_sigs=None, programs=None, ppq=480) -> bytes:
    """Encode absolute-second notes/pedals/tempos into a clean SMF format 1 MIDI."""
    pedals = pedals or []
    tempos = sorted(tempos or [{"time": 0.0, "us_per_quarter": 500000}], key=lambda x: x["time"])
    if not tempos or tempos[0]["time"] > 0.001:
        tempos.insert(0, {"time": 0.0, "us_per_quarter": tempos[0]["us_per_quarter"] if tempos else 500000})
    else:
        tempos[0]["time"] = 0.0

    # Deduplicate tempos at identical times
    clean_tempos = []
    for tp in tempos:
        if clean_tempos and abs(tp["time"] - clean_tempos[-1]["time"]) < 0.01:
            clean_tempos[-1] = tp
        else:
            clean_tempos.append(tp)

    # Build seconds -> tick converter from tempo map
    tempo_ticks = []  # (sec, tick, uspq)
    cur_sec = 0.0
    cur_tick = 0.0
    cur_uspq = clean_tempos[0]["us_per_quarter"]
    tempo_ticks.append((0.0, 0, cur_uspq))
    for tp in clean_tempos[1:]:
        dt = max(0.0, tp["time"] - cur_sec)
        cur_tick += dt * ppq / (cur_uspq / 1_000_000.0)
        cur_sec = tp["time"]
        cur_uspq = tp["us_per_quarter"]
        tempo_ticks.append((cur_sec, int(round(cur_tick)), cur_uspq))

    def sec_to_tick(s: float) -> int:
        s = max(0.0, float(s))
        lo, hi = 0, len(tempo_ticks) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if tempo_ticks[mid][0] <= s:
                lo = mid
            else:
                hi = mid - 1
        s0, t0, uspq = tempo_ticks[lo]
        return max(0, int(round(t0 + (s - s0) * ppq / (uspq / 1_000_000.0))))

    def encode_track(events):
        # events: list of (tick, order, bytes)
        events.sort(key=lambda e: (e[0], e[1]))
        buf = bytearray()
        prev_t = 0
        for t, _, data in events:
            dt = max(0, t - prev_t)
            buf += _write_vlq(dt)
            buf += data
            prev_t = t
        buf += _write_vlq(0) + b"\xFF\x2F\x00"
        return b"MTrk" + struct.pack(">I", len(buf)) + bytes(buf)

    # Track 0: tempo + time signature meta track
    meta_events = []
    for _, t0, uspq in tempo_ticks:
        uspq_i = max(100000, min(2000000, int(round(uspq))))
        meta_events.append((t0, 0, bytes([0xFF, 0x51, 0x03,
                                          (uspq_i >> 16) & 0xFF,
                                          (uspq_i >> 8) & 0xFF,
                                          uspq_i & 0xFF])))
    for ts in (time_sigs or []):
        den = max(1, int(ts.get("den", 4)))
        den_pow = int(round(math.log2(den))) if den > 0 else 2
        meta_events.append((sec_to_tick(ts["time"]), 1,
                            bytes([0xFF, 0x58, 0x04,
                                   int(ts.get("num", 4)) & 0xFF,
                                   den_pow & 0xFF,
                                   int(ts.get("clocks", 24)) & 0xFF,
                                   int(ts.get("thirtyseconds", 8)) & 0xFF])))

    tracks = [encode_track(meta_events)]

    # Group note/pedal events by channel
    channels = sorted(set([n["channel"] for n in notes] + [p["channel"] for p in pedals]))
    if not channels:
        channels = [0]

    for ch in channels:
        evs = []
        prog = (programs or {}).get(ch)
        if prog is None:
            for n in notes:
                if n["channel"] == ch:
                    prog = n.get("program", 0)
                    break
        if prog is not None:
            evs.append((0, 0, bytes([0xC0 | (ch & 0x0F), int(prog) & 0x7F])))

        for n in notes:
            if n["channel"] != ch:
                continue
            t_on = sec_to_tick(n["onset"])
            t_off = max(t_on + 1, sec_to_tick(n["offset"]))
            pitch = max(0, min(127, int(n["pitch"])))
            vel = max(1, min(127, int(n["vel"])))
            evs.append((t_on, 2, bytes([0x90 | (ch & 0x0F), pitch, vel])))
            evs.append((t_off, 1, bytes([0x80 | (ch & 0x0F), pitch, 0])))

        for ped in pedals:
            if ped["channel"] != ch:
                continue
            t_p = sec_to_tick(ped["time"])
            val = max(0, min(127, int(ped["value"])))
            evs.append((t_p, 1, bytes([0xB0 | (ch & 0x0F), 64, val])))

        tracks.append(encode_track(evs))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), ppq)
    return header + b"".join(tracks)


# ---------------------------------------------------------------------------
# Seamless MIDI stitching (cross-correlation alignment + clean seam)
# ---------------------------------------------------------------------------

def _find_best_shift(notes_a, notes_b, nominal_shift: float, ov_start: float, ov_end: float) -> float:
    """Find the exact time offset for chunk B so its onsets align with chunk A in [ov_start, ov_end].

    Scans delta in [-0.6s, +0.6s] around `nominal_shift` using pitch-matched
    onset pairs. Returns refined shift (seconds to add to chunk B's local times).
    """
    win_a = [n for n in notes_a if ov_start - 0.6 <= n["onset"] <= ov_end + 0.6]
    # In chunk B's local coordinates, the overlap is around [0, ov_end - ov_start]
    ov_len = max(0.5, ov_end - ov_start)
    win_b = [n for n in notes_b if n["onset"] <= ov_len + 0.8]

    if not win_a or not win_b:
        return nominal_shift

    # Index chunk A onsets by pitch
    by_pitch_a = {}
    for n in win_a:
        by_pitch_a.setdefault(n["pitch"], []).append(n["onset"])

    # Collect candidate deltas from exact pitch matches
    diffs = []
    for nb in win_b:
        onsets_a = by_pitch_a.get(nb["pitch"])
        if not onsets_a:
            continue
        approx_t = nb["onset"] + nominal_shift
        for ta in onsets_a:
            d = ta - approx_t
            if -0.6 <= d <= 0.6:
                diffs.append(d)

    if len(diffs) < 2:
        return nominal_shift

    # Score candidate shifts on a 5ms grid with a triangular kernel (radius 35ms)
    radius = 0.035
    best_delta = 0.0
    best_score = -1.0

    # Evaluate at every observed diff plus a coarse grid for robustness
    candidates = sorted(set([round(d, 3) for d in diffs] + [round(k * 0.005, 3) for k in range(-120, 121)]))
    for cand in candidates:
        score = 0.0
        for d in diffs:
            err = abs(d - cand)
            if err < radius:
                score += (1.0 - err / radius)
        # Mild prior favoring smaller correction when scores tie
        score -= abs(cand) * 0.05
        if score > best_score:
            best_score = score
            best_delta = cand

    return nominal_shift + best_delta


def _choose_clean_seam(notes_a, notes_b_shifted, ov_start: float, ov_end: float) -> float:
    """Pick the cleanest seam point inside the middle 60% of [ov_start, ov_end].

    Minimizes the number of notes actively sounding across the seam, with a
    gentle preference for staying near the center of the overlap window.
    """
    ov_len = ov_end - ov_start
    if ov_len <= 0.2:
        return (ov_start + ov_end) * 0.5

    lo = ov_start + ov_len * 0.20
    hi = ov_end - ov_len * 0.20
    mid = (ov_start + ov_end) * 0.5

    best_t = mid
    best_cost = float("inf")
    steps = max(10, int(round((hi - lo) / 0.025)))
    for i in range(steps + 1):
        t = lo + (hi - lo) * (i / steps)
        # Count notes crossing t in A and B
        crossing_a = sum(1 for n in notes_a if n["onset"] < t - 0.015 and n["offset"] > t + 0.015)
        crossing_b = sum(1 for n in notes_b_shifted if n["onset"] < t - 0.015 and n["offset"] > t + 0.015)
        # Penalize cutting right on top of an onset
        near_onset = sum(1 for n in notes_b_shifted if abs(n["onset"] - t) < 0.025)
        center_bias = abs(t - mid) / max(0.1, ov_len) * 0.5
        cost = crossing_a + crossing_b + near_onset * 2.0 + center_bias
        if cost < best_cost:
            best_cost = cost
            best_t = t
    return best_t


def stitch_midis(chunks):
    """Seamlessly stitch a list of transcribed chunks into one MIDI byte stream.

    `chunks`: list of dicts, each with:
      - midi: bytes (SMF MIDI)
      - crop_start: float (seconds in original song)
      - crop_end: float (seconds in original song)

    Returns (midi_bytes, seam_info_list).
    """
    valid = [c for c in chunks if c.get("midi")]
    if not valid:
        return None, []
    if len(valid) == 1:
        return valid[0]["midi"], []

    parsed = [parse_midi_events(c["midi"]) for c in valid]

    # Accumulate merged events in global song seconds (starting at 0)
    base_start = float(valid[0].get("crop_start", 0.0))
    merged_notes = [dict(n) for n in parsed[0]["notes"]]
    merged_pedals = [dict(p) for p in parsed[0]["pedals"]]
    merged_tempos = [dict(tp) for tp in parsed[0]["tempos"]]
    merged_time_sigs = [dict(ts) for ts in parsed[0]["time_sigs"]]
    merged_programs = dict(parsed[0]["programs"])

    prev_shift = 0.0
    seam_info = []

    for i in range(1, len(valid)):
        cur_p = parsed[i]
        prev_crop_start = float(valid[i - 1].get("crop_start", 0.0))
        prev_crop_end = float(valid[i - 1].get("crop_end", prev_crop_start + parsed[i - 1]["duration"]))
        cur_crop_start = float(valid[i].get("crop_start", prev_crop_end))
        cur_crop_end = float(valid[i].get("crop_end", cur_crop_start + cur_p["duration"]))

        # Nominal shift of chunk i relative to chunk 0's start
        nominal_shift = prev_shift + (cur_crop_start - prev_crop_start)
        ov_start = nominal_shift
        ov_end = prev_shift + (prev_crop_end - prev_crop_start)

        if ov_end > ov_start + 0.15:
            shift = _find_best_shift(merged_notes, cur_p["notes"], nominal_shift, ov_start, ov_end)
            shifted_b = [{**n, "onset": n["onset"] + shift, "offset": n["offset"] + shift}
                         for n in cur_p["notes"]]
            t_seam = _choose_clean_seam(merged_notes, shifted_b, max(shift, ov_start), ov_end)
        else:
            shift = nominal_shift
            shifted_b = [{**n, "onset": n["onset"] + shift, "offset": n["offset"] + shift}
                         for n in cur_p["notes"]]
            t_seam = shift

        seam_info.append({
            "chunk": i,
            "nominal_shift": round(nominal_shift, 4),
            "aligned_shift": round(shift, 4),
            "correction_ms": round((shift - nominal_shift) * 1000.0, 1),
            "seam_sec": round(t_seam, 4),
        })

        # Keep notes from merged_notes starting before t_seam
        kept_a = [n for n in merged_notes if n["onset"] < t_seam]

        # Notes from chunk B starting at/after t_seam, plus handle cross-seam sustains
        b_crossing = [n for n in shifted_b if n["onset"] < t_seam and n["offset"] > t_seam + 0.02]
        b_after = [n for n in shifted_b if n["onset"] >= t_seam]

        # 1) For notes in A that cross t_seam, extend them seamlessly if B has a
        #    matching sustained note or re-onset within 120ms of t_seam.
        consumed_b = set()
        for na in kept_a:
            if na["offset"] > t_seam - 0.05:
                # Look for matching pitch already active in B at t_seam
                matched = False
                for nb in b_crossing:
                    if nb["pitch"] == na["pitch"] and nb["channel"] == na["channel"]:
                        na["offset"] = max(na["offset"], nb["offset"])
                        matched = True
                        break
                if not matched:
                    # Check if B starts the same pitch right at t_seam (within 110ms)
                    for idx_b, nb in enumerate(b_after):
                        if idx_b in consumed_b:
                            continue
                        if (nb["pitch"] == na["pitch"] and nb["channel"] == na["channel"]
                                and nb["onset"] - t_seam <= 0.11):
                            na["offset"] = max(na["offset"], nb["offset"])
                            consumed_b.add(idx_b)
                            break

        # 2) Deduplicate notes in b_after that duplicate a note in kept_a very close to t_seam
        recent_a = [n for n in kept_a if t_seam - n["onset"] <= 0.09]
        for idx_b, nb in enumerate(b_after):
            if idx_b in consumed_b:
                continue
            dup = False
            for na in recent_a:
                if (na["pitch"] == nb["pitch"] and na["channel"] == nb["channel"]
                        and abs(nb["onset"] - na["onset"]) <= 0.09):
                    na["offset"] = max(na["offset"], nb["offset"])
                    dup = True
                    break
            if not dup:
                kept_a.append(nb)

        merged_notes = sorted(kept_a, key=lambda n: (n["onset"], n["pitch"]))

        # Merge pedals cleanly across t_seam
        kept_ped = [p for p in merged_pedals if p["time"] < t_seam]
        b_ped = [{**p, "time": p["time"] + shift} for p in cur_p["pedals"] if p["time"] + shift >= t_seam]
        # Ensure pedal state doesn't get stuck if chunk A ended with pedal down and chunk B starts without pedal
        if kept_ped and kept_ped[-1]["value"] >= 64:
            if not b_ped or (b_ped[0]["time"] - t_seam > 1.5 and b_ped[0]["value"] >= 64):
                kept_ped.append({"time": t_seam, "channel": kept_ped[-1]["channel"], "value": 0})
        merged_pedals = kept_ped + b_ped

        # Merge tempos and time signatures across t_seam
        merged_tempos = [tp for tp in merged_tempos if tp["time"] < t_seam]
        for tp in cur_p["tempos"]:
            t_abs = tp["time"] + shift
            if t_abs >= t_seam:
                merged_tempos.append({"time": t_abs, "us_per_quarter": tp["us_per_quarter"]})
            elif t_abs <= t_seam:
                # Track active tempo entering chunk B at t_seam
                active_b_uspq = tp["us_per_quarter"]
        if cur_p["tempos"]:
            # Add active tempo of chunk B at t_seam if it differs noticeably
            b_at_seam = cur_p["tempos"][0]["us_per_quarter"]
            for tp in cur_p["tempos"]:
                if tp["time"] + shift <= t_seam:
                    b_at_seam = tp["us_per_quarter"]
            if not merged_tempos or abs(merged_tempos[-1]["us_per_quarter"] - b_at_seam) > 5000:
                merged_tempos.append({"time": t_seam, "us_per_quarter": b_at_seam})

        merged_time_sigs = [ts for ts in merged_time_sigs if ts["time"] < t_seam]
        for ts in cur_p["time_sigs"]:
            t_abs = ts["time"] + shift
            if t_abs >= t_seam:
                merged_time_sigs.append({**ts, "time": t_abs})

        for ch, prog in cur_p["programs"].items():
            merged_programs.setdefault(ch, prog)

        prev_shift = shift

    midi_out = write_midi_events(
        merged_notes,
        pedals=merged_pedals,
        tempos=merged_tempos,
        time_sigs=merged_time_sigs,
        programs=merged_programs,
        ppq=parsed[0]["ppq"],
    )
    return midi_out, seam_info


# ---------------------------------------------------------------------------
# Seamless ScoreModel stitching (MusicXML / MSCZ / MSCX)
# ---------------------------------------------------------------------------

def _model_pos_to_sec(model: ic.ScoreModel, pos: F) -> float:
    """Convert a ScoreModel whole-note Fraction position to seconds."""
    tempos = sorted(model.tempos or [(F(0), 120.0)], key=lambda x: x[0])
    if tempos[0][0] > F(0):
        tempos.insert(0, (F(0), tempos[0][1]))
    sec = 0.0
    cur_pos = F(0)
    cur_bpm = tempos[0][1] or 120.0
    for tp_pos, bpm in tempos[1:]:
        if tp_pos >= pos:
            break
        if tp_pos > cur_pos:
            sec += float(tp_pos - cur_pos) * 4.0 * 60.0 / cur_bpm
            cur_pos = tp_pos
        cur_bpm = bpm or cur_bpm
    if pos > cur_pos:
        sec += float(pos - cur_pos) * 4.0 * 60.0 / cur_bpm
    return sec


def _model_bars(model: ic.ScoreModel):
    """Return list of (bar_start_F, bar_len_F, bar_start_sec) covering model.end."""
    bars = []
    idx = 0
    while idx < 5000:
        s, ln = ic._bar_span(model, idx)
        if s >= model.end and idx > 0:
            break
        bars.append((s, ln, _model_pos_to_sec(model, s)))
        idx += 1
        if s + ln >= model.end:
            break
    return bars


def _nearest_bar_start(model: ic.ScoreModel, target_sec: float) -> F:
    """Find the bar boundary in `model` closest to `target_sec`."""
    bars = _model_bars(model)
    if not bars:
        return F(0)
    # Include model.end as a candidate boundary too
    cands = [(s, sec) for s, _, sec in bars] + [(model.end, _model_pos_to_sec(model, model.end))]
    best_pos = cands[0][0]
    best_err = abs(cands[0][1] - target_sec)
    for pos, sec in cands[1:]:
        err = abs(sec - target_sec)
        if err < best_err:
            best_err = err
            best_pos = pos
    return best_pos


def _clone_note(n: ic.Note, onset_shift: F, clip_end: F = None) -> ic.Note:
    nn = ic.Note(
        onset=n.onset + onset_shift,
        dur=n.dur,
        step=n.step,
        alter=n.alter,
        octave=n.octave,
        vel=n.vel,
        nid=None,
    )
    if clip_end is not None and nn.onset + nn.dur > clip_end:
        nn.dur = max(F(1, 64), clip_end - nn.onset)
    nn.fingering = n.fingering
    nn.tie_start = n.tie_start
    nn.tie_stop = n.tie_stop
    nn.tie_next_dt = n.tie_next_dt
    nn.tie_prev_dt = n.tie_prev_dt
    nn.accidental = n.accidental
    nn.is_grace = n.is_grace
    nn.grace_slash = n.grace_slash
    nn.grace_order = n.grace_order
    nn.ornaments = list(n.ornaments)
    nn.articulations = list(n.articulations)
    nn.arpeggio = n.arpeggio
    nn.fermata = n.fermata
    nn.slur_starts = []
    nn.slur_stops = []
    nn.gliss_starts = []
    nn.gliss_stops = []
    return nn


def stitch_models(chunks, title: str = "Songscription score", seam_info=None):
    """Seamlessly stitch multiple ScoreModels at aligned bar boundaries.

    `chunks`: list of dicts with:
      - model: ic.ScoreModel
      - crop_start: float
      - crop_end: float

    Returns a single unified ic.ScoreModel.
    """
    valid = [c for c in chunks if c.get("model") is not None]
    if not valid:
        return None
    if len(valid) == 1:
        m0 = copy.deepcopy(valid[0]["model"])
        m0.title = title
        return m0

    # Build a lookup of MIDI-refined seam times by chunk index (if available)
    seam_by_idx = {}
    for s in (seam_info or []):
        seam_by_idx[s["chunk"]] = s

    out = ic.ScoreModel()
    out.title = title
    out.divisions = valid[0]["model"].divisions
    out.instrument_name = valid[0]["model"].instrument_name

    # Map (xml_voice, staff_index) -> VoiceBuf
    voice_map = {}

    def get_voice(xml_voice, staff_index):
        k = (xml_voice, staff_index)
        if k not in voice_map:
            vb = ic.VoiceBuf(xml_voice, staff_index)
            voice_map[k] = vb
            out.voices.append(vb)
        return voice_map[k]

    # Compute local [trim_start_F, trim_end_F] for each chunk
    # For chunk i, we cut at the bar boundary closest to the seam time
    trim_starts = [F(0)] * len(valid)
    trim_ends = [c["model"].end for c in valid]

    cum_shift_sec = 0.0
    for i in range(1, len(valid)):
        prev_m = valid[i - 1]["model"]
        cur_m = valid[i]["model"]
        prev_cs = float(valid[i - 1].get("crop_start", 0.0))
        prev_ce = float(valid[i - 1].get("crop_end", prev_cs + _model_pos_to_sec(prev_m, prev_m.end)))
        cur_cs = float(valid[i].get("crop_start", prev_ce))

        si = seam_by_idx.get(i)
        if si:
            t_seam_global = si["seam_sec"]
            cur_shift_sec = si["aligned_shift"]
        else:
            cur_shift_sec = cum_shift_sec + (cur_cs - prev_cs)
            ov_end = cum_shift_sec + (prev_ce - prev_cs)
            t_seam_global = (cur_shift_sec + ov_end) * 0.5 if ov_end > cur_shift_sec else cur_shift_sec

        # Convert global seam time into local seconds for prev_m and cur_m
        prev_local_sec = max(0.0, t_seam_global - cum_shift_sec)
        cur_local_sec = max(0.0, t_seam_global - cur_shift_sec)

        cut_prev = _nearest_bar_start(prev_m, prev_local_sec)
        cut_cur = _nearest_bar_start(cur_m, cur_local_sec)

        # Guard against zero-length slices
        if cut_prev > trim_starts[i - 1]:
            trim_ends[i - 1] = cut_prev
        if cut_cur < cur_m.end:
            trim_starts[i] = cut_cur

        cum_shift_sec = cur_shift_sec

    # Concatenate trimmed chunks onto `out`
    cursor = F(0)
    for idx, c in enumerate(valid):
        m = c["model"]
        t0 = trim_starts[idx]
        t1 = trim_ends[idx]
        if t1 <= t0:
            continue
        shift = cursor - t0

        # Active metre / key / tempo / clefs at t0 -> emit at `cursor` if changed
        def active_at(seq, pos):
            val = None
            for p, *rest in seq:
                if p <= pos:
                    val = tuple(rest)
                else:
                    break
            return val

        act_m = active_at(m.metres, t0)
        if act_m and (not out.metres or out.metres[-1][1:] != act_m):
            out.metres.append((cursor, act_m[0], act_m[1]))
        for p, b, bt in m.metres:
            if t0 < p < t1:
                out.metres.append((p + shift, b, bt))

        act_k = active_at(m.keys, t0)
        if act_k and (not out.keys or out.keys[-1][1:] != act_k):
            out.keys.append((cursor, act_k[0]))
        for p, fifths in m.keys:
            if t0 < p < t1:
                out.keys.append((p + shift, fifths))

        act_t = active_at(m.tempos, t0)
        if act_t and (not out.tempos or abs(out.tempos[-1][1] - act_t[0]) > 0.5):
            out.tempos.append((cursor, act_t[0]))
        for p, bpm in m.tempos:
            if t0 < p < t1:
                out.tempos.append((p + shift, bpm))

        for p, lbl in m.tempo_labels.items():
            if t0 <= p < t1:
                out.tempo_labels[p + shift] = lbl

        for p, val in m.dynamics:
            if t0 <= p < t1:
                out.dynamics.append((p + shift, val))

        for p, sym in m.dyn_marks:
            if t0 <= p < t1:
                out.dyn_marks.append((p + shift, sym))

        for p, txt in m.chords:
            if t0 <= p < t1:
                out.chords.append((p + shift, txt))

        for st_idx, clefs in m.staff_clefs.items():
            dst = out.staff_clefs.setdefault(st_idx, [])
            act_c = active_at(clefs, t0)
            if act_c and (not dst or dst[-1][1] != act_c[0]):
                dst.append((cursor, act_c[0]))
            for p, cname in clefs:
                if t0 < p < t1:
                    dst.append((p + shift, cname))

        for d in m.directions:
            p = d.get("pos")
            if p is not None and t0 <= p < t1:
                nd = dict(d)
                nd["pos"] = p + shift
                out.directions.append(nd)

        for vb in m.voices:
            dst_v = get_voice(vb.xml_voice, vb.staff_index)
            for ev in vb.events:
                if ev.get("kind") != "note":
                    continue
                for n in ev["pieces"]:
                    if t0 <= n.onset < t1:
                        nn = _clone_note(n, shift, clip_end=cursor + (t1 - t0))
                        # Clear broken ties at seam boundaries
                        if n.onset == t0:
                            nn.tie_stop = False
                            nn.tie_prev_dt = None
                        if n.onset + n.dur >= t1:
                            nn.tie_start = False
                            nn.tie_next_dt = None
                        dst_v.add_note(nn)

        cursor += (t1 - t0)

    out.end = cursor
    if not out.metres:
        out.metres = [(F(0), 4, 4)]
    out.metres.sort(key=lambda x: x[0])
    out.keys.sort(key=lambda x: x[0])
    out.tempos.sort(key=lambda x: x[0])
    out.dynamics.sort(key=lambda x: x[0])
    out.dyn_marks.sort(key=lambda x: x[0])
    out.chords.sort(key=lambda x: x[0])
    for vb in out.voices:
        vb.build_chords()

    # Recompute divisions across all stitched chunks so every onset/dur is integral
    dens = {4, 12}
    def _touch(fr):
        dens.add(fr.denominator)
    _touch(out.end)
    for pos, beats, bt in out.metres:
        _touch(pos); _touch(F(beats, bt))
    for pos, fifths in out.keys:
        _touch(pos)
    for pos, bpm in out.tempos:
        _touch(pos)
    for pos, val in out.dynamics:
        _touch(pos)
    for vb in out.voices:
        for ev in vb.events:
            _touch(ev["onset"])
            for pc in ev["pieces"]:
                _touch(pc.onset); _touch(pc.dur)
    div_q = 1
    for dd in sorted(dens):
        if div_q > 100000:
            break
        div_q = math.lcm(div_q, dd)
    out.divisions = div_q
    out._bars = None
    ic._plan_measures(out)
    ic._assign_fingerings(out)

    return out
