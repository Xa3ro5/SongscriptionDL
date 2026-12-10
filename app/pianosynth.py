#!/usr/bin/env python3
"""Pure-Python MIDI (SMF) parser + additive piano synthesiser -> MP3 via lameenc."""

import struct
from fractions import Fraction as F

try:
    import numpy as np
    import lameenc
    HAS_AUDIO = True
except Exception:  # pragma: no cover
    HAS_AUDIO = False


def parse_midi(data: bytes):
    """Minimal SMF parser -> dict(ppq, tracks=[{name, notes:[(start_sec_ready_ticks...)]}], tempos)"""
    if data[:4] != b"MThd":
        raise ValueError("not a MIDI file")
    fmt, ntrk, ppq = struct.unpack(">HHH", data[8:14])
    pos, tracks = 14, []

    def vlq(d, p):
        v = 0
        while True:
            b = d[p]; p += 1
            v = (v << 7) | (b & 0x7F)
            if not b & 0x80:
                return v, p

    while pos < len(data):
        assert data[pos:pos + 4] == b"MTrk", f"bad chunk at {pos}"
        ln = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        tracks.append(data[pos + 8:pos + 8 + ln])
        pos += 8 + ln

    tempos = []  # (tick, microseconds per quarter)
    all_notes = []  # (track, tick_on, tick_off, pitch, velocity)
    for ti, trk in enumerate(tracks):
        p, tick, run = 0, 0, None
        open_notes = {}
        while p < len(trk):
            delta, p = vlq(trk, p)
            tick += delta
            st = trk[p]
            if st == 0xFF:
                mt = trk[p + 1]
                ln2, p2 = vlq(trk, p + 2)
                dat = trk[p2:p2 + ln2]
                p = p2 + ln2
                if mt == 0x51 and len(dat) == 3:
                    tempos.append((tick, int.from_bytes(dat, "big")))
            elif st & 0xF0 == 0x90 and trk[p + 2] > 0:
                run = st
                pitch, vel = trk[p + 1], trk[p + 2]
                open_notes.setdefault(pitch, []).append((tick, vel))
                p += 3
            elif st & 0xF0 == 0x80 or (st & 0xF0 == 0x90 and trk[p + 2] == 0):
                run = st
                pitch = trk[p + 1]
                starts = open_notes.pop(pitch, [])
                if starts:
                    t0, v0 = starts.pop(0)
                    if open_notes.get(pitch):
                        pass
                    all_notes.append((ti, t0, tick, pitch, v0))
                p += 3
            elif st & 0xF0 in (0xB0, 0xA0, 0xE0):
                run = st
                p += 3
            elif st & 0xF0 in (0xC0, 0xD0):
                run = st
                p += 2
            else:
                # running status
                if run is None:
                    break
                eff = run
                if eff & 0xF0 == 0x90 and trk[p + 1] > 0:
                    pitch, vel = trk[p], trk[p + 1]
                    open_notes.setdefault(pitch, []).append((tick, vel))
                    p += 2
                elif eff & 0xF0 == 0x80 or (eff & 0xF0 == 0x90 and trk[p + 1] == 0):
                    pitch = trk[p]
                    starts = open_notes.pop(pitch, [])
                    if starts:
                        t0, v0 = starts.pop(0)
                        all_notes.append((ti, t0, tick, pitch, v0))
                    p += 2
                else:
                    p += 2
        for pitch, starts in open_notes.items():
            for t0, v0 in starts:
                all_notes.append((ti, t0, tick + ppq, pitch, v0))

    tempos.sort()
    if not tempos:
        tempos = [(0, 500000)]
    # prepend default tempo if first event is later
    if tempos[0][0] > 0:
        tempos.insert(0, (0, 500000))
    return {"ppq": ppq, "notes": all_notes, "tempos": tempos}


def ticks_to_seconds(midi):
    """Convert absolute note ticks to seconds honouring the tempo map."""
    ppq = midi["ppq"]
    tempos = midi["tempos"]

    def t2s(tick):
        sec = 0.0
        prev_tick, prev_us = tempos[0]
        for tk, us in tempos[1:]:
            if tk <= tick:
                sec += (tk - prev_tick) * prev_us / (ppq * 1e6)
                prev_tick, prev_us = tk, us
            else:
                break
        sec += (tick - prev_tick) * prev_us / (ppq * 1e6)
        return sec

    return t2s


def synth_mp3(midi_data: bytes, bpm_scale: float = 1.0, kbps: int = 192, quality_tail: float = 1.6):
    """Render the MIDI to an MP3 bytes object.

    bpm_scale multiplies playback tempo (>1 = faster). Additive piano model.
    """
    if not HAS_AUDIO:
        raise RuntimeError("Missing audio deps. Run: pip install numpy lameenc")

    midi = parse_midi(midi_data)
    t2s = ticks_to_seconds(midi)
    notes = [(t2s(t0), max(t2s(t1), t2s(t0) + 0.05), pitch, vel)
             for (_ti, t0, t1, pitch, vel) in midi["notes"]]
    if not notes:
        raise RuntimeError("MIDI contains no notes")
    if bpm_scale != 1.0:
        notes = [(t0 / bpm_scale, t1 / bpm_scale, p, v) for t0, t1, p, v in notes]

    SR = 44100
    total = max(t1 for _t0, t1, _p, _v in notes)
    total += quality_tail
    n = int(total * SR) + SR // 4
    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)

    rng_harm = np.arange(1, 7)
    harm_amp = np.array([1.0, 0.55, 0.34, 0.18, 0.10, 0.06]) / rng_harm ** 0.9

    for t0, t1, pitch, vel in notes:
        f0 = 440.0 * 2 ** ((pitch - 69) / 12)
        amp = (max(vel, 1) / 127.0) ** 1.6
        dur = (t1 - t0) + 0.35  # release tail baked in
        length = int(dur * SR)
        if length <= 8:
            continue
        start = int(t0 * SR)
        if start >= n:
            continue
        end = min(start + length, n)
        tt = np.arange(end - start, dtype=np.float64) / SR

        # inharmonic partial frequencies + brightness rolled off with register
        bright = min(1.0, 5200.0 / f0)
        env_attack = np.clip(tt / 0.004, 0, 1)
        tau = max(0.9, 3.4 - 0.028 * pitch / 12)
        env_decay = np.exp(-tt / tau)
        rel_mask = np.ones_like(tt)
        note_len_s = (t1 - t0)
        rel_idx = int(note_len_s * SR)
        fade = np.clip((tt - note_len_s) / 0.3, 0, 1)
        rel_mask = 1.0 - 0.97 * fade
        env = env_attack * env_decay * rel_mask * bright

        wave = np.zeros(end - start, dtype=np.float64)
        for k in range(6):
            fk = f0 * (k + 1) * (1 + 0.00035 * (k + 1) ** 2)
            if fk > SR / 2 - 2000:
                break
            phase = 2 * np.pi * fk * tt + 0.7 * k
            wave += harm_amp[k] * np.sin(phase) * (0.6 + 0.4 / (k + 1))
        wave *= amp * env

        pan = min(0.7, max(-0.7, (pitch - 60) / 42))
        gl = (1 - pan) / 1.55
        gr = (1 + pan) / 1.55
        L[start:end] += wave * gl
        R[start:end] += wave * gr

    # gentle hall + soft limiting
    import math
    L = np.tanh(L * 1.15)
    R = np.tanh(R * 1.15)
    peak = max(float(np.max(np.abs(L))), float(np.max(np.abs(R))), 1e-9)
    gain = 0.89 / peak
    L *= gain
    R *= gain
    pcm = np.empty(n * 2, dtype=np.int16)
    pcm[0::2] = (L * 32767).astype(np.int16)
    pcm[1::2] = (R * 32767).astype(np.int16)

    enc = lameenc.Encoder()
    enc.set_bit_rate(kbps)
    enc.set_in_sample_rate(SR)
    enc.set_channels(2)
    enc.set_quality(2)
    data = enc.encode(pcm.tobytes())
    data += enc.flush()
    return bytes(data), total - quality_tail


def raw_quarters(midi_data: bytes):
    """How many quarter-notes the raw MIDI spans (to scale against the score)."""
    midi = parse_midi(midi_data)
    if not midi["notes"]:
        return None
    last = max(max(t0, t1) for _ti, t0, t1, _p, _v in midi["notes"])
    return last / midi["ppq"]
