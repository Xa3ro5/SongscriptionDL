#!/usr/bin/env python3
"""
Performance piano notes + beat grid -> engraved grand-staff score.

Input (dict written by engine/piano_engine.py as transcription.json):
    notes:     [[onset_s, offset_s, midi_pitch, velocity], ...]   key-release offsets
    pedals:    [[down_s, up_s], ...]                              sustain pedal
    beats:     [s, ...]                                           Beat This! beats
    downbeats: [s, ...]                                           Beat This! downbeats

Output: Score with .musicxml (str), .midi (bytes, quantized + tempo-mapped so it
still plays in sync with the recording) and .summary (dict).

Notation pipeline:
    beat grid (tempo octave fix, meter + bar phase from downbeats)
    -> per-beat subdivision choice (Viterbi over 8th/16th/32nd vs triplet grids)
    -> onset/offset quantization on the tempo map (rubato safe)
    -> left/right hand split (running hand centres + span limits)
    -> up to 2 voices per staff, legato/pedal gap filling
    -> key detection + diatonic spelling, metrical note splitting, tuplets, ties
    -> MusicXML 4.0 (dynamics, pedal, tempo) and a tempo-mapped score MIDI

Stdlib only (runs inside the main server on any Python 3.10+).
"""

import bisect
import io
import math
import statistics
import struct

DIV = 24  # MusicXML divisions per quarter (16th=6, 32nd=3, 8th triplet=8, 16th triplet=4)

DEFAULTS = {
    "vel_floor": 14,        # drop ghost notes quieter than this (separation bleed)
    "min_dur": 0.03,        # drop notes shorter than this (seconds)
    "pedal_fill": True,     # extend notes through sustain pedal up to the next note in the voice
    "pedal_clean": True,    # trim pedal-smeared arpeggio tails while keeping Ped. marks
    "max_voices": 2,        # voices per staff
    "allow_32nd": False,    # keep rhythms readable (up to 16th + triplets); enable only for dense ornaments
    "allow_triplets": True,
    "time_sig": "auto",     # "auto" or "4/4", "3/4", "6/8", "2/4", "12/8", "5/4", "7/8"
    "key_sig": "auto",      # "auto" or e.g. "C major", "D minor", "Bb major"
    "use_pm2s_hands": True, # use PM2S neural hand-part separation when available
}


# ------------------------------------------------------------------ helpers

def _median(xs, default=0.0):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else default


def _mode(xs, default=None):
    if not xs:
        return default
    counts = {}
    for x in xs:
        counts[x] = counts.get(x, 0) + 1
    return max(counts.items(), key=lambda kv: (kv[1], -abs(kv[0] - 4) if isinstance(kv[0], int) else 0))[0]


# ------------------------------------------------------------------ beat grid

class Grid:
    """Beat times -> continuous beat position (tempo map), meter and bar phase."""

    def __init__(self, beats, downbeats, t_min, t_max):
        b = sorted(float(x) for x in (beats or []) if x is not None and x >= 0)
        b = [x for i, x in enumerate(b) if i == 0 or x - b[i - 1] > 0.08]
        if len(b) < 4:
            b = [i * 0.5 for i in range(int(max(t_max, 2.0) / 0.5) + 2)]
        dbs = sorted(float(x) for x in (downbeats or []) if x is not None and x >= 0)

        ibi = _median([b[i + 1] - b[i] for i in range(len(b) - 1)], 0.5)
        # tempo octave: keep the notated beat between ~45 and ~200 BPM
        while 60.0 / ibi > 200 and len(b) >= 8:
            def hits(seq):
                return sum(1 for d in dbs if min(abs(d - x) for x in seq) < 0.07)
            even, odd = b[0::2], b[1::2]
            b = even if hits(even) >= hits(odd) else odd
            ibi *= 2
        while 60.0 / ibi < 45:
            nb = []
            for i in range(len(b) - 1):
                nb += [b[i], (b[i] + b[i + 1]) / 2]
            nb.append(b[-1])
            b = nb
            ibi /= 2

        # extrapolate so every note maps inside the grid
        while b[0] > t_min - 0.05:
            step = b[1] - b[0] if len(b) > 1 else ibi
            b.insert(0, b[0] - max(step, 0.1))
        while b[-1] < t_max + 0.05:
            step = b[-1] - b[-2] if len(b) > 1 else ibi
            b.append(b[-1] + max(step, 0.1))
        self.b = b
        self.ibi = ibi

        # meter + bar phase from downbeats snapped to beat indices
        idx = []
        for d in dbs:
            i = bisect.bisect_left(b, d)
            best = None
            for j in (i - 1, i):
                if 0 <= j < len(b) and abs(b[j] - d) < 0.3 * ibi:
                    if best is None or abs(b[j] - d) < abs(b[best] - d):
                        best = j
            if best is not None and (not idx or best != idx[-1]):
                idx.append(best)
        gaps = [idx[i + 1] - idx[i] for i in range(len(idx) - 1)]
        gaps = [g for g in gaps if 2 <= g <= 7]
        num = _mode(gaps, 4)
        if num in (5, 7) and gaps.count(num) < 0.6 * len(gaps):
            num = 4
        self.num = num
        phase = _mode([j % num for j in idx], 0) if idx else 0
        self.shift = (num - phase) % num  # grid beat i -> score beat i + shift

    def pos(self, t):
        b = self.b
        i = bisect.bisect_right(b, t) - 1
        i = min(max(i, 0), len(b) - 2)
        return i + (t - b[i]) / (b[i + 1] - b[i])

    def time(self, p):
        b = self.b
        i = int(math.floor(p))
        i = min(max(i, 0), len(b) - 2)
        return b[i] + (p - i) * (b[i + 1] - b[i])

    def ibi_at(self, i):
        i = min(max(int(i), 0), len(self.b) - 2)
        return self.b[i + 1] - self.b[i]


# ------------------------------------------------------------------ quantizer

SIMPLE_SUBS = (1, 2, 4, 8, 3, 6)
SIMPLE_PEN = {1: 0.0, 2: 0.25, 4: 1.15, 8: 3.2, 3: 1.0, 6: 2.8}
COMPOUND_SUBS = (1, 3, 6, 12)
COMPOUND_PEN = {1: 0.0, 3: 0.25, 6: 0.9, 12: 3.0}
TERNARY = {3, 6}


def _choose_subdivisions(grid, clusters, subs, pen, family_switch=1.2):
    """Viterbi over beats: per-beat subdivision minimizing timing error + complexity.

    Musical guardrails:
      - A single isolated offbeat note in a beat is rubato, NEVER a spurious triplet
        (triplets require >= 2 notes in the beat with at least one near 1/3 or 2/3, or a
        genuine fast triple-subdivision pattern).
      - A single isolated rubato note in a beat should not flip an eighth-note piece to
        jerky 16th + dotted-eighth unless fast consecutive notes (< 0.38 beat apart) exist.
    """
    nbeats = len(grid.b)
    per_beat = [[] for _ in range(nbeats)]
    for c in clusters:
        i = int(math.floor(c["pos"]))
        if 0 <= i < nbeats:
            per_beat[i].append(c["pos"] - i)
    INF = float("inf")
    cost = [{s: 0.0 for s in subs}]
    back = []
    for i in range(nbeats):
        ibi = grid.ibi_at(i)
        frs = sorted(per_beat[i])
        n_ev = len(frs)
        min_gap = min((frs[k + 1] - frs[k] for k in range(n_ev - 1)), default=1.0)
        next_has_downbeat = (i + 1 < nbeats) and any(f < 0.14 for f in per_beat[i + 1])
        # Count notes that actually sit near ternary positions (1/3 or 2/3, not 0 or 1/2)
        n_trip_hits = sum(1 for fr in frs if min(abs(fr - 1 / 3), abs(fr - 2 / 3)) < 0.075)
        # A genuine triplet in simple meter has 3 evenly spaced intervals (not rubato 8th + 16th)
        trip_even = False
        if n_ev >= 3 and n_trip_hits >= 2:
            gaps_t = [frs[k + 1] - frs[k] for k in range(n_ev - 1)] + [1.0 - frs[-1] + frs[0]]
            min_gt = min(gaps_t)
            max_gt = max(gaps_t)
            trip_even = (min_gt > 0.18) and (max_gt / max(min_gt, 1e-6) <= 1.38)
        has_fast_16th = (n_ev >= 2 and min_gap < 0.37) or (n_ev >= 3)
        # In slow tempos (<= 100 BPM), a genuine 16th-note pickup near 3/4 of the beat
        # (e.g. 0.62..0.84 before a downbeat) must not collapse onto beat 1 of the next bar
        has_pickup_16th = (ibi >= 0.58) and any(0.62 <= fr <= 0.85 for fr in frs)

        emit = {}
        for s in subs:
            e = 0.0
            q_slots = []
            for fr in frs:
                qi = int(round(fr * s))
                q = qi / s
                err = abs(fr - q) * ibi
                # Gentle 34ms window absorbs rubato, with high cap (18.0) so 120ms+ errors
                # are never tied with 40ms errors
                e += min((err / 0.034) ** 2, 18.0)
                q_slots.append((fr, qi))
            # Strongly penalize collapsing two distinct sequential notes (>= 65ms apart)
            # onto the exact same quantized grid slot (turns melody into a wrong chord!)
            for k in range(len(q_slots) - 1):
                if q_slots[k][1] == q_slots[k + 1][1] and (q_slots[k + 1][0] - q_slots[k][0]) * ibi >= 0.065:
                    e += 12.0
            # Strongly penalize snapping a late pickup note (fr <= 0.84) onto the next beat's downbeat
            if next_has_downbeat:
                for fr, qi in q_slots:
                    if qi == s and fr <= 0.84 and (1.0 - fr) * ibi >= 0.08:
                        e += 10.0
            is_simple = (subs != COMPOUND_SUBS)
            p_extra = 0.0
            if n_ev > 0:
                if s in TERNARY and is_simple:
                    # A true 8th-triplet has 3 evenly spaced notes on 0, 1/3, 2/3;
                    # a true 16th-sextuplet (s=6) requires >= 5 fast notes in the beat
                    if (s == 3 and not trip_even) or (s == 6 and n_ev < 5):
                        p_extra += 14.0
                elif s == 4 and is_simple and not (has_fast_16th or has_pickup_16th):
                    # Don't snap a single slightly early/late rubato eighth note onto a 16th grid
                    p_extra += 2.2
                elif s == 8 and is_simple and (n_ev < 3 or min_gap > 0.20):
                    p_extra += 8.0
            emit[s] = e + (pen[s] + p_extra if n_ev else pen[s] * 0.05)
        if i == 0:
            cost = [emit]
            back.append({s: s for s in subs})
            continue
        prev = cost[-1]
        row, bk = {}, {}
        for s in subs:
            best, arg = INF, s
            for sp in subs:
                tr = family_switch if ((sp in TERNARY) != (s in TERNARY)) else 0.0
                v = prev[sp] + tr
                if v < best:
                    best, arg = v, sp
            row[s] = best + emit[s]
            bk[s] = arg
        cost.append(row)
        back.append(bk)
    s = min(cost[-1], key=cost[-1].get)
    path = [s]
    for i in range(nbeats - 1, 0, -1):
        s = back[i][s]
        path.append(s)
    path.reverse()
    occupied = [bool(x) for x in per_beat]
    return path, occupied


# ------------------------------------------------------------------ spelling / key

KK_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KK_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
STEPS = ["C", "D", "E", "F", "G", "A", "B"]
STEP_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
MAJOR_NAMES = {-7: "Cb", -6: "Gb", -5: "Db", -4: "Ab", -3: "Eb", -2: "Bb", -1: "F", 0: "C",
               1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#"}
MINOR_NAMES = {-7: "Ab", -6: "Eb", -5: "Bb", -4: "F", -3: "C", -2: "G", -1: "D", 0: "A",
               1: "E", 2: "B", 3: "F#", 4: "C#", 5: "G#", 6: "D#", 7: "A#"}


def _corr(a, b):
    ma, mb = sum(a) / 12, sum(b) / 12
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    return num / (da * db) if da and db else 0.0


def detect_key(notes):
    """Krumhansl-Kessler key finding on a duration-weighted pitch-class profile."""
    hist = [0.0] * 12
    for n in notes:
        hist[n["pitch"] % 12] += min(n["off"] - n["on"], 2.0) * (0.5 + n["vel"] / 127)
    if sum(hist) <= 0:
        return 0, "major", 0.0
    best = (-2, 0, "major")
    for tonic in range(12):
        rot = hist[tonic:] + hist[:tonic]
        for mode, prof in (("major", KK_MAJOR), ("minor", KK_MINOR)):
            r = _corr(rot, prof)
            if r > best[0]:
                best = (r, tonic, mode)
    r, tonic, mode = best
    maj_pc = tonic if mode == "major" else (tonic + 3) % 12
    fifths = (maj_pc * 7) % 12
    if fifths > 6:
        fifths -= 12
    return fifths, mode, r


def _keysig_alters(fifths):
    order_sharp = ["F", "C", "G", "D", "A", "E", "B"]
    order_flat = ["B", "E", "A", "D", "G", "C", "F"]
    m = {s: 0 for s in STEPS}
    if fifths > 0:
        for s in order_sharp[:fifths]:
            m[s] = 1
    elif fifths < 0:
        for s in order_flat[:-fifths]:
            m[s] = -1
    return m


def spelling_table(fifths, mode):
    """pitch class -> (step, alter) for the detected key."""
    ks = _keysig_alters(fifths)
    table = {}
    for s in STEPS:
        table[(STEP_PC[s] + ks[s]) % 12] = (s, ks[s])
    maj_pc = (fifths * 7) % 12
    tonic_pc = maj_pc if mode == "major" else (maj_pc + 9) % 12
    for pc in range(12):
        if pc in table:
            continue
        best = None
        for s in STEPS:
            for alt in (-1, 0, 1):
                if (STEP_PC[s] + alt) % 12 != pc:
                    continue
                c = abs(alt - ks[s]) * 1.0
                if fifths > 0 and alt < ks[s]:
                    c += 0.5
                if fifths < 0 and alt > ks[s]:
                    c += 0.5
                if fifths == 0:
                    pref = {1: 1, 3: -1, 6: 1, 8: (1 if mode == "minor" else -1), 10: -1}.get(pc, 0)
                    if pref and alt != pref:
                        c += 0.4
                if (s, alt) in (("C", -1), ("F", -1), ("E", 1), ("B", 1)):
                    c += 0.7
                if best is None or c < best[0]:
                    best = (c, s, alt)
        table[pc] = (best[1], best[2])
    if mode == "minor":
        # raised 6th/7th of minor: leading tone is always a raised 7th degree
        lt = (tonic_pc + 11) % 12
        t_step = None
        for s in STEPS:
            if (STEP_PC[s] + ks[s]) % 12 == tonic_pc:
                t_step = s
        if t_step:
            s7 = STEPS[(STEPS.index(t_step) + 6) % 7]
            table[lt] = (s7, (lt - STEP_PC[s7] + 6) % 12 - 6)
    return table


def spell(pitch, table):
    step, alt = table[pitch % 12]
    octave = (pitch - alt) // 12 - 1
    return step, alt, octave


# ------------------------------------------------------------------ hands & biomechanics

def _max_span(pitches):
    return (max(pitches) - min(pitches)) if len(pitches) >= 2 else 0


def split_hands(groups, use_pm2s_prior=False):
    """groups: list of lists of note dicts sharing one onset tick (time order).
    Sets n['hand'] = 0 (right, treble) or 1 (left, bass).

    When use_pm2s_prior=True, uses PM2S neural hand labels as a strong musical prior
    while enforcing real human hand biomechanics:
      - Monotone non-crossing split per chord (LH <= RH)
      - Max playable span <= 12-14 semitones per hand (huge penalty above 14st!)
      - Max 5 fingers per hand (huge penalty above 5 notes!)
      - Smooth running hand centres & held-note reach compatibility
    """
    c = [67.0, 48.0]  # running centres: right, left
    held = [[], []]
    last_used = [0, 0]
    for gi, grp in enumerate(groups):
        ton = grp[0]["ton"]
        for h in (0, 1):
            held[h] = [n for n in held[h] if n["toff"] > ton]
        ps = sorted(grp, key=lambda n: n["pitch"])

        # Fast path: if PM2S prior is present, already monotone (non-crossing),
        # <= 5 notes per hand, span <= 12 semitones in both hands, AND register-coherent
        # (no single LH accompaniment top note flickering into RH far below RH center) -> trust PM2S!
        if use_pm2s_prior and all("pm2s_hand" in n for n in ps):
            lh_p = [n["pitch"] for n in ps if n["pm2s_hand"] == 1]
            rh_p = [n["pitch"] for n in ps if n["pm2s_hand"] == 0]
            ok_mono = (not lh_p) or (not rh_p) or (max(lh_p) <= min(rh_p))
            ok_span = (_max_span(lh_p) <= 12) and (_max_span(rh_p) <= 12)
            ok_cnt = (len(lh_p) <= 5) and (len(rh_p) <= 5)
            # Guard against PM2S flickering the top note of a LH chord (e.g. Eb4 in [G3,C4,Eb4])
            # into RH when RH melody is an octave+ higher
            ok_coh = True
            if lh_p and len(rh_p) == 1 and rh_p[0] <= 66 and (c[0] - rh_p[0]) >= 11 and (rh_p[0] - min(lh_p)) <= 10:
                ok_coh = False
            if rh_p and len(lh_p) == 1 and lh_p[0] >= 58 and (lh_p[0] - c[1]) >= 11 and (max(rh_p) - lh_p[0]) <= 10:
                ok_coh = False
            if ok_mono and ok_span and ok_cnt and ok_coh:
                for n in ps:
                    n["hand"] = n["pm2s_hand"]
                for h in (0, 1):
                    part = [n for n in ps if n["hand"] == h]
                    if part:
                        m = sum(n["pitch"] for n in part) / len(part)
                        c[h] = 0.65 * c[h] + 0.35 * m
                        held[h] += part
                        last_used[h] = gi
                continue

        best = None
        for k in range(len(ps) + 1):
            L, R = ps[:k], ps[k:]
            cost = 0.0
            for n in L:
                cost += abs(n["pitch"] - c[1]) / 6.0 + max(0, n["pitch"] - 68) / 4.0
                if use_pm2s_prior and n.get("pm2s_hand") == 1:
                    cost -= 2.4
            for n in R:
                cost += abs(n["pitch"] - c[0]) / 6.0 + max(0, 52 - n["pitch"]) / 4.0
                if use_pm2s_prior and n.get("pm2s_hand") == 0:
                    cost -= 2.4
            for h, part in ((0, R), (1, L)):
                p_cur = [n["pitch"] for n in part]
                if p_cur:
                    sp = _max_span(p_cur)
                    if sp > 12:
                        cost += (sp - 12) * 5.0
                    if sp > 14:
                        cost += (sp - 14) * 35.0
                    if len(p_cur) > 5:
                        cost += (len(p_cur) - 5) * 45.0
                # Soft reach check against currently held notes in same hand
                allp = p_cur + [n["pitch"] for n in held[h]]
                if len(allp) >= 2:
                    sp_all = max(allp) - min(allp)
                    if sp_all > 14:
                        cost += (sp_all - 14) * 1.4
            if best is None or cost < best[0]:
                best = (cost, k)
        k = best[1]
        for i, n in enumerate(ps):
            n["hand"] = 1 if i < k else 0
        for h in (0, 1):
            part = [n for n in ps if n["hand"] == h]
            if part:
                m = sum(n["pitch"] for n in part) / len(part)
                c[h] = 0.65 * c[h] + 0.35 * m
                held[h] += part
                last_used[h] = gi
            elif gi - last_used[h] > 8:
                c[h] += ((67.0 if h == 0 else 48.0) - c[h]) * 0.1
        if c[0] - c[1] < 7:
            mid = (c[0] + c[1]) / 2
            c[0], c[1] = mid + 3.5, mid - 3.5


def smooth_stray_hands(notes, bt):
    """Fix 1-2 stray notes that briefly jump to the wrong hand inside a single-hand passage
    (e.g. 1-2 LH accompaniment notes flickering into RH or vice versa)."""
    groups = {}
    for n in notes:
        groups.setdefault(n["ton"], []).append(n)
    tons = sorted(groups)
    # Build per-tick single-hand summary
    for idx in range(1, len(tons) - 1):
        t_cur = tons[idx]
        t_prev = tons[idx - 1]
        t_next = tons[idx + 1]
        if t_cur - t_prev > bt * 2 or t_next - t_cur > bt * 2:
            continue
        g_cur = groups[t_cur]
        g_prev = groups[t_prev]
        g_next = groups[t_next]
        # Only inspect single-hand ticks flanked by ticks using the opposite hand
        hands_cur = {n["hand"] for n in g_cur}
        if len(hands_cur) != 1:
            continue
        h = next(iter(hands_cur))
        other = 1 - h
        p_prev_other = [n["pitch"] for n in g_prev if n["hand"] == other]
        p_next_other = [n["pitch"] for n in g_next if n["hand"] == other]
        p_prev_same = [n["pitch"] for n in g_prev if n["hand"] == h]
        p_next_same = [n["pitch"] for n in g_next if n["hand"] == h]
        if not (p_prev_other and p_next_other) or (p_prev_same and p_next_same):
            continue
        cur_p = [n["pitch"] for n in g_cur]
        if len(cur_p) > 3 or _max_span(cur_p) > 12:
            continue
        mid_cur = sum(cur_p) / len(cur_p)
        mid_other = (sum(p_prev_other) / len(p_prev_other) + sum(p_next_other) / len(p_next_other)) / 2.0
        # Must sit right inside the flanking hand's register (<= 6 semitones)
        if abs(mid_cur - mid_other) <= 6.0:
            # And not deeply in the opposite clef's extreme register
            if (other == 1 and max(cur_p) <= 67) or (other == 0 and min(cur_p) >= 53):
                for n in g_cur:
                    n["hand"] = other


def _clean_pedal_bass_retriggers(notes, pedal_ticks, bt, bar_ticks):
    """Remove sympathetic sustain-pedal bass re-triggers inside wide chords.

    Runs BEFORE split_hands so a phantom re-triggered bass note (e.g. F2=41 ringing under
    sustain pedal while LH plays [G3, C4]) doesn't force split_hands to push C4 into RH
    or create impossible 19-31 semitone LH spans.
    """
    def in_pedal(t):
        for p0, p1 in pedal_ticks:
            if p0 - bt // 4 <= t <= p1 + bt // 4:
                return True
            if p0 > t + bt // 4:
                break
        return False

    groups = {}
    for n in notes:
        groups.setdefault(n["ton"], []).append(n)

    last_bass = {}  # pitch -> (ton, note_dict)
    drop_set = set()
    max_lookback = int(bar_ticks * 1.5)

    for ton, grp in sorted(groups.items()):
        # Inspect the bass/accompaniment register (<= 66, F#4) at this tick
        low_reg = sorted([n for n in grp if n["pitch"] <= 66], key=lambda n: n["pitch"])
        ped = in_pedal(ton)
        active = list(low_reg)
        while len(active) >= 2 and (active[-1]["pitch"] - active[0]["pitch"]) > 14:
            lo = active[0]
            if lo["pitch"] > 52:
                break
            prev = last_bass.get(lo["pitch"])
            if prev is None and (lo["pitch"] + 12) in last_bass:
                prev = last_bass[lo["pitch"] + 12]
            if prev is None and (lo["pitch"] - 12) in last_bass:
                prev = last_bass[lo["pitch"] - 12]
            if prev is not None:
                prev_ton, prev_note = prev
                dt = ton - prev_ton
                if 0 < dt <= (max_lookback if ped else bt * 2):
                    prev_note["toff"] = max(prev_note["toff"], min(lo["toff"], prev_ton + bar_ticks))
                    drop_set.add(id(lo))
                    active.pop(0)
                    continue
            break

        for n in active:
            if n["pitch"] <= 52:
                last_bass[n["pitch"]] = (ton, n)

    if not drop_set:
        return notes, 0
    return [n for n in notes if id(n) not in drop_set], len(drop_set)


def enforce_playability(notes):
    """Hard biomechanical safety pass:
      1. Max 5 simultaneous notes per hand (human hand has 5 fingers; keeps outer bass/melody + loudest inner tones).
      2. Prunes quiet chromatic bleed clusters (3 adjacent semitones or 2-note semitone typo bleed).
      3. Prunes quiet/isolated impossible outliers (> 15 semitone span in one hand) or flags genuine rolled chords as arpeggiated.
    Returns cleaned notes list + count of pruned physically impossible ghost notes.
    """
    groups = {}
    for n in notes:
        groups.setdefault((n["ton"], n["hand"]), []).append(n)

    kept = []
    pruned = 0
    for (ton, h), grp in sorted(groups.items()):
        grp.sort(key=lambda n: n["pitch"])

        # 1a. Remove quiet middle chromatic-cluster bleed (p-1, p, p+1 all simultaneous)
        if len(grp) >= 3:
            drop_ids = set()
            for i in range(1, len(grp) - 1):
                if grp[i]["pitch"] - grp[i - 1]["pitch"] == 1 and grp[i + 1]["pitch"] - grp[i]["pitch"] == 1:
                    if grp[i]["vel"] < min(grp[i - 1]["vel"], grp[i + 1]["vel"]) - 8:
                        drop_ids.add(i)
            if drop_ids:
                pruned += len(drop_ids)
                grp = [n for i, n in enumerate(grp) if i not in drop_ids]

        # 1b. Remove 2-note simultaneous semitone bleed/typo inside chords (3+ notes) when one
        # of the adjacent semitones is clearly a quiet or ultra-short ghost
        if len(grp) >= 3:
            drop_ids = set()
            for i in range(len(grp) - 1):
                a, b = grp[i], grp[i + 1]
                if b["pitch"] - a["pitch"] == 1:
                    da = a["off"] - a["on"]
                    db = b["off"] - b["on"]
                    if (a["vel"] < b["vel"] - 14) or (da < 0.075 and db >= 0.12 and a["vel"] <= b["vel"]):
                        drop_ids.add(i)
                    elif (b["vel"] < a["vel"] - 14) or (db < 0.075 and da >= 0.12 and b["vel"] <= a["vel"]):
                        drop_ids.add(i + 1)
            if drop_ids:
                pruned += len(drop_ids)
                grp = [n for i, n in enumerate(grp) if i not in drop_ids]

        # 2. Enforce max 5 fingers per hand (always keep lowest + highest, then highest velocity)
        if len(grp) > 5:
            outer = [grp[0], grp[-1]]
            inner = sorted(grp[1:-1], key=lambda n: -n["vel"])[:3]
            pruned += len(grp) - 5
            grp = sorted(outer + inner, key=lambda n: n["pitch"])

        # 3. Check extreme span (> 15 semitones in a single hand)
        while len(grp) >= 3 and (grp[-1]["pitch"] - grp[0]["pitch"]) > 15:
            lo, hi = grp[0], grp[-1]
            span = hi["pitch"] - lo["pitch"]
            raw_spread = max(n["on"] for n in grp) - min(n["on"] for n in grp)
            lo_is_oct = any(x["pitch"] == lo["pitch"] + 12 for x in grp[1:])
            hi_is_oct = any(x["pitch"] == hi["pitch"] - 12 for x in grp[:-1])
            lo_gap = grp[1]["pitch"] - lo["pitch"]
            hi_gap = hi["pitch"] - grp[-2]["pitch"]
            if lo["vel"] < 52 or (lo_is_oct and lo["vel"] <= hi["vel"]) or (span > 17 and raw_spread < 0.04 and lo_gap >= 10 and lo["vel"] < 72):
                grp.pop(0)
                pruned += 1
            elif hi["vel"] < 52 or (hi_is_oct and hi["vel"] < lo["vel"]) or (span > 17 and raw_spread < 0.04 and hi_gap >= 10 and hi["vel"] < 72):
                grp.pop()
                pruned += 1
            else:
                # Genuine wide rolled chord -> mark as arpeggiated so it's physically playable!
                for n in grp:
                    n["arpeggio"] = n.get("arpeggio") or "up"
                break

        # 2-note impossible span (> 16st): drop quiet/unrolled ghost note if present, else mark rolled arpeggio
        if len(grp) == 2 and (grp[1]["pitch"] - grp[0]["pitch"]) > 16:
            raw_spread = abs(grp[1]["on"] - grp[0]["on"])
            if min(grp[0]["vel"], grp[1]["vel"]) < 46 or (grp[1]["pitch"] - grp[0]["pitch"] > 18 and raw_spread < 0.035 and min(grp[0]["vel"], grp[1]["vel"]) < 68):
                grp.pop(0 if grp[0]["vel"] <= grp[1]["vel"] else 1)
                pruned += 1
            else:
                for n in grp:
                    n["arpeggio"] = n.get("arpeggio") or "up"

        # Mark genuine rolled chords (any 2+ note chord spanning >= 13st, or 3+ note monotone roll >= 48ms)
        if len(grp) >= 2:
            raw_ons = [n["on"] for n in grp]
            spread = max(raw_ons) - min(raw_ons)
            span = grp[-1]["pitch"] - grp[0]["pitch"]
            is_mono_roll = (len(grp) >= 3 and spread >= 0.048 and
                            (all(grp[i]["on"] <= grp[i + 1]["on"] + 0.008 for i in range(len(grp) - 1)) or
                             all(grp[i]["on"] >= grp[i + 1]["on"] - 0.008 for i in range(len(grp) - 1))))
            if span >= 13 or is_mono_roll:
                first_p = min(grp, key=lambda n: n["on"])["pitch"]
                last_p = max(grp, key=lambda n: n["on"])["pitch"]
                arp_dir = "down" if first_p > last_p + 4 else "up"
                for n in grp:
                    n["arpeggio"] = n.get("arpeggio") or arp_dir

        kept.extend(grp)
    kept.sort(key=lambda n: (n["ton"], n["pitch"]))
    return kept, pruned


# ------------------------------------------------------------------ voices

def assign_voices(notes, bt):
    """One staff: returns {1: [event], 2: [event]}; event = dict(start, end, notes).

    Uses publisher-style polyphony rules so sustain-pedal overhangs and adjacent
    melody notes stay clean in Voice 1 instead of exploding into messy Voice 2 ties.
    Voice 2 is used ONLY for genuine sustained contrapuntal voices (long held bass
    or held melody clearly separated in pitch from the moving line).
    """
    groups = {}
    for n in notes:
        groups.setdefault(n["ton"], []).append(n)
    ev = {1: [], 2: []}

    def busy(v, t):
        return ev[v] and ev[v][-1]["end"] > t

    def trunc(v, t):
        e = ev[v][-1]
        e["end"] = t

    def is_true_polyphony(held_ev, new_ev, ton):
        """True iff held_ev should keep ringing in a separate voice while new_ev enters."""
        rem = held_ev["end"] - ton
        # Must sustain meaningfully past the new attack (at least 1.5 beats, not a brief overhang)
        if rem < int(bt * 1.5):
            return False
        hp = [n["pitch"] for n in held_ev["notes"]]
        np_ = [n["pitch"] for n in new_ev["notes"]]
        # Must be cleanly separated in register (>= 5 semitones, no voice crossing)
        sep_above = min(hp) - max(np_)
        sep_below = min(np_) - max(hp)
        if max(sep_above, sep_below) < 5:
            return False
        return True

    for ton in sorted(groups):
        grp = groups[ton]
        # Unify durations within a simultaneous chord unless one voice clearly holds >= 2 beats longer
        # AND is separated by >= 7 semitones (genuine held bass or held melody)
        grp.sort(key=lambda n: n["pitch"])
        layers = [grp]
        if len(grp) >= 2:
            durs = [n["toff"] - ton for n in grp]
            if max(durs) - min(durs) >= int(bt * 2.0):
                long_n = [n for n in grp if (n["toff"] - ton) >= max(durs) - bt // 2]
                short_n = [n for n in grp if n not in long_n]
                if long_n and short_n:
                    lp = [n["pitch"] for n in long_n]
                    sp = [n["pitch"] for n in short_n]
                    if min(lp) - max(sp) >= 7:
                        layers = [long_n, short_n]
                    elif min(sp) - max(lp) >= 7:
                        layers = [short_n, long_n]

        mk = []
        for layer in layers:
            # Use median/upper-quartile end for unified chord (prevents 1 stray ringing note from dragging whole chord)
            ends = sorted(n["toff"] for n in layer)
            end = ends[len(ends) // 2]
            mk.append({"start": ton, "end": max(end, ton + bt // 4), "notes": sorted(layer, key=lambda n: n["pitch"])})

        if len(mk) == 1:
            e = mk[0]
            if not busy(1, ton):
                ev[1].append(e)
                continue
            last1 = ev[1][-1]
            if not is_true_polyphony(last1, e, ton):
                trunc(1, ton)
                ev[1].append(e)
            elif not busy(2, ton):
                # Keep higher register in Voice 1 (stems up), lower register in Voice 2 (stems down)
                if min(n["pitch"] for n in e["notes"]) >= max(n["pitch"] for n in last1["notes"]) and \
                        (not ev[2] or ev[2][-1]["end"] <= last1["start"]):
                    ev[1].pop()
                    ev[2].append(last1)
                    ev[1].append(e)
                else:
                    ev[2].append(e)
            else:
                last2 = ev[2][-1]
                # Route to whichever voice matches its pitch register cleanly
                m1 = sum(n["pitch"] for n in last1["notes"]) / len(last1["notes"])
                m2 = sum(n["pitch"] for n in last2["notes"]) / len(last2["notes"])
                me = sum(n["pitch"] for n in e["notes"]) / len(e["notes"])
                if abs(me - m2) < abs(me - m1):
                    trunc(2, ton)
                    ev[2].append(e)
                else:
                    trunc(1, ton)
                    ev[1].append(e)
        else:
            up, lo = mk
            if busy(1, ton):
                trunc(1, ton)
            ev[1].append(up)
            if busy(2, ton):
                trunc(2, ton)
            ev[2].append(lo)

    for v in (1, 2):
        ev[v] = [e for e in ev[v] if e["end"] > e["start"]]
    return ev


def fill_gaps(events, bt, bar_ticks, pedal_ticks, pedal_fill):
    """Close articulation micro-gaps; hold notes through sustain pedal (sheet-music style,
    accounting for realistic pianist re-pedaling just before the next chord/barline)."""
    def pedal_cover(a, b):
        for p0, p1 in pedal_ticks:
            if p0 <= a + bt // 4 and p1 >= b - bt // 2:
                return True
            if p0 > a + bt // 4:
                break
        return False

    for k, e in enumerate(events):
        nxt = events[k + 1]["start"] if k + 1 < len(events) else None
        dur = e["end"] - e["start"]
        if nxt is None:
            continue
        gap = nxt - e["end"]
        if gap <= 0:
            continue
        if gap <= max(bt // 3, dur // 2):
            e["end"] = nxt
        elif pedal_fill and pedal_cover(e["end"], nxt):
            e["end"] = min(nxt, e["start"] + 2 * bar_ticks)


# ------------------------------------------------------------------ durations

_TYPE = {96 * 2: "breve", 96: "whole", 48: "half", 24: "quarter", 12: "eighth", 6: "16th", 3: "32nd"}


def _value(ticks):
    """ticks (binary) -> (type, dots) or None."""
    if ticks in _TYPE:
        return _TYPE[ticks], 0
    if ticks * 2 % 3 == 0 and (ticks * 2 // 3) in _TYPE and ticks * 2 // 3 >= 3:
        return _TYPE[ticks * 2 // 3], 1
    return None


BIN_VALUES = sorted([t for t in range(3, 193) if _value(t)], reverse=True)


class Engraver:
    def __init__(self, num, compound, bt, tuplet_beats):
        self.num = num
        self.compound = compound
        self.bt = bt
        self.bar = num * bt
        self.tuplet_beats = tuplet_beats  # set of score beat indices with triplet grid

    def pieces(self, start, end, bar_start, rest):
        """Split [start, end) inside one bar into notatable pieces.
        Returns [(pos, ticks, type, dots, tuplet)] ; tuplet = None | (actual, normal)."""
        out = []
        bt, bar = self.bt, self.bar
        t = start
        guard = 0
        while t < end and guard < 400:
            guard += 1
            rel = t - bar_start
            beat_i = rel // bt
            beat_start = bar_start + beat_i * bt
            beat_end = beat_start + bt
            gbeat = beat_start // bt
            on_beat = (rel % bt == 0)
            trip = (not self.compound) and gbeat in self.tuplet_beats
            if trip and not (on_beat and end >= beat_end):
                seg_end = min(end, beat_end)
                ln = seg_end - t
                # triplet values (3:2): 4=16th 8=8th 12=dotted 8th 16=quarter
                for v, ty, dots in ((16, "quarter", 0), (12, "eighth", 1), (8, "eighth", 0),
                                    (6, "16th", 1), (4, "16th", 0), (2, "32nd", 0)):
                    if v <= ln:
                        out.append((t, v, ty, dots, (3, 2)))
                        t += v
                        break
                else:
                    out.append((t, ln, "32nd", 0, (3, 2)))
                    t += ln
                continue
            limit = min(end, bar_start + bar)
            if on_beat:
                L = None
                for v in BIN_VALUES:
                    if v > limit - t:
                        continue
                    if v > bt:
                        # spanning beats must not land inside a triplet beat
                        end_v = t + v
                        if (end_v - bar_start) % bt and (not self.compound) and \
                                ((end_v // bt) in self.tuplet_beats):
                            continue
                    if not self._allowed_on_beat(rel, v, rest):
                        continue
                    L = v
                    break
                if L is None:
                    L = min(limit - t, 3)
            else:
                L = None
                # syncopation: off-beat quarter (8th-quarter-8th), simple meter, notes only
                if (not rest) and (not self.compound) and rel % bt == bt // 2 and \
                        t + bt <= limit and ((t + bt) // bt) not in self.tuplet_beats and \
                        (gbeat + 1) not in self.tuplet_beats:
                    L = bt
                if L is None:
                    room = min(limit, beat_end) - t
                    for v in BIN_VALUES:
                        if v <= room:
                            L = v
                            break
                    if L is None:
                        L = room
            ty, dots = _value(L) or ("32nd", 0)
            out.append((t, L, ty, dots, None))
            t += L
        return out

    def _allowed_on_beat(self, rel, v, rest):
        bt, num = self.bt, self.num
        if v < bt:
            return True
        if rel + v > self.bar:
            return False
        if self.compound:
            if v % bt != 0 and v != 2 * bt // 3:
                return v < bt
            if num == 4 and rel < 2 * bt < rel + v and rel != 0:
                return False
            return True
        if v % bt != 0:  # dotted quarter / dotted half style values
            if rest:
                return False
            if num == 4 and rel < 2 * bt < rel + v and rel != 0:
                return False
            return True
        if rest:
            beats = v // bt
            if beats == 1:
                return True
            if num == 4:
                return (beats == 2 and rel in (0, 2 * bt)) or (beats == 4 and rel == 0)
            if num == 3:
                return rel == 0 and beats in (2, 3) and _value(v) is not None
            return rel == 0
        if num == 4 and rel < 2 * bt < rel + v and rel != 0:
            return rel == bt and v == 2 * bt
        return True


# ------------------------------------------------------------------ score

class Score:
    def __init__(self):
        self.musicxml = ""
        self.midi = b""
        self.summary = {}


_KEY_PARSE = {
    "c major": (0, "major"), "a minor": (0, "minor"),
    "g major": (1, "major"), "e minor": (1, "minor"),
    "d major": (2, "major"), "b minor": (2, "minor"),
    "a major": (3, "major"), "f# minor": (3, "minor"), "gb minor": (3, "minor"),
    "e major": (4, "major"), "c# minor": (4, "minor"), "db minor": (4, "minor"),
    "b major": (5, "major"), "g# minor": (5, "minor"), "ab minor": (5, "minor"),
    "f# major": (6, "major"), "d# minor": (6, "minor"),
    "gb major": (-6, "major"), "eb minor": (-6, "minor"),
    "db major": (-5, "major"), "bb minor": (-5, "minor"),
    "ab major": (-4, "major"), "f minor": (-4, "minor"),
    "eb major": (-3, "major"), "c minor": (-3, "minor"),
    "bb major": (-2, "major"), "g minor": (-2, "minor"),
    "f major": (-1, "major"), "d minor": (-1, "minor"),
}


def parse_key_override(key_str):
    s = (key_str or "").strip().lower()
    if not s or s == "auto":
        return None
    return _KEY_PARSE.get(s)


def parse_time_override(ts_str):
    """Return (num_beats, is_compound) or None."""
    s = (ts_str or "").strip().lower()
    if not s or s == "auto" or "/" not in s:
        return None
    try:
        a, b = [int(x) for x in s.split("/", 1)]
    except ValueError:
        return None
    if b == 8 and a in (6, 9, 12):
        return a // 3, True
    if b == 4 and 2 <= a <= 7:
        return a, False
    if (a, b) == (2, 2):
        return 2, False
    return None


def _clean_pedal_arpeggio_tails(notes, pedal_ticks, bt):
    """Transkun V2 predicts acoustic note offsets (often extended to sustain-pedal release).
    For sequential arpeggiated notes in the same hand that all terminate together at a pedal lift,
    trim non-bass notes to the next onset in that hand so sheet music shows clean rhythms + Ped.
    instead of tangled multi-voice ties, while keeping genuine held bass notes intact."""
    if not pedal_ticks:
        return
    ped_ends = [p1 for _, p1 in pedal_ticks]

    def near_pedal_end(t):
        i = bisect.bisect_left(ped_ends, t)
        for j in (i - 1, i):
            if 0 <= j < len(ped_ends) and abs(ped_ends[j] - t) <= bt // 2:
                return True
        return False

    for h in (0, 1):
        h_notes = [n for n in notes if n["hand"] == h]
        if len(h_notes) < 3:
            continue
        by_on = {}
        for n in h_notes:
            by_on.setdefault(n["ton"], []).append(n)
        onsets = sorted(by_on)
        for idx, ton in enumerate(onsets[:-1]):
            nxt_on = onsets[idx + 1]
            grp = by_on[ton]
            # Only act if this chord/note ends at a pedal lift beyond the next onset
            # and is a sequential arpeggio (single note or 2-note step, not a big sustained chord)
            if len(grp) > 2:
                continue
            for n in grp:
                if n["toff"] <= nxt_on:
                    continue
                if not near_pedal_end(n["toff"]):
                    continue
                # Keep lowest bass note of LH sustained if it's genuinely low & below the next onset
                nxt_min_p = min(x["pitch"] for x in by_on[nxt_on])
                if h == 1 and n["pitch"] <= 55 and n["pitch"] < nxt_min_p - 4:
                    continue
                # Keep top melody note in RH if it's significantly above accompaniment
                nxt_max_p = max(x["pitch"] for x in by_on[nxt_on])
                if h == 0 and n["pitch"] > nxt_max_p + 5 and (n["toff"] - ton) <= bt * 4:
                    continue
                # Otherwise this tail is sustain-pedal resonance: trim cleanly to the next onset
                if nxt_on - ton >= bt // 8:
                    n["toff"] = nxt_on


_PM2S_FIFTHS = {
    "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7,
    "F": -1, "Bb": -2, "Eb": -3, "Ab": -4, "Db": -5, "Gb": -6, "Cb": -7,
    "Am": 0, "Em": 1, "Bm": 2, "F#m": 3, "C#m": 4, "G#m": 5, "D#m": 6,
    "Dm": -1, "Gm": -2, "Cm": -3, "Fm": -4, "Bbm": -5, "Ebm": -6,
}


def engrave(data, title="Piano transcription", opts=None):
    o = dict(DEFAULTS)
    o.update(opts or {})
    raw_notes_in = data.get("notes", [])
    raw_hands_in = data.get("hands")
    has_pm2s_hands = (
        o.get("use_pm2s_hands", True)
        and isinstance(raw_hands_in, list)
        and len(raw_hands_in) == len(raw_notes_in)
    )
    raw = []
    for idx, row in enumerate(raw_notes_in):
        on, off, p, v = float(row[0]), float(row[1]), int(row[2]), float(row[3])
        if off - on < o["min_dur"] or v < o["vel_floor"] or not (21 <= p <= 108):
            continue
        item = {"on": on, "off": max(off, on + 0.03), "pitch": p, "vel": v}
        if has_pm2s_hands and raw_hands_in[idx] in (0, 1):
            item["pm2s_hand"] = int(raw_hands_in[idx])
        raw.append(item)
    raw.sort(key=lambda n: (n["on"], n["pitch"]))
    sc = Score()
    if not raw:
        raise ValueError("no piano notes were detected")
    t_min = min(n["on"] for n in raw)
    t_max = max(n["off"] for n in raw)
    grid = Grid(data.get("beats"), data.get("downbeats"), t_min, t_max)

    # onset clusters (chords played together; 55ms absorbs slight expressive chord rolls)
    clusters = []
    for n in raw:
        if clusters and n["on"] - clusters[-1]["t0"] <= 0.055:
            clusters[-1]["notes"].append(n)
        else:
            clusters.append({"t0": n["on"], "notes": [n]})
    for c in clusters:
        c["pos"] = grid.pos(_median([n["on"] for n in c["notes"]]))

    subs = tuple(
        s for s in SIMPLE_SUBS
        if (o["allow_32nd"] or s != 8) and (o["allow_triplets"] or s not in TERNARY)
    )
    pen = {s: SIMPLE_PEN[s] for s in subs}
    ts_ovr = parse_time_override(o.get("time_sig"))
    path, occ = _choose_subdivisions(grid, clusters, subs, pen)
    tern = sum(1 for s, oc in zip(path, occ) if oc and s in TERNARY)
    busy_beats = sum(1 for oc in occ if oc)
    if ts_ovr is not None:
        num_ovr, compound = ts_ovr
        grid.num = num_ovr
        grid.shift = 0
    else:
        compound = o["allow_triplets"] and busy_beats >= 8 and tern >= 0.6 * busy_beats and grid.num in (2, 3, 4)
    if compound:
        path, occ = _choose_subdivisions(grid, clusters, COMPOUND_SUBS, COMPOUND_PEN)
    bt = 36 if compound else 24
    num = grid.num
    bar = num * bt
    shift = grid.shift

    def tick_of(p, sub):
        i = int(math.floor(p))
        q = round((p - i) * sub) / sub
        return (i + shift) * bt + int(round(q * bt))

    def sub_at(i, for_offset=False):
        i = min(max(i, 0), len(path) - 1)
        s = path[i]
        if for_offset and s == 1:
            s = 3 if compound else 2
        return s

    for c in clusters:
        i = int(math.floor(c["pos"]))
        ton = tick_of(c["pos"], sub_at(i))
        step = bt // sub_at(i)
        for n in c["notes"]:
            n["ton"] = ton
            po = grid.pos(n["off"])
            toff = tick_of(po, sub_at(int(math.floor(po)), True))
            n["toff"] = max(toff, ton + step)

    # same pitch cannot sound twice: dedupe and cut overlaps
    by_pitch = {}
    for n in raw:
        by_pitch.setdefault(n["pitch"], []).append(n)
    keep = []
    for p, lst in by_pitch.items():
        lst.sort(key=lambda n: (n["ton"], -n["toff"]))
        prev = None
        for n in lst:
            if prev is not None and n["ton"] == prev["ton"]:
                prev["toff"] = max(prev["toff"], n["toff"])
                prev["vel"] = max(prev["vel"], n["vel"])
                continue
            if prev is not None and prev["toff"] > n["ton"]:
                prev["toff"] = n["ton"]
            keep.append(n)
            prev = n
    notes = sorted(keep, key=lambda n: (n["ton"], n["pitch"]))

    # trim leading empty bars
    first_bar = notes[0]["ton"] // bar
    if first_bar > 0:
        off = first_bar * bar
        for n in notes:
            n["ton"] -= off
            n["toff"] -= off
        shift -= first_bar * num
    tick0_beats = -shift  # grid beat index at score tick 0

    # pedal in ticks
    pedal_ticks = []
    for row in data.get("pedals", []) or []:
        p0, p1 = float(row[0]), float(row[1])
        if p1 - p0 < 0.08:
            continue
        a, b = grid.pos(p0), grid.pos(p1)
        ta = tick_of(a, max(sub_at(int(a)), 2 if not compound else 3))
        tb = tick_of(b, max(sub_at(int(b)), 2 if not compound else 3))
        if tb - ta >= bt // 4 and tb > 0:
            pedal_ticks.append((max(ta, 0), tb))
    pedal_ticks.sort()
    merged = []
    for a, b in pedal_ticks:
        if merged and a < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    pedal_ticks = merged

    # Clean sympathetic sustain-pedal bass re-triggers BEFORE hand splitting
    notes, pruned_retrig = _clean_pedal_bass_retriggers(notes, pedal_ticks, bt, bar)

    # hands: use PM2S neural predictions as a musical prior + enforce real human biomechanics
    used_pm2s_hands = bool(notes) and all("pm2s_hand" in n for n in notes)
    groups = {}
    for n in notes:
        groups.setdefault(n["ton"], []).append(n)
    split_hands([groups[k] for k in sorted(groups)], use_pm2s_prior=used_pm2s_hands)
    smooth_stray_hands(notes, bt)
    notes, pruned_impossible = enforce_playability(notes)
    pruned_impossible += pruned_retrig

    if o.get("pedal_clean"):
        _clean_pedal_arpeggio_tails(notes, pedal_ticks, bt)

    # Clamp overly long decaying tails past the final note onset (+ 1 full bar max)
    # so a 6-second pedal resonance doesn't create an empty trailing tie-only measure.
    last_onset = max(n["ton"] for n in notes)
    max_tail_tick = ((last_onset // bar) + 2) * bar
    for n in notes:
        if n["toff"] > max_tail_tick:
            n["toff"] = max(n["ton"] + bt // 2, max_tail_tick)

    # Mark crisp staccato & dynamic accents from real acoustic duration / velocity
    all_vels = [n["vel"] for n in notes]
    for idx, n in enumerate(notes):
        raw_dur = n["off"] - n["on"]
        in_ped = any(p0 <= n["ton"] <= p1 for p0, p1 in pedal_ticks)
        notated_sec = (n["toff"] - n["ton"]) / float(bt) * grid.ibi
        if (not in_ped) and raw_dur < 0.13 and notated_sec >= 0.24 and raw_dur < 0.42 * notated_sec:
            n["staccato"] = True
        lo_i = max(0, idx - 6)
        hi_i = min(len(all_vels), idx + 7)
        loc_med = _median(all_vels[lo_i:hi_i], n["vel"])
        if n["vel"] >= 78 and (n["vel"] - loc_med) >= 20:
            n["accent"] = True

    # voices per staff
    staves = {}
    for h in (0, 1):
        ev = assign_voices([n for n in notes if n["hand"] == h], bt)
        if o["max_voices"] < 2 and ev[2]:
            ev[1] = sorted(ev[1] + ev[2], key=lambda e: e["start"])
            ev[2] = []
            for k in range(len(ev[1]) - 1):
                ev[1][k]["end"] = min(ev[1][k]["end"], ev[1][k + 1]["start"])
        for v in (1, 2):
            fill_gaps(ev[v], bt, bar, pedal_ticks, o["pedal_fill"])
        staves[h] = ev

    end_tick = max(e["end"] for h in staves for v in staves[h] for e in staves[h][v])
    nbars = max(1, -(-end_tick // bar))

    # key + spelling (cross-check ambiguous Krumhansl-Kessler key with PM2S neural key signature)
    k_ovr = parse_key_override(o.get("key_sig"))
    if k_ovr is not None:
        fifths, mode = k_ovr
        key_r = 1.0
    else:
        fifths, mode, key_r = detect_key(notes)
        pm2s_keys = data.get("pm2sKeys") or []
        if key_r < 0.72 and pm2s_keys:
            klabel = str(pm2s_keys[0][1]).strip()
            if klabel in _PM2S_FIFTHS:
                fifths = _PM2S_FIFTHS[klabel]
    table = spelling_table(fifths, mode)

    # tuplet beats (score beat indices)
    tuplet_beats = set()
    if not compound:
        for i, s in enumerate(path):
            if s in TERNARY:
                tuplet_beats.add(i + grid.shift - (first_bar * num if first_bar > 0 else 0))

    # Smooth beat-level tempo map:
    # 1. Clamp extreme single-beat outliers (-35% .. +25% from local 5-beat median) so
    #    expressive cadence ritardandos (down to 0.65x) are preserved while spikes are blocked.
    # 2. Apply a 3-beat adaptive smoother [0.18, 0.64, 0.18] (tightening to [0.10, 0.80, 0.10]
    #    on genuine >12% cadence ritardandos) so tempo glides smoothly without erasing real slowdowns.
    total_beats = max(nbars * num, 1)
    raw_beat_bpms = []
    for k in range(total_beats):
        gi = k + tick0_beats
        ibi_k = grid.ibi_at(gi)
        raw_beat_bpms.append(max(30.0, min(260.0, 60.0 / ibi_k)))

    clamped_bpms = []
    for k in range(total_beats):
        w = raw_beat_bpms[max(0, k - 2):min(total_beats, k + 3)]
        loc = _median(w, raw_beat_bpms[k])
        clamped_bpms.append(max(loc * 0.65, min(loc * 1.25, raw_beat_bpms[k])))

    smooth_bpms = []
    for k in range(total_beats):
        p_val = clamped_bpms[max(0, k - 1)]
        c_val = clamped_bpms[k]
        n_val = clamped_bpms[min(total_beats - 1, k + 1)]
        nb_avg = 0.5 * (p_val + n_val)
        if nb_avg > 0 and (nb_avg - c_val) / nb_avg >= 0.12:
            # Preserve expressive cadence ritardando while keeping edges smooth
            smooth_bpms.append(0.10 * p_val + 0.80 * c_val + 0.10 * n_val)
        else:
            smooth_bpms.append(0.18 * p_val + 0.64 * c_val + 0.18 * n_val)

    def bpm_at_bar(bi):
        s0 = bi * num
        s1 = min((bi + 1) * num, total_beats)
        return _median(smooth_bpms[s0:s1], 60.0 / grid.ibi) if s1 > s0 else 60.0 / grid.ibi

    # Visible metronome marks: Bar 0 + sustained section tempo shifts (>= 14% over 4 bars),
    # always rounded to clean integer BPM.
    # Smooth playback <sound tempo>: emitted per-beat ONLY when smoothed tempo moves >= 2%
    # (and >= 2 BPM) from the previous emitted tempo, so transitions glide seamlessly while
    # steady passages stay completely clean.
    # Expressive tempo words ("rit." / "accel.") when smoothed tempo drops/rises >= 10% over 1-3 bars.
    vis_tempos = {}     # bar_index -> integer bpm
    sound_tempos = []   # (tick, q_bpm)
    tempo_words = []    # (tick, "rit." | "accel.")

    bar_bpms = [bpm_at_bar(bi) for bi in range(nbars)]
    cur_vis = None
    for bi in range(nbars):
        sec_end = min(nbars, bi + 4)
        sec_bpm = _median(bar_bpms[bi:sec_end], bar_bpms[bi])
        if cur_vis is None:
            vis_tempos[bi] = int(round(sec_bpm))
            cur_vis = sec_bpm
        elif bi >= 4 and (sec_end - bi >= 3) and abs(sec_bpm - cur_vis) / cur_vis >= 0.14:
            # Wait until this bar has actually arrived near the new section tempo (within 6%)
            # so a ramp bar (e.g. 72 -> 80 -> 88) glides smoothly before printing the new metronome mark
            if (abs(bar_bpms[bi] - sec_bpm) / max(sec_bpm, 1.0) <= 0.06 and
                    all(abs(bar_bpms[x] - cur_vis) / cur_vis >= 0.10 for x in range(bi, min(nbars, bi + 3)))):
                vis_tempos[bi] = int(round(sec_bpm))
                cur_vis = sec_bpm

    # Detect local expressive rit. / accel. ramps (e.g. cadence slowdowns)
    last_word_bar = -6
    for bi in range(1, nbars - 1):
        if bi - last_word_bar < 4 or bi in vis_tempos:
            continue
        b_prev = bar_bpms[bi - 1]
        b_min = min(bar_bpms[bi:min(nbars, bi + 2)])
        b_max = max(bar_bpms[bi:min(nbars, bi + 2)])
        if b_prev > 0 and (b_prev - b_min) / b_prev >= 0.10:
            tempo_words.append((bi * bar, "rit."))
            last_word_bar = bi
        elif b_prev > 0 and (b_max - b_prev) / b_prev >= 0.12:
            tempo_words.append((bi * bar, "accel."))
            last_word_bar = bi

    # Build smooth per-beat playback tempo changes
    cur_snd = None
    for k in range(total_beats):
        tick = k * bt
        bi = k // num
        if k % num == 0 and bi in vis_tempos:
            cur_snd = float(vis_tempos[bi])
            continue
        b_val = smooth_bpms[k]
        if cur_snd is None or (abs(b_val - cur_snd) / max(cur_snd, 1.0) >= 0.03 and abs(b_val - cur_snd) >= 2.0):
            q_bpm = int(round(b_val * (1.5 if compound else 1.0)))
            sound_tempos.append((tick, float(q_bpm)))
            cur_snd = b_val

    tempo_marks = [(bi, float(bpm), True) for bi, bpm in sorted(vis_tempos.items())]

    # dynamics + hairpins per 2 bars from velocities
    dyn = []
    wedges = []  # (start_tick, stop_tick, "crescendo" | "diminuendo")
    last_idx = None
    last_t = 0
    levels = [(42, "pp"), (56, "p"), (70, "mp"), (84, "mf"), (100, "f"), (999, "ff")]
    for bi in range(0, nbars, 2):
        vs = [n["vel"] for n in notes if bi * bar <= n["ton"] < (bi + 2) * bar]
        if len(vs) < 3:
            continue
        med = _median(vs)
        idx_l = next(i for i, (th, _s) in enumerate(levels) if med <= th)
        sym = levels[idx_l][1]
        cur_t = bi * bar
        if last_idx is None:
            dyn.append((cur_t, sym))
            last_idx = idx_l
            last_t = cur_t
        elif idx_l != last_idx:
            # Emit a smooth hairpin when dynamics climb/fall over 2-4 bars
            if 0 < cur_t - last_t <= 4 * bar and abs(idx_l - last_idx) >= 1:
                wtype = "crescendo" if idx_l > last_idx else "diminuendo"
                w_start = max(last_t + bar, cur_t - 2 * bar)
                if w_start < cur_t:
                    wedges.append((w_start, cur_t, wtype))
            dyn.append((cur_t, sym))
            last_idx = idx_l
            last_t = cur_t

    # Smart 8va / 8vb octave-shift lines & LH treble-clef switching
    oct_shifts = _plan_octave_shifts(staves, nbars, bar)
    lh_clefs = _plan_lh_clefs(staves[1], nbars, bar)

    eng = Engraver(num, compound, bt, tuplet_beats)
    sc.musicxml = _write_musicxml(title, staves, eng, nbars, fifths, mode, table,
                                  tempo_marks, sound_tempos, tempo_words,
                                  dyn, wedges, pedal_ticks, oct_shifts, lh_clefs, compound)
    sc.midi = _write_midi(staves, grid, bt, tick0_beats, pedal_ticks, num, compound, end_tick, smooth_bpms=smooth_bpms)
    rh = sum(len(e["notes"]) for v in (1, 2) for e in staves[0][v])
    lh = sum(len(e["notes"]) for v in (1, 2) for e in staves[1][v])
    key_name = (MAJOR_NAMES if mode == "major" else MINOR_NAMES).get(fifths, "?") + (" major" if mode == "major" else " minor")
    sc.summary = {
        "bars": nbars,
        "time": f"{num * 3}/8" if compound else f"{num}/4",
        "key": key_name,
        "keyConfidence": round(key_r, 3),
        "tempo": round(tempo_marks[0][1]) if tempo_marks else round(60 / grid.ibi),
        "notes": len(notes),
        "rightHand": rh,
        "leftHand": lh,
        "handSplit": "PM2S+biomech" if used_pm2s_hands else "biomech",
        "prunedImpossible": pruned_impossible,
        "octaveShifts": len(oct_shifts[0]) + len(oct_shifts[1]),
        "lhClefChanges": sum(1 for i in range(1, len(lh_clefs)) if lh_clefs[i] != lh_clefs[i - 1]),
        "tripletBeats": len(tuplet_beats),
        "pedalMarks": len(pedal_ticks),
        "seconds": round(t_max - t_min, 1),
    }
    return sc


# ------------------------------------------------------------------ 8va / 8vb, LH clefs & beaming

def _plan_octave_shifts(staves, nbars, bar):
    """Detect passages requiring 8va (RH treble >= D6 / C6) or 8vb (LH bass <= A1 / G1).
    Returns {0: [(start_tick, stop_tick, 'down')], 1: [(start_tick, stop_tick, 'up')]}.
    Note: MusicXML <octave-shift type='down' size='8'/> = '8va' (written 1 octave lower, sounds 1 octave higher);
          <octave-shift type='up' size='8'/>   = '8vb' (written 1 octave higher, sounds 1 octave lower).
    """
    out = {0: [], 1: []}
    max_t = nbars * bar

    # RH 8va: require >= 3 high notes (or isolated >= F6 / MIDI 89 = 4+ ledger lines)
    # so short 1-beat bumps don't spam tiny 8va brackets
    rh_ev = sorted(staves[0][1] + staves[0][2], key=lambda e: e["start"])
    run_start = None
    run_end = None
    run_count = 0
    run_peak = 0
    for e in rh_ev:
        ps = [n["pitch"] for n in e["notes"]]
        hi, lo = max(ps), min(ps)
        if run_start is None:
            if hi >= 86 and lo >= 74:  # D6+ (3+ ledger lines above treble)
                run_start = e["start"]
                run_end = e["end"]
                run_count = 1
                run_peak = hi
        else:
            if hi >= 79 and lo >= 71 and e["start"] - run_end <= bar:
                run_end = max(run_end, e["end"])
                run_count += 1
                run_peak = max(run_peak, hi)
            else:
                if run_count >= 3 or run_peak >= 89:
                    out[0].append((run_start, min(run_end, max_t), "down"))
                run_start = None
                if hi >= 86 and lo >= 74:
                    run_start = e["start"]
                    run_end = e["end"]
                    run_count = 1
                    run_peak = hi
    if run_start is not None and (run_count >= 3 or run_peak >= 89):
        out[0].append((run_start, min(run_end, max_t), "down"))

    # LH 8vb: require >= 3 very low notes (<= A1) or isolated <= E1 (4+ ledger lines below bass)
    lh_ev = sorted(staves[1][1] + staves[1][2], key=lambda e: e["start"])
    run_start = None
    run_end = None
    run_count = 0
    run_low = 127
    for e in lh_ev:
        ps = [n["pitch"] for n in e["notes"]]
        hi, lo = max(ps), min(ps)
        if run_start is None:
            if lo <= 33 and hi <= 48:
                run_start = e["start"]
                run_end = e["end"]
                run_count = 1
                run_low = lo
        else:
            if lo <= 39 and hi <= 52 and e["start"] - run_end <= bar:
                run_end = max(run_end, e["end"])
                run_count += 1
                run_low = min(run_low, lo)
            else:
                if run_count >= 2 or run_low <= 29:
                    out[1].append((run_start, min(run_end, max_t), "up"))
                run_start = None
                if lo <= 33 and hi <= 48:
                    run_start = e["start"]
                    run_end = e["end"]
                    run_count = 1
                    run_low = lo
    if run_start is not None and (run_count >= 2 or run_low <= 29):
        out[1].append((run_start, min(run_end, max_t), "up"))

    # Merge adjacent octave-shift brackets separated by <= 1/2 bar so lines look clean & unbroken
    for h in (0, 1):
        merged = []
        for s0, s1, ot in out[h]:
            if merged and s0 - merged[-1][1] <= bar // 2:
                merged[-1] = (merged[-1][0], max(merged[-1][1], s1), ot)
            else:
                merged.append((s0, s1, ot))
        out[h] = merged

    return out


def _plan_lh_clefs(lh_voices, nbars, bar):
    """Choose 'bass' or 'treble' clef per bar for Staff 2 (Left Hand).
    Switches temporarily to Treble clef when LH plays high (>= A3, mean >= D4) for >= 2 bars
    (or a full high bar >= D4), avoiding 4-5 ledger lines above bass staff."""
    bar_pitches = [[] for _ in range(nbars)]
    for v in (1, 2):
        for e in lh_voices[v]:
            bi = min(nbars - 1, max(0, e["start"] // bar))
            bar_pitches[bi].extend(n["pitch"] for n in e["notes"])

    clefs = ["bass"] * nbars
    cur = "bass"
    bi = 0
    while bi < nbars:
        ps = bar_pitches[bi]
        if not ps:
            clefs[bi] = cur
            bi += 1
            continue
        mn, avg = min(ps), sum(ps) / len(ps)
        if cur == "bass":
            # Look ahead: switch to treble if this bar is clearly high (mn >= 62) OR >= 2 consecutive bars have mn >= 57 & avg >= 62
            if mn >= 62:
                cur = "treble"
            elif mn >= 57 and avg >= 62:
                # Check next non-empty bar
                nxt = bi + 1
                while nxt < nbars and not bar_pitches[nxt]:
                    nxt += 1
                if nxt < nbars and min(bar_pitches[nxt]) >= 57 and (sum(bar_pitches[nxt]) / len(bar_pitches[nxt])) >= 61:
                    cur = "treble"
        else:
            if mn <= 53 or avg < 58:
                cur = "bass"
        clefs[bi] = cur
        bi += 1
    return clefs


_BEAM_LEVEL = {"eighth": 1, "16th": 2, "32nd": 3}


def _compute_beams(items, bs, eng):
    """Compute MusicXML <beam> directives per item index: list of [(level, state), ...].
    Groups beamable notes strictly by beat (or half-bar in 4/4 for pure eighth-note pairs/groups)."""
    n = len(items)
    res = [[] for _ in range(n)]
    if n < 2:
        return res

    # Identify beat group id for each item
    def group_id(it):
        kind, (pos, _ticks, ty, _dots, tup), _nts, _ts, _te = it
        if kind != "note" or ty not in _BEAM_LEVEL:
            return None
        rel = pos - bs
        # Keep tuplets strictly inside their own beat
        if tup:
            return ("T", rel // eng.bt)
        return ("B", rel // eng.bt)

    # Split into contiguous runs sharing the same non-None group_id
    runs = []
    cur_run = []
    cur_gid = None
    for idx, it in enumerate(items):
        gid = group_id(it)
        if gid is not None and gid == cur_gid:
            cur_run.append(idx)
        else:
            if len(cur_run) >= 2:
                runs.append(cur_run)
            cur_run = [idx] if gid is not None else []
            cur_gid = gid
    if len(cur_run) >= 2:
        runs.append(cur_run)

    # In simple 4/4, merge adjacent pure-eighth beats 0+1 or 2+3 into classic 4-eighth half-bar beams
    if (not eng.compound) and eng.num == 4 and len(runs) >= 2:
        merged = []
        i = 0
        while i < len(runs):
            if i + 1 < len(runs):
                r1, r2 = runs[i], runs[i + 1]
                if r2[0] == r1[-1] + 1:
                    g1 = group_id(items[r1[0]])
                    g2 = group_id(items[r2[0]])
                    if g1[0] == "B" and g2[0] == "B" and (g1[1], g2[1]) in ((0, 1), (2, 3)):
                        all_e = all(items[k][1][2] == "eighth" for k in r1 + r2)
                        if all_e:
                            merged.append(r1 + r2)
                            i += 2
                            continue
            merged.append(runs[i])
            i += 1
        runs = merged

    for run in runs:
        levels = [_BEAM_LEVEL[items[k][1][2]] for k in run]
        max_lv = max(levels)
        for pos_i, idx in enumerate(run):
            lv = levels[pos_i]
            for bnum in range(1, min(lv, max_lv) + 1):
                has_prev = (pos_i > 0 and levels[pos_i - 1] >= bnum)
                has_next = (pos_i + 1 < len(run) and levels[pos_i + 1] >= bnum)
                if has_prev and has_next:
                    st = "continue"
                elif has_next:
                    st = "begin"
                elif has_prev:
                    st = "end"
                else:
                    st = "forward hook" if pos_i == 0 else "backward hook"
                res[idx].append((bnum, st))
    return res


# ------------------------------------------------------------------ MusicXML

def _esc(s):
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _bar_segments(events, bar):
    """Split voice events at barlines -> {bar_index: [(start, end, notes, tie_in, tie_out)]}."""
    out = {}
    for e in events:
        t = e["start"]
        while t < e["end"]:
            bi = t // bar
            seg_end = min(e["end"], (bi + 1) * bar)
            out.setdefault(bi, []).append((t, seg_end, e["notes"], t > e["start"], seg_end < e["end"]))
            t = seg_end
    return out


_ACC_NAME = {-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"}


def _write_musicxml(title, staves, eng, nbars, fifths, mode, table,
                    tempo_marks, sound_tempos, tempo_words,
                    dyn, wedges, pedal_ticks, oct_shifts, lh_clefs, compound):
    bar = eng.bar
    w = io.StringIO()
    w.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    w.write('<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">\n')
    w.write('<score-partwise version="4.0">\n')
    w.write(f'  <work><work-title>{_esc(title)}</work-title></work>\n')
    w.write('  <identification><encoding><software>SongscriptionDL Piano Engine</software></encoding></identification>\n')
    w.write('  <part-list>\n    <score-part id="P1">\n      <part-name>Piano</part-name>\n'
            '      <score-instrument id="P1-I1"><instrument-name>Piano</instrument-name></score-instrument>\n'
            '      <midi-instrument id="P1-I1"><midi-channel>1</midi-channel><midi-program>1</midi-program></midi-instrument>\n'
            '    </score-part>\n  </part-list>\n  <part id="P1">\n')

    segs = {(h, v): _bar_segments(staves[h][v], bar) for h in (0, 1) for v in (1, 2)}
    ks = _keysig_alters(fifths)
    tempo_by_bar = {bi: (bpm, vis) for bi, bpm, vis in tempo_marks}
    snd_by_bar = {}
    for t, qbpm in (sound_tempos or []):
        snd_by_bar.setdefault(t // bar, []).append((t, qbpm))
    tword_by_bar = {}
    for t, word in (tempo_words or []):
        tword_by_bar.setdefault(t // bar, []).append((t, word))
    dyn_by_bar = {}
    for t, s in dyn:
        dyn_by_bar.setdefault(t // bar, []).append((t, s))
    wedge_by_bar = {}
    for t0, t1, wtype in wedges:
        wedge_by_bar.setdefault(t0 // bar, []).append((t0, wtype))
        wedge_by_bar.setdefault(min(t1, nbars * bar - 1) // bar, []).append((min(t1, nbars * bar), "stop"))
    ped_by_bar = {}
    for a, b in pedal_ticks:
        ped_by_bar.setdefault(a // bar, []).append((a, "start"))
        ped_by_bar.setdefault(min(b, nbars * bar - 1) // bar, []).append((min(b, nbars * bar), "stop"))

    # Index inline octave-shift starts/stops per (bar, hand)
    oct_by_bar_hand = {}
    for h in (0, 1):
        for t0, t1, otype in oct_shifts.get(h, []):
            oct_by_bar_hand.setdefault((t0 // bar, h), []).append((t0, otype))
            oct_by_bar_hand.setdefault((min(t1, nbars * bar - 1) // bar, h), []).append((min(t1, nbars * bar), "stop"))

    # Track chromatic accidentals from previous bar per staff for courtesy accidentals
    prev_bar_chromatic = {0: set(), 1: set()}

    for bi in range(nbars):
        bs = bi * bar
        w.write(f'    <measure number="{bi + 1}">\n')
        lh_clef_cur = lh_clefs[bi] if bi < len(lh_clefs) else "bass"
        lh_clef_prev = lh_clefs[bi - 1] if bi > 0 and bi - 1 < len(lh_clefs) else "bass"
        if bi == 0:
            beats, btype = (eng.num * 3, 8) if compound else (eng.num, 4)
            w.write('      <attributes>\n')
            w.write(f'        <divisions>{DIV}</divisions>\n')
            w.write(f'        <key><fifths>{fifths}</fifths><mode>{mode}</mode></key>\n')
            w.write(f'        <time><beats>{beats}</beats><beat-type>{btype}</beat-type></time>\n')
            w.write('        <staves>2</staves>\n')
            w.write('        <clef number="1"><sign>G</sign><line>2</line></clef>\n')
            if lh_clef_cur == "treble":
                w.write('        <clef number="2"><sign>G</sign><line>2</line></clef>\n')
            else:
                w.write('        <clef number="2"><sign>F</sign><line>4</line></clef>\n')
            w.write('      </attributes>\n')
        elif lh_clef_cur != lh_clef_prev:
            w.write('      <attributes>\n')
            if lh_clef_cur == "treble":
                w.write('        <clef number="2"><sign>G</sign><line>2</line></clef>\n')
            else:
                w.write('        <clef number="2"><sign>F</sign><line>4</line></clef>\n')
            w.write('      </attributes>\n')

        if bi in tempo_by_bar:
            bpm, show_vis = tempo_by_bar[bi]
            shown = int(round(bpm))
            q_bpm = bpm * (1.5 if compound else 1.0)
            dot = '<beat-unit-dot/>' if compound else ''
            if show_vis:
                w.write('      <direction placement="above">\n        <direction-type>\n'
                        f'          <metronome><beat-unit>quarter</beat-unit>{dot}<per-minute>{shown}</per-minute></metronome>\n'
                        f'        </direction-type>\n        <staff>1</staff>\n        <sound tempo="{q_bpm:.2f}"/>\n      </direction>\n')
            else:
                w.write(f'      <direction><direction-type><words/></direction-type><sound tempo="{q_bpm:.2f}"/></direction>\n')

        first = True
        for h in (0, 1):
            staff = h + 1
            alter_state = {}
            cur_bar_chromatic = set()
            v2_used = bool(segs[(h, 2)].get(bi))
            oct_events = sorted(oct_by_bar_hand.get((bi, h), []), key=lambda x: (x[0], 0 if x[1] == "stop" else 1))

            def _emit_oct(otype):
                pl = "above" if h == 0 else "below"
                if otype == "stop":
                    w.write(f'      <direction placement="{pl}"><direction-type><octave-shift type="stop" size="8"/></direction-type><staff>{staff}</staff></direction>\n')
                else:
                    w.write(f'      <direction placement="{pl}"><direction-type><octave-shift type="{otype}" size="8"/></direction-type><staff>{staff}</staff></direction>\n')

            for v in (1, 2):
                vsegs = segs[(h, v)].get(bi, [])
                if v == 2 and not vsegs:
                    continue
                if not first:
                    w.write(f'      <backup><duration>{bar}</duration></backup>\n')
                first = False
                xml_voice = h * 4 + v
                stem = ("up" if v == 1 else "down") if v2_used else None
                if not vsegs:
                    if v == 1:
                        while oct_events:
                            _emit_oct(oct_events.pop(0)[1])
                    w.write(f'      <note><rest measure="yes"/><duration>{bar}</duration>'
                            f'<voice>{xml_voice}</voice><staff>{staff}</staff></note>\n')
                    continue
                cursor = bs
                items = []
                for (s0, s1, nts, tin, tout) in sorted(vsegs, key=lambda x: x[0]):
                    if s0 > cursor:
                        for pc in eng.pieces(cursor, s0, bs, True):
                            items.append(("rest", pc, None, False, False))
                    ps = eng.pieces(s0, s1, bs, False)
                    for k, pc in enumerate(ps):
                        items.append(("note", pc, nts, tin or k > 0, tout or k < len(ps) - 1))
                    cursor = s1
                if cursor < bs + bar:
                    for pc in eng.pieces(cursor, bs + bar, bs, True):
                        items.append(("rest", pc, None, False, False))
                # tuplet brackets & beat-grouped beams
                beat_of = [(it[1][0] - bs) // eng.bt if it[1][4] else None for it in items]
                beams_per_item = _compute_beams(items, bs, eng)
                for k, it in enumerate(items):
                    kind, (pos, ticks, ty, dots, tup), nts, tie_stop, tie_start = it
                    if v == 1:
                        while oct_events and oct_events[0][0] <= pos:
                            _emit_oct(oct_events.pop(0)[1])
                    tstart = tup and (k == 0 or beat_of[k - 1] != beat_of[k])
                    tstop = tup and (k == len(items) - 1 or beat_of[k + 1] != beat_of[k])
                    tm = (f'<time-modification><actual-notes>{tup[0]}</actual-notes>'
                          f'<normal-notes>{tup[1]}</normal-notes></time-modification>') if tup else ''
                    tnot = ''
                    if tstart:
                        tnot += '<tuplet type="start" bracket="yes"/>'
                    if tstop:
                        tnot += '<tuplet type="stop"/>'
                    dot_xml = '<dot/>' * dots
                    if kind == "rest":
                        nt = f'<notations>{tnot}</notations>' if tnot else ''
                        w.write(f'      <note><rest/><duration>{ticks}</duration><voice>{xml_voice}</voice>'
                                f'<type>{ty}</type>{dot_xml}{tm}<staff>{staff}</staff>{nt}</note>\n')
                        continue
                    beam_xml = ''.join(f'<beam number="{bn}">{bst}</beam>' for bn, bst in beams_per_item[k])
                    arp_dir = next((n.get("arpeggio") for n in nts if n.get("arpeggio")), None) if (len(nts) >= 2 and not tie_stop) else None
                    has_stacc = (not tie_stop) and any(n.get("staccato") for n in nts)
                    has_acc = (not tie_stop) and any(n.get("accent") for n in nts)
                    for ci, n in enumerate(nts):
                        step, alt, octv = spell(n["pitch"], table)
                        acc = ''
                        key = (step, octv)
                        if not tie_stop:
                            prev = alter_state.get(key, ks[step])
                            if alt != prev:
                                acc = f'<accidental>{_ACC_NAME[alt]}</accidental>'
                            elif key not in alter_state and key in prev_bar_chromatic[h] and alt == ks[step]:
                                # Courtesy accidental restoring key-signature pitch after previous bar's chromatic note
                                acc = f'<accidental cautionary="yes">{_ACC_NAME[alt]}</accidental>'
                            alter_state[key] = alt
                            if alt != ks[step]:
                                cur_bar_chromatic.add(key)
                        chord = '<chord/>' if ci > 0 else ''
                        alter_xml = f'<alter>{alt}</alter>' if alt else ''
                        ties = ('<tie type="stop"/>' if tie_stop else '') + ('<tie type="start"/>' if tie_start else '')
                        nots = ('<tied type="stop"/>' if tie_stop else '') + ('<tied type="start"/>' if tie_start else '')
                        if ci == 0:
                            nots += tnot
                            arts = ('<staccato/>' if has_stacc else '') + ('<accent/>' if has_acc else '')
                            if arts:
                                nots += f'<articulations>{arts}</articulations>'
                        if arp_dir:
                            nots += f'<arpeggiate direction="{arp_dir}"/>' if arp_dir in ("up", "down") else '<arpeggiate/>'
                        stem_xml = f'<stem>{stem}</stem>' if stem else ''
                        bxml = beam_xml if ci == 0 else ''
                        nt = f'<notations>{nots}</notations>' if nots else ''
                        w.write(f'      <note>{chord}<pitch><step>{step}</step>{alter_xml}<octave>{octv}</octave></pitch>'
                                f'<duration>{ticks}</duration>{ties}<voice>{xml_voice}</voice><type>{ty}</type>{dot_xml}'
                                f'{acc}{tm}{stem_xml}<staff>{staff}</staff>{bxml}{nt}</note>\n')
                if v == 1:
                    while oct_events:
                        _emit_oct(oct_events.pop(0)[1])
            prev_bar_chromatic[h] = cur_bar_chromatic

        # directions placed with backup/forward (smooth per-beat tempo, rit./accel., dynamics, hairpins, pedal)
        dirs = [(t, 1, "snd", qbpm) for t, qbpm in snd_by_bar.get(bi, [])]
        dirs += [(t, 1, "tword", wd) for t, wd in tword_by_bar.get(bi, [])]
        dirs += [(t, 1, "dyn", s) for t, s in dyn_by_bar.get(bi, [])]
        dirs += [(t, 1, "wedge", wt) for t, wt in wedge_by_bar.get(bi, [])]
        dirs += [(t, 2, "ped", kind) for t, kind in ped_by_bar.get(bi, [])]
        dirs.sort(key=lambda d: (d[0], 0 if d[3] == "stop" else 1))
        if dirs:
            w.write(f'      <backup><duration>{bar}</duration></backup>\n')
            cur = bs
            for t, staff, kind, val in dirs:
                t = min(max(t, bs), bs + bar)
                if t > cur:
                    w.write(f'      <forward><duration>{t - cur}</duration></forward>\n')
                    cur = t
                if kind == "snd":
                    w.write('      <direction><direction-type><words/></direction-type>'
                            f'<staff>1</staff><sound tempo="{int(round(val))}"/></direction>\n')
                elif kind == "tword":
                    w.write('      <direction placement="above"><direction-type>'
                            f'<words font-style="italic">{val}</words></direction-type><staff>1</staff></direction>\n')
                elif kind == "dyn":
                    w.write('      <direction placement="below"><direction-type>'
                            f'<dynamics><{val}/></dynamics></direction-type><staff>{staff}</staff></direction>\n')
                elif kind == "wedge":
                    w.write('      <direction placement="below"><direction-type>'
                            f'<wedge type="{val}"/></direction-type><staff>{staff}</staff></direction>\n')
                else:
                    w.write('      <direction placement="below"><direction-type>'
                            f'<pedal type="{val}" line="yes"/></direction-type><staff>{staff}</staff></direction>\n')
        if bi == nbars - 1:
            w.write('      <barline location="right"><bar-style>light-heavy</bar-style></barline>\n')
        w.write('    </measure>\n')
    w.write('  </part>\n</score-partwise>\n')
    return w.getvalue()


# ------------------------------------------------------------------ MIDI

def _vlq(v):
    v = max(0, int(v))
    out = bytearray([v & 0x7F])
    v >>= 7
    while v:
        out.insert(0, (v & 0x7F) | 0x80)
        v >>= 7
    return bytes(out)


def _track(events):
    events.sort(key=lambda e: (e[0], e[1]))
    data = bytearray()
    last = 0
    for t, _prio, msg in events:
        data += _vlq(t - last) + msg
        last = t
    data += b"\x00\xFF\x2F\x00"
    return b"MTrk" + struct.pack(">I", len(data)) + bytes(data)


def _write_midi(staves, grid, bt, tick0_beats, pedal_ticks, num, compound, end_tick, smooth_bpms=None):
    """Quantized notes on a smooth beat-accurate tempo map (plays in sync with the recording)."""
    ppq = 480
    f = ppq // DIV
    meta = []
    beats_total = end_tick // bt + 2
    for k in range(beats_total):
        if smooth_bpms and k < len(smooth_bpms):
            ibi = 60.0 / smooth_bpms[k]
        else:
            gi = k + tick0_beats
            ibi = grid.ibi_at(gi)
        qdur = ibi * (DIV / bt)
        us = int(max(min(qdur, 4.0), 0.1) * 1e6)
        meta.append((k * bt * f, 0, b"\xFF\x51\x03" + us.to_bytes(3, "big")))
    nn, dd = (num * 3, 3) if compound else (num, 2)
    meta.append((0, -1, bytes([0xFF, 0x58, 0x04, nn, dd, 24, 8])))
    tracks = [_track(meta)]
    for h, name in ((0, b"Piano RH"), (1, b"Piano LH")):
        ev = [(0, -2, b"\xFF\x03" + _vlq(len(name)) + name), (0, -1, bytes([0xC0, 0]))]
        for v in (1, 2):
            for e in staves[h][v]:
                for n in e["notes"]:
                    vel = max(1, min(127, int(round(n["vel"]))))
                    ev.append((e["start"] * f, 1, bytes([0x90, n["pitch"], vel])))
                    ev.append((e["end"] * f, 0, bytes([0x80, n["pitch"], 0])))
        if h == 1:
            for a, b in pedal_ticks:
                ev.append((a * f, 0, bytes([0xB0, 64, 127])))
                ev.append((b * f, 0, bytes([0xB0, 64, 0])))
        tracks.append(_track(ev))
    head = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), ppq)
    return head + b"".join(tracks)


if __name__ == "__main__":
    import json
    import sys
    if len(sys.argv) < 2:
        print("usage: python pianoscore.py transcription.json [out.musicxml]")
        sys.exit(1)
    with open(sys.argv[1], encoding="utf-8") as fh:
        d = json.load(fh)
    s = engrave(d, title=d.get("title") or "Piano transcription")
    out = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1].rsplit(".", 1)[0] + ".musicxml"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(s.musicxml)
    with open(out.rsplit(".", 1)[0] + ".score.mid", "wb") as fh:
        fh.write(s.midi)
    print(json.dumps(s.summary, indent=2))
