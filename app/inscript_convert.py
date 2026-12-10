#!/usr/bin/env python3
"""
Songscription inscript/26 -> MusicXML 4.0 partitur / MuseScore .mscz writer.

Public API:
    build_from_score(score_dict, title) -> ScoreModel
    model_to_musicxml(model) -> str
    model_to_mscx(model) -> str  (MuseScore 3/4 .mscx)
    wrap_mscz(mscx_xml, filename_inner="score") -> bytes (zip)

All comment/UI text in English (house style).
"""

from fractions import Fraction as F
from math import gcd, lcm
import re
import zipfile
import io

STEP_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
STEP_TPC = {"C": 0, "D": 2, "E": 4, "F": -1, "G": 1, "A": 3, "B": 5}


def _fr(node):
    """{den,num} -> Fraction(num, den)."""
    return F(int(node["num"]), int(node["den"]))


# ---------------------------------------------------------------- durations

_BASE = {F(4): "whole", F(2): "half", F(1): "quarter", F(1, 2): "eighth",
         F(1, 4): "16th", F(1, 8): "32nd", F(1, 16): "64th"}


def split_duration(ql):
    """Split a positive quarter-length into [(type, dots, ql), ...].

    Greedy: exact base, then exact dotted, then largest fitting base (ties).
    Exact Fractions make the equality tests safe.
    """
    out = []
    rem = F(ql)
    if rem <= 0:
        return [("quarter", 0, F(1))]
    guard = 0
    while rem > 0 and guard < 96:
        guard += 1
        if rem in _BASE:
            out.append((_BASE[rem], 0, rem))
            rem = F(0)
            break
        dotted = F(rem * 2, 3)
        if dotted in _BASE:
            # full dotted length = base * 3/2 (used for <duration>/fill bookkeeping)
            out.append((_BASE[dotted], 1, dotted * F(3, 2)))
            rem -= dotted * F(3, 2)
            if rem <= F(1, 10 ** 6):
                rem = F(0)
            continue
        fitted = None
        for blen in sorted(_BASE, reverse=True):
            if blen <= rem:
                fitted = blen
                break
        if fitted is None:
            fitted = F(1, 16)
        out.append((_BASE[fitted], 0, fitted))
        rem -= fitted
    if rem > 0 and out:
        nm, d, q = out[-1]
        out[-1] = (nm, d, q + rem)
    return out


# ---------------------------------------------------------------- score model

class Note:
    __slots__ = ("onset", "dur", "step", "alter", "octave", "vel", "id", "fingering",
                 "tie_start", "tie_stop", "tie_next_dt", "tie_prev_dt",
                 "accidental", "is_grace", "grace_slash", "grace_order",
                 "ornaments", "articulations", "arpeggio", "fermata",
                 "slur_starts", "slur_stops", "gliss_starts", "gliss_stops")

    def __init__(self, onset, dur, step, alter, octave, vel=None, nid=None):
        self.onset = onset
        self.dur = dur
        self.step = step
        self.alter = int(alter)
        self.octave = int(octave)
        self.vel = vel
        self.id = nid
        self.fingering = None
        self.tie_start = False
        self.tie_stop = False
        self.tie_next_dt = None
        self.tie_prev_dt = None
        self.accidental = None
        self.is_grace = False
        self.grace_slash = False
        self.grace_order = F(0)
        self.ornaments = []
        self.articulations = []
        self.arpeggio = None
        self.fermata = None
        self.slur_starts = []
        self.slur_stops = []
        self.gliss_starts = []
        self.gliss_stops = []

    @property
    def midi(self):
        return (self.octave + 1) * 12 + STEP_SEMI[self.step] + self.alter


class VoiceBuf:
    def __init__(self, xml_voice, staff_index):
        self.xml_voice = xml_voice
        self.staff_index = staff_index
        self.events = []  # list of dicts: onset, pieces=[Note], kind note/rest, written spans

    def add_note(self, n):
        self.events.append({"kind": "note", "onset": n.onset, "pieces": [n]})

    def build_chords(self):
        """Merge same (onset,dur,is_grace,grace_order) notes into chord events."""
        merged = []
        by_key = {}
        def _sort_key(e):
            n = e["pieces"][0]
            return (e["onset"], 0 if n.is_grace else 1, n.grace_order, n.dur)
        for ev in sorted(self.events, key=_sort_key):
            if ev["kind"] == "note":
                n = ev["pieces"][0]
                k = (ev["onset"], n.dur, n.is_grace, n.grace_order)
                if k in by_key:
                    by_key[k]["pieces"].append(n)
                else:
                    grp = {"kind": "note", "onset": ev["onset"], "pieces": [n]}
                    by_key[k] = grp
                    merged.append(grp)
            else:
                merged.append(ev)
                by_key.clear()
        self.events = merged


class ScoreModel:
    def __init__(self):
        self.title = ""
        self.divisions = 480  # per quarter
        self.metres = []  # [(pos F, beats, beatType)]
        self.keys = []  # [(pos F, fifths)]
        self.tempos = []  # [(pos F, bpm)]
        self.tempo_labels = {}  # pos F -> display per-minute string
        self.dynamics = []  # [(pos F, value)]
        self.dyn_marks = []  # [(pos F, sym)]
        self.chords = []  # [(pos F, text)]
        self.staff_clefs = {}  # staff_index -> [(pos F, clef_name)]
        self.directions = []  # list of dicts: pos, staff, kind, ...
        self.end = F(0)
        self.voices = []  # VoiceBuf list
        self.instrument_name = "Piano"


def _where_note_ids(where):
    if not isinstance(where, dict):
        return []
    if isinstance(where.get("ids"), list):
        return [x for x in where["ids"] if x]
    if where.get("id"):
        return [where["id"]]
    return []


def _where_endpoint_id(ep):
    if not isinstance(ep, dict):
        return None
    if ep.get("id"):
        return ep["id"]
    ids = ep.get("ids")
    if isinstance(ids, list) and ids:
        return ids[0]
    return None


def _mark_pos(where):
    if not isinstance(where, dict):
        return None
    at = where.get("at")
    if isinstance(at, dict):
        inner = at.get("at")
        if isinstance(inner, dict):
            if "offset" in inner:
                return _fr(inner["offset"])
            if "time" in inner:
                return _fr(inner["time"])
        if "offset" in at:
            return _fr(at["offset"])
        if "time" in at:
            return _fr(at["time"])
    return None


def build_from_score(score, title="Untitled", show_fingerings=True):
    m = ScoreModel()
    m.title = title
    m.end = _fr(score.get("end", {}).get("at", {"den": 1, "num": 0})) if isinstance(score.get("end"), dict) else F(0)

    # metres
    for mt in score.get("metres", []):
        pos = _fr(mt["at"]["time"])
        fracs = mt.get("time", {}).get("fractions", [])
        if not fracs:
            continue
        f0 = fracs[0]
        m.metres.append((pos, int(f0["beats"]), int(f0["beatType"])))
    m.metres.sort(key=lambda x: x[0])
    if not m.metres:
        m.metres = [(F(0), 4, 4)]

    # keys
    for k in score.get("keys", []):
        at = k.get("at", {})
        t = at.get("at", {}).get("time") if isinstance(at.get("at"), dict) else at.get("time")
        if t is None:
            t = {"den": 1, "num": 0}
        m.keys.append((_fr(t), int(k["fifths"])))
    m.keys.sort(key=lambda x: x[0])

    # tempos
    for tp in score.get("tempos", []):
        at = tp.get("at", {})
        t = at.get("at", {}).get("time") if isinstance(at.get("at"), dict) else at.get("time")
        if t is None:
            t = {"den": 1, "num": 0}
        m.tempos.append((_fr(t), float(tp["quarterBpm"])))
    m.tempos.sort(key=lambda x: x[0])

    # dynamics automation (fallback when explicit dynamic marks are absent)
    for au in score.get("automation", []):
        val = au.get("dynamics")
        if val is None:
            continue
        m.dynamics.append((_fr(au["at"]["time"]), float(val)))

    part = score["parts"][0]
    inst = part.get("instruments", [{}])[0]
    if inst.get("sound"):
        snd = inst["sound"].replace(".", " ").title()
        m.instrument_name = snd if snd else "Piano"

    staff_id_to_index = {}
    for st_idx, staff in enumerate(part.get("staves", [])):
        if staff.get("id"):
            staff_id_to_index[staff["id"]] = st_idx
        clefs = []
        for cl in staff.get("clefs", []):
            pos = _mark_pos(cl)
            cname = cl.get("clef")
            if pos is not None and cname:
                clefs.append((pos, str(cname).lower()))
        clefs.sort(key=lambda x: x[0])
        m.staff_clefs[st_idx] = clefs

    # marks: fingerings, ties, ornaments, articulations, arpeggios, fermatas,
    # tremolos, slurs, glissandos, dynamics, hairpins, pedals, octave-lines,
    # direction-text, tempo labels, chord symbols
    fing = {}
    tie_starts = set()
    tie_stops = set()
    ornaments_by_id = {}
    articulations_by_id = {}
    arpeggio_by_id = {}
    fermata_by_id = {}
    slur_starts = {}
    slur_stops = {}
    gliss_starts = {}
    gliss_stops = {}
    slur_seq = 0
    gliss_seq = 0

    for mk in score.get("marks", []):
        kind = mk.get("kind")
        where = mk.get("where")
        if kind == "fingering" and isinstance(where, dict):
            for fid in _where_note_ids(where):
                fing[fid] = str(mk.get("text", "")).strip()
        elif kind == "tie" and isinstance(where, dict):
            frm = _where_endpoint_id(where.get("from"))
            to = _where_endpoint_id(where.get("to"))
            if frm:
                tie_starts.add(frm)
            if to:
                tie_stops.add(to)
        elif kind == "ornament" and isinstance(where, dict):
            oname = mk.get("ornament")
            other_txt = (mk.get("other") or {}).get("text") if isinstance(mk.get("other"), dict) else None
            if oname:
                for nid in _where_note_ids(where):
                    ornaments_by_id.setdefault(nid, []).append((str(oname), other_txt))
        elif kind == "articulation" and isinstance(where, dict):
            aname = mk.get("articulation")
            if aname:
                for nid in _where_note_ids(where):
                    articulations_by_id.setdefault(nid, []).append(str(aname))
        elif kind == "arpeggio" and isinstance(where, dict):
            form = mk.get("form")
            if form == "simultaneous":
                arp_val = "non-arpeggiated"
            else:
                arp_val = mk.get("direction") or "arpeggiated"
            for nid in _where_note_ids(where):
                arpeggio_by_id[nid] = arp_val
        elif kind == "fermata" and isinstance(where, dict):
            fshape = mk.get("shape")
            ftype = mk.get("type")
            for nid in _where_note_ids(where):
                fermata_by_id[nid] = (fshape, ftype)
        elif kind == "tremolo" and isinstance(where, dict):
            strokes = int(mk.get("strokes", 1))
            if strokes > 0:
                for nid in _where_note_ids(where):
                    ornaments_by_id.setdefault(nid, []).append(("tremolo", strokes))
        elif kind == "slur" and isinstance(where, dict):
            frm = _where_endpoint_id(where.get("from"))
            to = _where_endpoint_id(where.get("to"))
            if frm and to:
                slur_seq = (slur_seq % 6) + 1
                slur_starts.setdefault(frm, []).append(slur_seq)
                slur_stops.setdefault(to, []).append(slur_seq)
        elif kind == "glissando" and isinstance(where, dict):
            frm = _where_endpoint_id(where.get("from"))
            to = _where_endpoint_id(where.get("to"))
            ltype = str(mk.get("lineType") or "wavy")
            if frm and to:
                gliss_seq = (gliss_seq % 6) + 1
                gliss_starts.setdefault(frm, []).append((gliss_seq, ltype))
                gliss_stops.setdefault(to, []).append((gliss_seq, ltype))
        elif kind == "dynamic":
            pos = _mark_pos(where)
            sym = str(mk.get("mark", "")).strip()
            if pos is not None and sym:
                m.dyn_marks.append((pos, sym))
        elif kind == "tempo":
            pos = _mark_pos(where)
            met = mk.get("metronome") or {}
            pm = met.get("perMinute")
            if pos is not None and pm is not None:
                m.tempo_labels[pos] = str(pm).strip()
        elif kind == "chord-symbol":
            pos = _mark_pos(where)
            txt = str(mk.get("text", "")).strip()
            if pos is not None and txt:
                m.chords.append((pos, txt))
        elif kind == "hairpin" and isinstance(where, dict):
            frm = where.get("from") or {}
            to = where.get("to") or {}
            p0 = _mark_pos(frm)
            p1 = _mark_pos(to)
            st_idx = staff_id_to_index.get(frm.get("staff"), 0)
            wtype = "diminuendo" if mk.get("direction") == "diminuendo" else "crescendo"
            niente = bool(mk.get("niente"))
            if p0 is not None:
                m.directions.append({"pos": p0, "staff": st_idx, "kind": "wedge",
                                     "type": wtype, "niente": niente})
            if p1 is not None:
                m.directions.append({"pos": p1, "staff": st_idx, "kind": "wedge",
                                     "type": "stop", "niente": False})
        elif kind == "pedal" and isinstance(where, dict):
            frm = where.get("from") or {}
            to = where.get("to") or {}
            p0 = _mark_pos(frm)
            p1 = _mark_pos(to)
            st_idx = staff_id_to_index.get(frm.get("staff"), max(0, len(part.get("staves", [])) - 1))
            if p0 is not None:
                m.directions.append({"pos": p0, "staff": st_idx, "kind": "pedal", "type": "start"})
            if p1 is not None:
                m.directions.append({"pos": p1, "staff": st_idx, "kind": "pedal", "type": "stop"})
        elif kind == "octave-line" and isinstance(where, dict):
            frm = where.get("from") or {}
            to = where.get("to") or {}
            p0 = _mark_pos(frm)
            p1 = _mark_pos(to)
            st_idx = staff_id_to_index.get(frm.get("staff"), 0)
            shift = int(mk.get("soundingShift", 12))
            size = 15 if abs(shift) >= 24 else 8
            otype = "down" if shift > 0 else "up"
            if p0 is not None:
                m.directions.append({"pos": p0, "staff": st_idx, "kind": "octave-shift",
                                     "type": otype, "size": size})
            if p1 is not None:
                m.directions.append({"pos": p1, "staff": st_idx, "kind": "octave-shift",
                                     "type": "stop", "size": size})
        elif kind == "direction-text" and isinstance(where, dict):
            pos = _mark_pos(where)
            txt = str(mk.get("text", "")).strip()
            st_idx = staff_id_to_index.get(where.get("staff"), 0)
            if pos is not None and txt:
                m.directions.append({"pos": pos, "staff": st_idx, "kind": "words",
                                     "text": txt, "placement": "above"})

    m.dyn_marks.sort(key=lambda x: x[0])
    m.chords.sort(key=lambda x: x[0])
    m.directions.sort(key=lambda d: d["pos"])

    voice_counter = 0
    for st_idx, staff in enumerate(part.get("staves", [])):
        for v in staff.get("voices", []):
            voice_counter += 1
            vb = VoiceBuf(xml_voice=st_idx * 4 + v.get("number", 1), staff_index=st_idx)
            notes = []
            for n in v.get("notes", []):
                at = n.get("at") or {}
                clk = at.get("clock") or {}
                is_grace = (clk.get("kind") == "grace")
                if is_grace:
                    anchor_t = (clk.get("at") or {}).get("time")
                    if anchor_t is None:
                        continue
                    onset = _fr(anchor_t)
                    dur = _fr(n["duration"]) if "duration" in n else F(1, 8)
                    if dur <= 0:
                        dur = F(1, 8)
                    grace_order = _fr(at["offset"]) if "offset" in at else F(0)
                else:
                    onset = _fr(at["offset"])
                    dur = _fr(n["duration"])
                    if dur <= 0:
                        continue
                    grace_order = F(0)
                p = n.get("pitch", {})
                vel = None
                perf = n.get("performance") or {}
                if "velocity" in perf:
                    vel = float(perf["velocity"])
                nn = Note(onset, dur, p.get("step", "C"), p.get("alter", 0), p.get("octave", 4),
                          vel=vel, nid=n.get("id"))
                nn.accidental = n.get("accidental")
                nn.is_grace = is_grace
                nn.grace_slash = bool(n.get("slash"))
                nn.grace_order = grace_order
                if show_fingerings:
                    nn.fingering = fing.get(nn.id)
                if nn.id in tie_starts:
                    nn.tie_start = True
                if nn.id in tie_stops:
                    nn.tie_stop = True
                if nn.id in ornaments_by_id:
                    nn.ornaments = list(ornaments_by_id[nn.id])
                if nn.id in articulations_by_id:
                    nn.articulations = list(articulations_by_id[nn.id])
                if nn.id in arpeggio_by_id:
                    nn.arpeggio = arpeggio_by_id[nn.id]
                if nn.id in fermata_by_id:
                    nn.fermata = fermata_by_id[nn.id]
                if nn.id in slur_starts:
                    nn.slur_starts = list(slur_starts[nn.id])
                if nn.id in slur_stops:
                    nn.slur_stops = list(slur_stops[nn.id])
                if nn.id in gliss_starts:
                    nn.gliss_starts = list(gliss_starts[nn.id])
                if nn.id in gliss_stops:
                    nn.gliss_stops = list(gliss_stops[nn.id])
                notes.append(nn)
            for nn in notes:
                vb.add_note(nn)
            vb.build_chords()
            m.voices.append(vb)

    # divisions = enough per-quarter resolution so every onset/dur/split boundary integral
    dens = {4, 12}  # bar lengths & thirds may appear
    def _touch(fr):
        dens.add(fr.denominator)
    _touch(m.end)
    for pos, beats, bt in m.metres:
        _touch(pos); _touch(F(beats, bt))
    for pos, fifths in m.keys: _touch(pos)
    for pos, bpm in m.tempos: _touch(pos)
    for pos, val in m.dynamics: _touch(pos)
    for vb in m.voices:
        for ev in vb.events:
            _touch(ev["onset"])
            for pc in ev["pieces"]:
                _touch(pc.onset); _touch(pc.dur)
    div_q = 1
    for dd in sorted(dens):
        if div_q > 100000:
            break
        div_q = lcm(div_q, dd)
    m.divisions = div_q

    _plan_measures(m)
    _assign_fingerings(m)
    return m


# ------------------------------------------------------- measure planning

def _metre_at(m, pos):
    cur = m.metres[0]
    for seg in m.metres:
        if seg[0] <= pos:
            cur = seg
        else:
            break
    return cur


def _key_at(m, pos):
    cur = m.keys[0] if m.keys else (F(0), 0)
    for seg in m.keys:
        if seg[0] <= pos:
            cur = seg
        else:
            break
    return cur


def _bar_cache(m):
    if getattr(m, "_bars", None) is None:
        bars = []
        for i, (pos, beats, bt) in enumerate(m.metres):
            bl = F(beats, bt)
            start = pos
            nxt_pos = m.metres[i + 1][0] if i + 1 < len(m.metres) else None
            limit = nxt_pos if nxt_pos is not None else m.end + bl
            guard = 0
            while start < limit and guard < 100000:
                bars.append((start, bl))
                start += bl
                guard += 1
        if not bars:
            bars = [(F(0), F(4))]
        m._bars = bars
    return m._bars


def _bar_span(m, index):
    """Return (start, length) of bar `index` (metric grid, metres changes honoured)."""
    bars = _bar_cache(m)
    if index < len(bars):
        return bars[index]
    start, bl = bars[-1]
    start = start + bl * (index - len(bars) + 1)
    return (start, bl)


def _plan_measures(m):
    """Assign every event to measures; split notes crossing barlines with ties."""
    for vb in m.voices:
        planned = []  # events expanded per bar: dicts onset_abs start/end pieces tie flags
        for ev in vb.events:
            if ev["kind"] == "rest":
                planned.append(ev)
                continue
            first = ev["pieces"][0]
            if first.is_grace:
                planned.append(ev)
                continue
            start, end = first.onset, first.onset + first.dur
            t = start
            chain = []
            while t < end:
                bi = _bar_index_of(m, t)
                bs, bl = _bar_span(m, bi)
                seg_end = min(end, bs + bl)
                seg_dur = seg_end - t
                is_first = (t == start)
                is_last = (seg_end >= end - F(1, 10 ** 9))
                grp = []
                for pi, pc in enumerate(ev["pieces"]):
                    clone = Note(t, seg_dur, pc.step, pc.alter, pc.octave, vel=pc.vel, nid=pc.id)
                    clone.fingering = pc.fingering if is_first else None
                    clone.accidental = pc.accidental if is_first else None
                    clone.ornaments = list(pc.ornaments) if is_first else []
                    clone.articulations = list(pc.articulations) if is_first else []
                    clone.arpeggio = pc.arpeggio if is_first else None
                    clone.slur_starts = list(pc.slur_starts) if is_first else []
                    clone.gliss_starts = list(pc.gliss_starts) if is_first else []
                    clone.fermata = pc.fermata if is_last else None
                    clone.slur_stops = list(pc.slur_stops) if is_last else []
                    clone.gliss_stops = list(pc.gliss_stops) if is_last else []
                    clone.tie_stop = (not is_first) or (is_first and pc.tie_stop)
                    clone.tie_start = (not is_last) or (is_last and pc.tie_start)
                    grp.append(clone)
                planned.append({"kind": "note", "onset": t, "pieces": grp})
                chain.append((t, grp))
                t = seg_end
            # tie distances for MuseScore <Spanner type="Tie"> locations
            for k, (pos, grp) in enumerate(chain):
                for pc in grp:
                    pc.tie_next_dt = (chain[k + 1][0] - pos) if (pc.tie_start and k + 1 < len(chain)) else None
                    pc.tie_prev_dt = (chain[k - 1][0] - pos) if (pc.tie_stop and k > 0) else None
        vb.planned = planned


def _bar_index_of(m, t):
    lo, hi = 0, 4096
    while lo < hi:
        mid = (lo + hi) // 2
        s, _l = _bar_span(m, mid)
        if s <= t:
            lo = mid + 1
        else:
            hi = mid
    return max(0, lo - 1)


def _assign_fingerings(m):
    pass  # fingerings already cloned onto Note objects


# ---------------------------------------------------------------- musicxml

_DYN_TEXT = [
    (38, ("piano", "pp")), (50, ("piano", "p")), (62, ("mezzo-piano", "mp")),
    (74, ("mezzo-forte", "mf")), (86, ("forte", "f")), (200, ("fortissimo", "ff")),
]


def _dyn_for(value):
    for threshold, (xml, sym) in _DYN_TEXT:
        if value <= threshold:
            return xml, sym
    return ("fff", "fff")


def _esc(s):
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _key_alter_map(fifths):
    """Return dict step->alter for a key signature."""
    order_sharp = ["F", "C", "G", "D", "A", "E", "B"]
    order_flat = ["B", "E", "A", "D", "G", "C", "F"]
    mapping = {}
    n = abs(fifths)
    if fifths > 0:
        for st in order_sharp[:min(n, 7)]:
            mapping[st] = 1
    elif fifths < 0:
        for st in order_flat[:min(n, 7)]:
            mapping[st] = -1
    return mapping


_CHORD_RE = re.compile(r"^([A-G])([#b]?)(.*?)(?:/([A-G])([#b]?))?$")
_KIND_MAP = {
    "": ("major", ""),
    "maj": ("major", ""),
    "M": ("major", ""),
    "m": ("minor", "m"),
    "min": ("minor", "m"),
    "-": ("minor", "m"),
    "7": ("dominant", "7"),
    "maj7": ("major-seventh", "maj7"),
    "M7": ("major-seventh", "maj7"),
    "m7": ("minor-seventh", "m7"),
    "min7": ("minor-seventh", "m7"),
    "dim": ("diminished", "dim"),
    "dim7": ("diminished-seventh", "dim7"),
    "m7b5": ("half-diminished", "m7b5"),
    "aug": ("augmented", "aug"),
    "+": ("augmented", "+"),
    "sus2": ("suspended-second", "sus2"),
    "sus4": ("suspended-fourth", "sus4"),
    "sus": ("suspended-fourth", "sus4"),
    "6": ("major-sixth", "6"),
    "m6": ("minor-sixth", "m6"),
    "9": ("dominant-ninth", "9"),
    "add9": ("major", "add9"),
    "5": ("power", "5"),
}


def _write_harmony(out, text):
    m = _CHORD_RE.match((text or "").strip())
    if not m:
        return
    rstep, ralt_s, qual, bstep, balt_s = m.groups()
    ralt = {"#": 1, "b": -1}.get(ralt_s, 0)
    kind_xml, kind_txt = _KIND_MAP.get(qual, ("other", qual))
    out.write('      <harmony>\n')
    out.write('        <root>\n')
    out.write(f'          <root-step>{rstep}</root-step>\n')
    if ralt:
        out.write(f'          <root-alter>{ralt}</root-alter>\n')
    out.write('        </root>\n')
    out.write(f'        <kind text="{_esc(kind_txt)}">{kind_xml}</kind>\n')
    if bstep:
        balt = {"#": 1, "b": -1}.get(balt_s, 0)
        out.write('        <bass>\n')
        out.write(f'          <bass-step>{bstep}</bass-step>\n')
        if balt:
            out.write(f'          <bass-alter>{balt}</bass-alter>\n')
        out.write('        </bass>\n')
    out.write('      </harmony>\n')


_ORNAMENT_XML = {
    "trill": "trill-mark",
    "turn": "turn",
    "inverted-turn": "inverted-turn",
    "vertical-turn": "vertical-turn",
    "inverted-vertical-turn": "inverted-vertical-turn",
    "mordent": "mordent",
    "inverted-mordent": "inverted-mordent",
}

_ARTICULATION_XML = {
    "staccato": "staccato",
    "accent": "accent",
    "tenuto": "tenuto",
    "staccatissimo": "staccatissimo",
    "strong-accent": "strong-accent",
    "detached-legato": "detached-legato",
    "spiccato": "spiccato",
    "soft-accent": "soft-accent",
    "breath-mark": "breath-mark",
    "breath-mark-tick": "breath-mark",
    "caesura": "caesura",
    "stress": "stress",
    "unstress": "unstress",
    "scoop": "scoop",
    "plop": "plop",
    "doit": "doit",
    "falloff": "falloff",
}

_CLEF_XML = {
    "treble": ("G", 2),
    "bass": ("F", 4),
    "alto": ("C", 3),
    "tenor": ("C", 4),
    "percussion": ("percussion", 2),
}


def _write_direction(out, d, nstaves):
    kind = d["kind"]
    st_num = d.get("staff", 0) + 1
    if kind == "wedge":
        placement = "below"
        niente_attr = ' niente="yes"' if d.get("niente") else ''
        inner = f'<wedge type="{_esc(d["type"])}"{niente_attr}/>'
    elif kind == "pedal":
        placement = "below"
        inner = f'<pedal type="{_esc(d["type"])}" line="yes"/>'
    elif kind == "octave-shift":
        placement = "above" if d["type"] == "down" else "below"
        size_attr = f' size="{d["size"]}"' if d["type"] != "stop" else ''
        inner = f'<octave-shift type="{_esc(d["type"])}"{size_attr}/>'
    elif kind == "words":
        placement = d.get("placement", "above")
        inner = f'<words>{_esc(d["text"])}</words>'
    else:
        return
    out.write(f'      <direction placement="{placement}">\n')
    out.write('        <direction-type>\n')
    out.write(f'          {inner}\n')
    out.write('        </direction-type>\n')
    if nstaves > 1:
        out.write(f'        <staff>{st_num}</staff>\n')
    out.write('      </direction>\n')


def _build_notations(pc, ci, n_segs, seg_tie_stop, seg_tie_start):
    notations = []
    if seg_tie_stop:
        notations.append('<tied type="stop"/>')
    if seg_tie_start:
        notations.append('<tied type="start"/>')
    if ci == 0:
        for snum in pc.slur_starts:
            notations.append(f'<slur type="start" number="{snum}"/>')
    if ci == n_segs - 1:
        for snum in pc.slur_stops:
            notations.append(f'<slur type="stop" number="{snum}"/>')
    if ci == 0:
        for gnum, ltype in pc.gliss_starts:
            tag = "slide" if ltype == "slide" else "glissando"
            lt = "solid" if ltype == "slide" else (ltype if ltype in ("wavy", "solid", "dashed", "dotted") else "wavy")
            notations.append(f'<{tag} line-type="{lt}" type="start" number="{gnum}"/>')
    if ci == n_segs - 1:
        for gnum, ltype in pc.gliss_stops:
            tag = "slide" if ltype == "slide" else "glissando"
            notations.append(f'<{tag} type="stop" number="{gnum}"/>')
    if ci == 0 and pc.ornaments:
        orn_parts = []
        for oname, extra in pc.ornaments:
            if oname == "tremolo":
                orn_parts.append(f'<tremolo type="single">{int(extra)}</tremolo>')
            elif oname in _ORNAMENT_XML:
                orn_parts.append(f'<{_ORNAMENT_XML[oname]}/>')
            elif oname == "other" and extra:
                orn_parts.append(f'<other-ornament>{_esc(extra)}</other-ornament>')
        if orn_parts:
            notations.append('<ornaments>' + ''.join(orn_parts) + '</ornaments>')
    if ci == 0 and pc.fingering:
        notations.append(f'<technical><fingering>{_esc(pc.fingering)}</fingering></technical>')
    if ci == 0 and pc.articulations:
        art_parts = []
        for aname in pc.articulations:
            tag = _ARTICULATION_XML.get(aname)
            if tag:
                art_parts.append(f'<{tag}/>')
        if art_parts:
            notations.append('<articulations>' + ''.join(art_parts) + '</articulations>')
    if ci == n_segs - 1 and pc.fermata:
        fshape, ftype = pc.fermata
        tattr = f' type="{_esc(ftype)}"' if ftype in ("upright", "inverted") else ''
        if fshape and fshape != "normal":
            notations.append(f'<fermata{tattr}>{_esc(fshape)}</fermata>')
        else:
            notations.append(f'<fermata{tattr}/>')
    if ci == 0 and pc.arpeggio:
        if pc.arpeggio == "non-arpeggiated":
            notations.append('<non-arpeggiate/>')
        elif pc.arpeggio in ("up", "down"):
            notations.append(f'<arpeggiate direction="{pc.arpeggio}"/>')
        else:
            notations.append('<arpeggiate/>')
    return notations


def model_to_musicxml(m):
    div = m.divisions
    out = io.StringIO()
    out.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    out.write('<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
              '"http://www.musicxml.org/dtds/partwise.dtd">\n')
    out.write('<score-partwise version="4.0">\n')
    if m.title:
        out.write(f'  <work>\n    <work-title>{_esc(m.title)}</work-title>\n  </work>\n')
    out.write('  <identification>\n    <encoding>\n      <software>SongscriptionDL</software>\n    </encoding>\n  </identification>\n')

    # -------- part list (single piano part) --------
    out.write('  <part-list>\n')
    out.write('    <score-part id="P1">\n')
    out.write(f'      <part-name>{_esc(m.instrument_name)}</part-name>\n')
    out.write('    </score-part>\n')
    out.write('  </part-list>\n')
    out.write('  <part id="P1">\n')

    voices_sorted = sorted(m.voices, key=lambda v: (v.staff_index, v.xml_voice))
    voices_sorted = [v for v in voices_sorted if v.events]  # drop empty voices
    if not voices_sorted:
        return '<?xml version="1.0" encoding="UTF-8"?>\n<score-partwise version="4.0"/>\n'

    staff_indices = sorted({v.staff_index for v in voices_sorted})
    nstaves = len(staff_indices)

    # bar count
    nbars = 0
    while True:
        s, _l = _bar_span(m, nbars)
        if s >= m.end:
            break
        nbars += 1

    # group dynamics per measure (prefer explicit dynamic marks from Songscription)
    dyn_at = {}
    if m.dyn_marks:
        for pos, sym in m.dyn_marks:
            bi = _bar_index_of(m, pos)
            if bi not in dyn_at:
                dyn_at[bi] = (sym, None, pos)
    else:
        for pos, val in m.dynamics:
            bi = _bar_index_of(m, pos)
            if bi not in dyn_at:
                _dxml, dsym = _dyn_for(val)
                dyn_at[bi] = (dsym, val, pos)

    # group chord symbols per measure
    chords_by_bar = {}
    for pos, txt in m.chords:
        bi = _bar_index_of(m, pos)
        chords_by_bar.setdefault(bi, []).append((pos, txt))

    # group time-positioned directions (hairpins, pedals, octave-shifts, words) per (bar, staff)
    dirs_by_bar_staff = {}
    for d in m.directions:
        bi = _bar_index_of(m, d["pos"])
        if bi >= nbars and nbars > 0:
            bi = nbars - 1
        dirs_by_bar_staff.setdefault((bi, d.get("staff", 0)), []).append(d)

    # group clef changes per (bar, staff)
    clefs_by_bar_staff = {}
    for st_idx in staff_indices:
        prev_c = _clef_for_staff(m, st_idx, F(0))
        for pos, cname in m.staff_clefs.get(st_idx, []):
            if pos <= F(0):
                prev_c = cname
                continue
            if cname != prev_c:
                bi = _bar_index_of(m, pos)
                clefs_by_bar_staff.setdefault((bi, st_idx), []).append((pos, cname))
                prev_c = cname

    tempo_at = {}
    for pos, bpm in m.tempos:
        bi = _bar_index_of(m, pos)
        if bi not in tempo_at:
            tempo_at[bi] = (bpm, pos, m.tempo_labels.get(pos))

    last_dyn_sym = None
    for bi in range(nbars):
        bs, bl = _bar_span(m, bi)
        out.write(f'    <measure number="{bi + 1}">\n')
        attrs_done = False

        # bar-start clef changes (pos == bs)
        bar_start_clefs = {}
        mid_bar_clefs = {}
        for st_idx in staff_indices:
            for cpos, cname in clefs_by_bar_staff.get((bi, st_idx), []):
                if cpos - bs < F(1, 10 ** 6):
                    bar_start_clefs[st_idx] = cname
                else:
                    mid_bar_clefs.setdefault(st_idx, []).append((cpos, cname))

        def attributes_block():
            nonlocal attrs_done
            if attrs_done:
                return
            attrs_done = True
            items = []
            if bi == 0:
                items.append(f'        <divisions>{div}</divisions>\n')
            kpos, kfifths = _key_at(m, bs)
            if bi == 0 or (_key_at(m, bs) != _key_at(m, _bar_span(m, bi - 1)[0])):
                items.append(f'        <key>\n          <fifths>{kfifths}</fifths>\n        </key>\n')
            bpos, beats, bt = _metre_at(m, bs)
            if bi == 0 or (_metre_at(m, bs) != _metre_at(m, _bar_span(m, bi - 1)[0])):
                items.append(f'        <time>\n          <beats>{beats}</beats>\n          <beat-type>{bt}</beat-type>\n        </time>\n')
            if bi == 0:
                if nstaves > 1:
                    items.append(f'        <staves>{nstaves}</staves>\n')
                for st_idx in staff_indices:
                    clef = _clef_for_staff(m, st_idx, bs)
                    sym, line = _CLEF_XML.get(clef, ("G", 2))
                    clef_attr = f' number="{st_idx + 1}"' if nstaves > 1 else ''
                    items.append(f'        <clef{clef_attr}>\n          <sign>{sym}</sign>\n          <line>{line}</line>\n        </clef>\n')
            elif bar_start_clefs:
                for st_idx in sorted(bar_start_clefs):
                    sym, line = _CLEF_XML.get(bar_start_clefs[st_idx], ("G", 2))
                    clef_attr = f' number="{st_idx + 1}"' if nstaves > 1 else ''
                    items.append(f'        <clef{clef_attr}>\n          <sign>{sym}</sign>\n          <line>{line}</line>\n        </clef>\n')
            if items:
                out.write('      <attributes>\n')
                for it in items:
                    out.write(it)
                out.write('      </attributes>\n')

        # direction blocks (tempo, dynamics) positioned at bar start
        if attrs_done is False:
            attributes_block()
        first_voice_id = voices_sorted[0].xml_voice
        if bi in tempo_at and tempo_at[bi][1] - bs < F(1, 10 ** 6):
            bpm = round(tempo_at[bi][0], 4)
            label = tempo_at[bi][2]
            if label:
                bpm_txt = label
            else:
                bpm_i = int(round(bpm))
                bpm_txt = str(bpm_i) if abs(bpm - bpm_i) < 0.05 else f"{bpm:.2f}".rstrip("0").rstrip(".")
            out.write('      <direction placement="above">\n')
            out.write('        <direction-type>\n')
            out.write('          <metronome>\n            <beat-unit>quarter</beat-unit>\n')
            out.write(f'            <per-minute>{_esc(bpm_txt)}</per-minute>\n          </metronome>\n')
            out.write('        </direction-type>\n')
            out.write('        <staff>1</staff>\n')
            out.write(f'        <sound tempo="{bpm:.4f}" />\n')
            out.write('      </direction>\n')
        if bi in dyn_at:
            dsym, dval, _dpos = dyn_at[bi]
            if dsym != last_dyn_sym:
                last_dyn_sym = dsym
                out.write('      <direction placement="below">\n')
                out.write('        <direction-type>\n')
                out.write(f'          <dynamics><{_esc(dsym)}/></dynamics>\n')
                out.write('        </direction-type>\n')
                out.write(f'        <voice>{first_voice_id}</voice>\n')
                out.write('        <staff>1</staff>\n')
                if dval is not None:
                    out.write(f'        <sound dynamics="{round(dval, 2)}"/>\n')
                out.write('      </direction>\n')

        # serialize voice-by-voice; skip secondary voices in bars where they have no notes
        # so MuseScore doesn't display clutter rests in every single-voice measure.
        primary_voice_for_staff = {}
        for v in voices_sorted:
            if v.staff_index not in primary_voice_for_staff:
                primary_voice_for_staff[v.staff_index] = v.xml_voice

        bar_chords = list(chords_by_bar.get(bi, []))
        kmap = _key_alter_map(_key_at(m, bs)[1])
        bar_alter_by_staff = {st_idx: {} for st_idx in staff_indices}
        emitted_any = False
        for vi, v in enumerate(voices_sorted):
            events = [e for e in getattr(v, "planned", []) if _bar_index_of(m, e["onset"]) == bi]
            events.sort(key=lambda e: (e["onset"], 0 if e["pieces"][0].is_grace else 1, e["pieces"][0].grace_order))
            is_primary = (primary_voice_for_staff.get(v.staff_index) == v.xml_voice)
            if not events and not is_primary:
                continue

            if emitted_any:
                out.write('      <backup>\n')
                out.write(f'        <duration>{int(bl * 4 * div)}</duration>\n')
                out.write('      </backup>\n')
            emitted_any = True

            bar_dirs = list(dirs_by_bar_staff.get((bi, v.staff_index), [])) if is_primary else []
            bar_mid_clefs = list(mid_bar_clefs.get(v.staff_index, [])) if is_primary else []
            bar_alter = bar_alter_by_staff[v.staff_index]

            if vi == 0 and bar_chords and bar_chords[0][0] <= bs + F(1, 10 ** 9):
                _write_harmony(out, bar_chords.pop(0)[1])
            while bar_dirs and bar_dirs[0]["pos"] <= bs + F(1, 10 ** 9):
                _write_direction(out, bar_dirs.pop(0), nstaves)

            if not events:
                out.write('      <note>\n')
                out.write('        <rest measure="yes"/>\n')
                out.write(f'        <duration>{int(bl * 4 * div)}</duration>\n')
                out.write(f'        <voice>{v.xml_voice}</voice>\n')
                out.write(f'        <staff>{v.staff_index + 1}</staff>\n')
                out.write('      </note>\n')
                while bar_dirs:
                    _write_direction(out, bar_dirs.pop(0), nstaves)
                continue

            filled = F(0)
            for ev in events:
                gap = ev["onset"] - (bs + filled)
                if gap > F(1, 10 ** 9):
                    for rt, rd, rq in split_duration(gap * 4):
                        _write_rest(out, rt, rd, rq, div, v.xml_voice, v.staff_index + 1)
                    filled += gap
                if vi == 0:
                    while bar_chords and bar_chords[0][0] <= ev["onset"] + F(1, 10 ** 9):
                        _write_harmony(out, bar_chords.pop(0)[1])
                while bar_mid_clefs and bar_mid_clefs[0][0] <= ev["onset"] + F(1, 10 ** 9):
                    _cpos, cname = bar_mid_clefs.pop(0)
                    sym, line = _CLEF_XML.get(cname, ("G", 2))
                    clef_attr = f' number="{v.staff_index + 1}"' if nstaves > 1 else ''
                    out.write('      <attributes>\n')
                    out.write(f'        <clef{clef_attr}>\n          <sign>{sym}</sign>\n          <line>{line}</line>\n        </clef>\n')
                    out.write('      </attributes>\n')
                while bar_dirs and bar_dirs[0]["pos"] <= ev["onset"] + F(1, 10 ** 9):
                    _write_direction(out, bar_dirs.pop(0), nstaves)
                pieces = ev["pieces"]
                is_grace = pieces[0].is_grace
                segs = split_duration(pieces[0].dur * 4)
                if is_grace:
                    segs = [segs[0]]
                n_segs = len(segs)
                for ci, (tname, dots, ql_q) in enumerate(segs):
                    seg_frac = F(ql_q)  # quarter units
                    for pi, pc in enumerate(pieces):
                        chord_tag = '<chord/>\n' if pi > 0 else ''
                        seg_tie_stop = (not is_grace) and ((ci > 0) or pc.tie_stop)
                        seg_tie_start = (not is_grace) and ((ci < n_segs - 1) or pc.tie_start)
                        alter_line = f'<alter>{pc.alter}</alter>' if pc.alter else ''
                        kalt = kmap.get(pc.step, 0)
                        prev_alt = bar_alter.get((pc.step, pc.octave), kalt)
                        acc = ''
                        if ci == 0:
                            show_acc = False
                            if pc.accidental == "hide":
                                show_acc = False
                            elif pc.accidental in ("show", "cautionary", "parentheses"):
                                show_acc = True
                            elif (not seg_tie_stop) and pc.alter != prev_alt:
                                show_acc = True
                            if show_acc:
                                accname = {-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"}.get(pc.alter)
                                if accname:
                                    extra_attr = ''
                                    if pc.accidental == "cautionary":
                                        extra_attr = ' cautionary="yes"'
                                    elif pc.accidental == "parentheses":
                                        extra_attr = ' parentheses="yes"'
                                    acc = f'<accidental{extra_attr}>{accname}</accidental>'
                            bar_alter[(pc.step, pc.octave)] = pc.alter
                        out.write('      <note>\n')
                        if is_grace:
                            slash_attr = ' slash="yes"' if pc.grace_slash else ''
                            out.write(f'        <grace{slash_attr}/>\n')
                        if chord_tag:
                            out.write('        ' + chord_tag)
                        out.write(f'        <pitch>\n          <step>{pc.step}</step>\n')
                        if alter_line:
                            out.write(f'          {alter_line}\n')
                        out.write(f'          <octave>{pc.octave}</octave>\n        </pitch>\n')
                        if not is_grace:
                            out.write(f'        <duration>{int(seg_frac * div)}</duration>\n')
                        if seg_tie_stop:
                            out.write('        <tie type="stop"/>\n')
                        if seg_tie_start:
                            out.write('        <tie type="start"/>\n')
                        out.write(f'        <voice>{v.xml_voice}</voice>\n')
                        out.write(f'        <type>{tname}</type>\n')
                        for _d in range(dots):
                            out.write('        <dot/>\n')
                        if acc:
                            out.write('        ' + acc.strip() + '\n')
                        out.write(f'        <staff>{v.staff_index + 1}</staff>\n')
                        notations = _build_notations(pc, ci, n_segs, seg_tie_stop, seg_tie_start)
                        if notations:
                            out.write('        <notations>' + ''.join(notations) + '</notations>\n')
                        out.write('      </note>\n')
                if not is_grace:
                    filled += pieces[0].dur
            while bar_dirs:
                _write_direction(out, bar_dirs.pop(0), nstaves)
            # fill rest of bar
            while filled < bl - F(1, 10 ** 9):
                gap = bl - filled
                for rt, rd, rq in split_duration(gap * 4):
                    _write_rest(out, rt, rd, rq, div, v.xml_voice, v.staff_index + 1)
                filled = bl

        out.write('    </measure>\n')
    out.write('  </part>\n')
    out.write('</score-partwise>\n')
    return out.getvalue()


def _piece_group_len(pieces):
    return pieces[0].dur


def _clef_for_staff(m, staff_index, pos):
    clefs = m.staff_clefs.get(staff_index, [])
    cur = "treble" if staff_index == 0 else "bass"
    for cpos, cname in clefs:
        if cpos <= pos:
            cur = cname
        else:
            break
    return cur


def _write_rest(out, tname, dots, ql_q, div, voice, staff):
    out.write('      <note>\n')
    out.write('        <rest/>\n')
    out.write(f'        <duration>{int(ql_q * div)}</duration>\n')
    out.write(f'        <voice>{voice}</voice>\n')
    out.write(f'        <type>{tname}</type>\n')
    for _d in range(dots):
        out.write('        <dot/>\n')
    out.write(f'        <staff>{staff}</staff>\n')
    out.write('      </note>\n')


# ---------------------------------------------------------------- mscx

_ORNAMENT_MSCX = {
    "trill": "ornamentTrill",
    "turn": "ornamentTurn",
    "inverted-turn": "ornamentTurnInverted",
    "mordent": "ornamentMordent",
    "inverted-mordent": "ornamentShortTrill",
}

_ARTICULATION_MSCX = {
    "staccato": "articStaccatoAbove",
    "accent": "articAccentAbove",
    "tenuto": "articTenutoAbove",
    "staccatissimo": "articStaccatissimoAbove",
    "strong-accent": "articMarcatoAbove",
    "detached-legato": "articTenutoStaccatoAbove",
}

_CLEF_MSCX = {
    "treble": "G",
    "bass": "F",
    "alto": "C3",
    "tenor": "C4",
}

_TREMOLO_MSCX = {1: "r8", 2: "r16", 3: "r32", 4: "r64", 5: "r64"}


def model_to_mscx(m):
    """Emit a MuseScore 3/4 compatible .mscx (single piano part, grand staff).

    Uses standard MuseScore 3.02 XML layout (<Part> with <Staff> declarations,
    separate <Staff id="1..N"> blocks, and <Measure>/<voice> streams) which
    MuseScore Studio 4 imports and upgrades cleanly.
    """
    def esc(s):
        return _esc(s)

    voices_sorted = sorted(m.voices, key=lambda v: (v.staff_index, v.xml_voice))
    voices_sorted = [v for v in voices_sorted if v.events]
    nstaves = (max(v.staff_index for v in voices_sorted) + 1) if voices_sorted else 1

    nbars = 0
    while True:
        s, _l = _bar_span(m, nbars)
        if s >= m.end:
            break
        nbars += 1

    tempo_at = {}
    for pos, bpm in m.tempos:
        bi = _bar_index_of(m, pos)
        if bi not in tempo_at:
            tempo_at[bi] = bpm

    clefs_by_bar_staff = {}
    for si in range(nstaves):
        prev_c = _clef_for_staff(m, si, F(0))
        for pos, cname in m.staff_clefs.get(si, []):
            if pos <= F(0):
                prev_c = cname
                continue
            if cname != prev_c:
                bi = _bar_index_of(m, pos)
                clefs_by_bar_staff.setdefault((bi, si), []).append((pos, cname))
                prev_c = cname

    out = io.StringIO()
    out.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    out.write('<museScore version="3.02">\n')
    out.write('  <programVersion>3.6.2</programVersion>\n')
    out.write('  <programRevision>3224f34</programRevision>\n')
    out.write('  <Score>\n')
    out.write('    <LayerTag id="0" tag="default"></LayerTag>\n')
    out.write('    <currentLayer>0</currentLayer>\n')
    out.write('    <Division>480</Division>\n')
    out.write('    <Style>\n      <Spatium>1.74978</Spatium>\n    </Style>\n')
    if m.title:
        out.write(f'    <metaTag name="workTitle">{esc(m.title)}</metaTag>\n')
    out.write('    <Part>\n')
    for si in range(nstaves):
        out.write(f'      <Staff id="{si + 1}">\n')
        out.write('        <StaffType group="pitched">\n          <name>stdNormal</name>\n        </StaffType>\n')
        if si == 0 and nstaves > 1:
            out.write(f'        <bracket type="1" span="{nstaves}" col="0"/>\n')
            out.write('        <barLineSpan>1</barLineSpan>\n')
        init_clef = _CLEF_MSCX.get(_clef_for_staff(m, si, F(0)), "G" if si == 0 else "F")
        if init_clef != "G":
            out.write(f'        <defaultClef>{init_clef}</defaultClef>\n')
        out.write('      </Staff>\n')
    out.write(f'      <trackName>{esc(m.instrument_name)}</trackName>\n')
    out.write('      <Instrument id="piano">\n')
    out.write(f'        <longName>{esc(m.instrument_name)}</longName>\n')
    out.write('        <shortName>Pno.</shortName>\n')
    out.write('        <instrumentId>keyboard.piano</instrumentId>\n')
    out.write('        <Channel>\n          <program value="0"/>\n          <synti>Fluid</synti>\n        </Channel>\n')
    out.write('      </Instrument>\n')
    out.write('    </Part>\n')

    for si in range(nstaves):
        out.write(f'    <Staff id="{si + 1}">\n')
        if si == 0 and m.title:
            out.write('      <VBox>\n        <height>10</height>\n        <Text>\n'
                      f'          <style>Title</style>\n          <text>{esc(m.title)}</text>\n'
                      '        </Text>\n      </VBox>\n')
        staff_voices = [v for v in voices_sorted if v.staff_index == si]
        prev_key = None
        prev_time = None
        for bi in range(nbars):
            bs, bl = _bar_span(m, bi)
            out.write('      <Measure>\n')
            kpos, kfifths = _key_at(m, bs)
            bpos, beats, bt = _metre_at(m, bs)
            key_changed = (prev_key != kfifths)
            time_changed = (prev_time != (beats, bt))
            prev_key = kfifths
            prev_time = (beats, bt)

            for vi, v in enumerate(staff_voices):
                events = [e for e in getattr(v, "planned", []) if _bar_index_of(m, e["onset"]) == bi]
                events.sort(key=lambda e: (e["onset"], 0 if e["pieces"][0].is_grace else 1, e["pieces"][0].grace_order))
                if vi > 0 and not events:
                    continue
                out.write('        <voice>\n')
                bar_clefs = list(clefs_by_bar_staff.get((bi, si), [])) if vi == 0 else []
                if vi == 0:
                    while bar_clefs and bar_clefs[0][0] <= bs + F(1, 10 ** 9):
                        _cpos, cname = bar_clefs.pop(0)
                        ct = _CLEF_MSCX.get(cname, "G")
                        out.write(f'          <Clef>\n            <concertClefType>{ct}</concertClefType>\n'
                                  f'            <transposingClefType>{ct}</transposingClefType>\n          </Clef>\n')
                    if key_changed:
                        out.write(f'          <KeySig>\n            <accidental>{kfifths}</accidental>\n          </KeySig>\n')
                    if time_changed:
                        out.write(f'          <TimeSig>\n            <sigN>{beats}</sigN>\n            <sigD>{bt}</sigD>\n          </TimeSig>\n')
                    if si == 0 and bi in tempo_at:
                        bpm = tempo_at[bi]
                        tps = bpm / 60.0
                        bpm_txt = str(int(round(bpm)))
                        out.write('          <Tempo>\n'
                                  f'            <tempo>{tps:.5f}</tempo>\n'
                                  '            <followText>1</followText>\n'
                                  f'            <text><sym>metNoteQuarterUp</sym> = {bpm_txt}</text>\n'
                                  '          </Tempo>\n')
                cursor_rel = F(0)
                for ev in events:
                    gap = ev["onset"] - (bs + cursor_rel)
                    if gap > F(1, 10 ** 9):
                        for tname, dots, ql_q in _split_dura(gap * 4):
                            out.write('          <Rest>\n')
                            if dots:
                                out.write(f'            <dots>{dots}</dots>\n')
                            out.write(f'            <durationType>{tname}</durationType>\n')
                            out.write('          </Rest>\n')
                            cursor_rel += F(ql_q) / 4
                    while bar_clefs and bar_clefs[0][0] <= ev["onset"] + F(1, 10 ** 9):
                        _cpos, cname = bar_clefs.pop(0)
                        ct = _CLEF_MSCX.get(cname, "G")
                        out.write(f'          <Clef>\n            <concertClefType>{ct}</concertClefType>\n'
                                  f'            <transposingClefType>{ct}</transposingClefType>\n          </Clef>\n')
                    is_grace = ev["pieces"][0].is_grace
                    segs = _split_dura(ev["pieces"][0].dur * 4)
                    if is_grace:
                        segs = [segs[0]]
                    n_segs = len(segs)
                    for ci, (tname, dots, ql_q) in enumerate(segs):
                        seg_len = F(ql_q) / 4
                        out.write('          <Chord>\n')
                        if dots:
                            out.write(f'            <dots>{dots}</dots>\n')
                        out.write(f'            <durationType>{tname}</durationType>\n')
                        if is_grace:
                            out.write('            <acciaccatura/>\n' if ev["pieces"][0].grace_slash else '            <appoggiatura/>\n')
                        if ci == 0:
                            seen_arts = set()
                            trem_strokes = None
                            for pc in ev["pieces"]:
                                for oname, extra in pc.ornaments:
                                    if oname == "tremolo":
                                        trem_strokes = int(extra)
                                    elif oname in _ORNAMENT_MSCX and _ORNAMENT_MSCX[oname] not in seen_arts:
                                        seen_arts.add(_ORNAMENT_MSCX[oname])
                                        out.write(f'            <Articulation>\n              <subtype>{_ORNAMENT_MSCX[oname]}</subtype>\n            </Articulation>\n')
                                for aname in pc.articulations:
                                    sub = _ARTICULATION_MSCX.get(aname)
                                    if sub and sub not in seen_arts:
                                        seen_arts.add(sub)
                                        out.write(f'            <Articulation>\n              <subtype>{sub}</subtype>\n            </Articulation>\n')
                            if trem_strokes:
                                out.write(f'            <Tremolo>\n              <subtype>{_TREMOLO_MSCX.get(trem_strokes, "r16")}</subtype>\n            </Tremolo>\n')
                        if ci == n_segs - 1 and any(pc.fermata for pc in ev["pieces"]):
                            out.write('            <Fermata>\n              <subtype>fermataAbove</subtype>\n            </Fermata>\n')
                        for pc in ev["pieces"]:
                            tpc = 14 + STEP_TPC[pc.step] + 7 * pc.alter
                            out.write('            <Note>\n')
                            out.write(f'              <pitch>{pc.midi}</pitch>\n')
                            out.write(f'              <tpc>{tpc}</tpc>\n')
                            if ci == 0 and pc.fingering:
                                out.write(f'              <Fingering><text>{esc(pc.fingering)}</text></Fingering>\n')
                            next_dt = None if is_grace else (seg_len if (ci < n_segs - 1) else (pc.tie_next_dt if pc.tie_start else None))
                            prev_dt = None if is_grace else (-F(segs[ci - 1][2]) / 4 if (ci > 0) else (pc.tie_prev_dt if pc.tie_stop else None))
                            if next_dt is not None:
                                out.write('              <Spanner type="Tie">\n'
                                          '                <Tie/>\n'
                                          '                <next>\n'
                                          '                  <location staves="0" voices="0" '
                                          f'fractions="{next_dt.numerator}/{next_dt.denominator}"/>\n'
                                          '                </next>\n'
                                          '              </Spanner>\n')
                            if prev_dt is not None:
                                out.write('              <Spanner type="Tie">\n'
                                          '                <prev>\n'
                                          '                  <location staves="0" voices="0" '
                                          f'fractions="{prev_dt.numerator}/{prev_dt.denominator}"/>\n'
                                          '                </prev>\n'
                                          '              </Spanner>\n')
                            out.write('            </Note>\n')
                        if ci == 0:
                            arp = next((pc.arpeggio for pc in ev["pieces"] if pc.arpeggio), None)
                            if arp:
                                asub = {"arpeggiated": 0, "up": 1, "down": 2, "non-arpeggiated": 3}.get(arp, 0)
                                out.write(f'            <Arpeggio>\n              <subtype>{asub}</subtype>\n            </Arpeggio>\n')
                        out.write('          </Chord>\n')
                        if not is_grace:
                            cursor_rel += seg_len
                while cursor_rel < bl - F(1, 10 ** 9):
                    gap = bl - cursor_rel
                    for tname, dots, ql_q in _split_dura(gap * 4):
                        out.write('          <Rest>\n')
                        if dots:
                            out.write(f'            <dots>{dots}</dots>\n')
                        out.write(f'            <durationType>{tname}</durationType>\n')
                        out.write('          </Rest>\n')
                        cursor_rel += F(ql_q) / 4
                    cursor_rel = bl
                out.write('        </voice>\n')
            out.write('      </Measure>\n')
        out.write('    </Staff>\n')
    out.write('  </Score>\n')
    out.write('</museScore>\n')
    return out.getvalue()


def _split_dura(ql):
    """Like split_duration but returns (name, dots, quarter_len) preserving total."""
    return split_duration(ql)


def _container_xml(inner_name="score"):
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container>\n'
        '  <rootfiles>\n'
        f'    <rootfile full-path="{_esc(inner_name)}.mscx" description=""/>\n'
        '  </rootfiles>\n'
        '</container>\n'
    )


def wrap_mscz(mscx_xml, inner_name="score"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("META-INF/container.xml", _container_xml(inner_name))
        z.writestr(inner_name + ".mscx", mscx_xml)
    return buf.getvalue()
