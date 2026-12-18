#!/usr/bin/env python3
"""Regression tests for pianoscore.py (quantization, key/meter, hands, voices,
arpeggio pedal cleanup, MusicXML 4.0 validity, MuseScore CLI conversion, and MIDI)."""

import os
import sys
import tempfile
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pianoscore as ps  # noqa: E402
import server as srv  # noqa: E402


def _make_chopin_like_data():
    """4 bars at 120 BPM (0.5s/beat) in C major:
    LH bass whole/half note + pedaled 8th arpeggio; RH melody with syncopation + 1 triplet beat."""
    beats = [i * 0.5 for i in range(20)]
    downbeats = [i * 2.0 for i in range(5)]
    notes = []
    pedals = []
    # 4 bars of C major -> A minor -> F major -> G major
    chords = [
        (48, 55, 60, 64, 72),  # C
        (45, 52, 57, 60, 69),  # Am
        (41, 48, 53, 57, 65),  # F
        (43, 50, 55, 59, 67),  # G
    ]
    for bi, (b0, a1, a2, m1, m2) in enumerate(chords):
        t0 = bi * 2.0
        # Pedal held per bar (clean re-pedal lift before next downbeat)
        pedals.append([t0 + 0.02, t0 + 1.85])
        # LH arpeggio with pedal-extended tails (like Transkun V2 output!)
        notes.append([t0 + 0.00, t0 + 1.95, b0, 78])
        notes.append([t0 + 0.25, t0 + 1.95, a1, 62])
        notes.append([t0 + 0.50, t0 + 1.95, a2, 60])
        notes.append([t0 + 0.75, t0 + 1.95, a1, 58])
        # RH melody: dotted quarter + eighth + quarter + quarter
        notes.append([t0 + 0.00, t0 + 0.74, m2, 88])
        notes.append([t0 + 0.75, t0 + 0.99, m1, 76])
        if bi == 2:
            # Beat 3: eighth-note triplet
            notes.append([t0 + 1.00, t0 + 1.16, 65, 84])
            notes.append([t0 + 1.1667, t0 + 1.33, 67, 82])
            notes.append([t0 + 1.3333, t0 + 1.49, 69, 86])
            notes.append([t0 + 1.50, t0 + 1.98, 72, 90])
        else:
            notes.append([t0 + 1.00, t0 + 1.48, m2, 85])
            notes.append([t0 + 1.50, t0 + 1.98, m1, 80])
    return {"notes": notes, "pedals": pedals, "beats": beats, "downbeats": downbeats}


def test_engrave_and_xml_measure_sums():
    data = _make_chopin_like_data()
    sc = ps.engrave(data, title="Test Piece")
    assert sc.summary["bars"] == 4, sc.summary
    assert sc.summary["time"] == "4/4", sc.summary
    assert sc.summary["tempo"] == 120, sc.summary
    assert sc.summary["rightHand"] > 0 and sc.summary["leftHand"] > 0, sc.summary
    assert sc.summary["tripletBeats"] >= 1, sc.summary
    assert sc.summary["pedalMarks"] >= 4, sc.summary
    assert sc.midi.startswith(b"MThd"), "MIDI header invalid"

    # Parse MusicXML and verify every measure's voice sums to exact bar length (4 * DIV = 96)
    root = ET.fromstring(sc.musicxml)
    measures = root.findall(".//measure")
    assert len(measures) == 4, f"expected 4 measures, got {len(measures)}"
    bar_ticks = 4 * ps.DIV
    for m in measures:
        by_voice = {}
        for note in m.findall("note"):
            if note.find("chord") is not None:
                continue
            v = note.findtext("voice")
            dur = int(note.findtext("duration"))
            by_voice[v] = by_voice.get(v, 0) + dur
        for v, tot in by_voice.items():
            assert tot == bar_ticks, f"Measure {m.get('number')} voice {v}: sum={tot}, expected {bar_ticks}"
    print(f"  [OK] engrave + MusicXML sums: {sc.summary}")
    return sc


def test_overrides_key_and_time():
    data = _make_chopin_like_data()
    sc = ps.engrave(data, title="Override Test", opts={"time_sig": "3/4", "key_sig": "D minor"})
    assert sc.summary["time"] == "3/4", sc.summary
    assert sc.summary["key"] == "D minor", sc.summary
    root = ET.fromstring(sc.musicxml)
    assert root.findtext(".//attributes/key/fifths") == "-1"
    assert root.findtext(".//attributes/time/beats") == "3"
    print(f"  [OK] key/time overrides: {sc.summary['key']}, {sc.summary['time']}")


def test_musescore_roundtrip(sc):
    if not srv.musescore_cli_available():
        print("  [SKIP] MuseScore CLI not installed")
        return
    mscz = srv.mscz_via_musescore(sc.musicxml, "test_pianoscore")
    assert mscz and len(mscz) > 1000, "MuseScore CLI failed to convert MusicXML -> MSCZ"
    print(f"  [OK] MuseScore 4 CLI MusicXML -> MSCZ ({len(mscz)} bytes)")


def test_compound_meter_detection():
    beats = [i * 0.75 for i in range(20)]
    downbeats = [i * 1.5 for i in range(10)]
    notes = []
    for b in range(12):
        t = b * 0.75
        notes += [[t, t + 0.24, 60, 80], [t + 0.25, t + 0.49, 64, 78], [t + 0.50, t + 0.74, 67, 82]]
        notes += [[t, t + 0.73, 48, 75]]
    sc = ps.engrave({"notes": notes, "beats": beats, "downbeats": downbeats}, title="Compound 6/8")
    assert sc.summary["time"] == "6/8", sc.summary
    root = ET.fromstring(sc.musicxml)
    assert root.findtext(".//attributes/time/beats") == "6"
    assert root.findtext(".//attributes/time/beat-type") == "8"
    print(f"  [OK] compound 6/8 auto-detection: {sc.summary}")


def test_pm2s_hand_override():
    data = _make_chopin_like_data()
    # Explicitly assign a hand-crossing pattern via PM2S hands array;
    # biomechanical optimizer should keep playable PM2S hands while fixing impossible crossings
    hands = [0 if n[2] >= 60 else 1 for n in data["notes"]]
    data_pm = dict(data, hands=hands, pm2sKeys=[[0.0, "C"]])
    sc = ps.engrave(data_pm, title="PM2S Hand Split")
    assert sc.summary["handSplit"] == "PM2S+biomech", sc.summary
    assert sc.summary["rightHand"] > 0 and sc.summary["leftHand"] > 0, sc.summary
    print(f"  [OK] PM2S+biomech hand-split path: RH={sc.summary['rightHand']} LH={sc.summary['leftHand']}")


def test_biomech_playability_8va_and_clefs():
    beats = [i * 0.5 for i in range(16)]
    downbeats = [i * 2.0 for i in range(4)]
    # Bar 1: impossible PM2S assignment (LH=[56, 78], RH=[59, 68]) + 6-note single-hand cluster
    # Bar 2: high RH run (>= D6) triggering 8va + high LH bar (>= D4) triggering LH treble clef
    # Bar 3: very low LH run (<= G1) triggering 8vb + back to bass clef
    notes = [
        [0.0, 0.9, 56, 75], [0.0, 0.9, 59, 72], [0.0, 0.9, 68, 78], [0.0, 0.9, 78, 82],
        # 6 simultaneous notes in RH while LH is also full (5 notes) -> forces >5-finger pruning!
        [1.0, 1.9, 36, 80], [1.0, 1.9, 40, 75], [1.0, 1.9, 43, 75], [1.0, 1.9, 47, 72], [1.0, 1.9, 48, 78],
        [1.0, 1.9, 60, 80], [1.0, 1.9, 62, 45], [1.0, 1.9, 64, 75],
        [1.0, 1.9, 67, 78], [1.0, 1.9, 69, 48], [1.0, 1.9, 72, 85],
        # Bar 2: high RH eighth+quarter run (8va + beams) + high LH (treble clef)
        [2.0, 2.24, 88, 80], [2.25, 2.48, 90, 80], [2.5, 2.98, 92, 82], [3.0, 3.48, 90, 80], [3.5, 3.98, 88, 78],
        [2.0, 3.98, 64, 70], [2.0, 3.98, 67, 70],
        # Bar 3: very low LH (8vb)
        [4.0, 4.48, 31, 78], [4.5, 4.98, 29, 78], [5.0, 5.48, 28, 80], [5.5, 5.98, 31, 76],
        [4.0, 5.98, 64, 72],
    ]
    hands = [1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0]
    sc = ps.engrave({"notes": notes, "hands": hands, "beats": beats, "downbeats": downbeats}, title="Biomech 8va")
    root = ET.fromstring(sc.musicxml)
    assert root.find(".//octave-shift[@type='down']") is not None, "missing 8va"
    assert root.find(".//octave-shift[@type='up']") is not None, "missing 8vb"
    assert root.find(".//beam") is not None, "missing explicit beams"
    assert sc.summary["prunedImpossible"] >= 1, sc.summary
    assert sc.summary["lhClefChanges"] >= 1, sc.summary
    print(f"  [OK] biomech + 8va/8vb + LH clef + beams: {sc.summary}")


def test_smooth_tempo_and_pedal_retriggers():
    # 6 bars of 3/4: bars 1-3 at 120 BPM (0.5s/beat), bar 4 ritardando (0.62s/beat), bars 5-6 at 100 BPM (0.60s/beat)
    ibis = [0.50] * 9 + [0.62] * 3 + [0.60] * 6
    beats = [0.0]
    for d in ibis:
        beats.append(beats[-1] + d)
    downbeats = [beats[i] for i in range(0, len(beats), 3)]
    notes = []
    pedals = []
    for bi in range(6):
        t0, t1, t2 = beats[bi * 3], beats[bi * 3 + 1], beats[bi * 3 + 2]
        t3 = beats[bi * 3 + 3]
        pedals.append([t0 + 0.02, t3 - 0.05])
        # Beat 1: F1+F2 bass + high RH melody
        notes.append([t0, t1, 29, 74])
        notes.append([t0, t1, 41, 76])
        notes.append([t0, t2, 75, 80])
        # Beat 2: LH chord [G3, C4] + phantom pedal bass re-trigger F1 (29) + F2 (41)
        notes.append([t1, t2, 29, 62])
        notes.append([t1, t2, 41, 64])
        notes.append([t1, t2, 55, 68])
        notes.append([t1, t2, 60, 70])
        # Beat 3: clean LH chord [G3, C4]
        notes.append([t2, t3 - 0.02, 55, 68])
        notes.append([t2, t3 - 0.02, 60, 70])
    sc = ps.engrave({"notes": notes, "pedals": pedals, "beats": beats, "downbeats": downbeats}, title="Smooth Tempo")
    root = ET.fromstring(sc.musicxml)
    sounds = [float(el.attrib["tempo"]) for el in root.findall(".//sound") if "tempo" in el.attrib]
    words = [el.text for el in root.findall(".//words") if el.text]
    assert len(sounds) >= 3, f"expected smooth tempo ramp, got {sounds}"
    # Smoothed tempo curve must soften the raw 23 BPM step (120 -> 96.8) cleanly
    diffs = [abs(sounds[i + 1] - sounds[i]) for i in range(len(sounds) - 1)]
    assert max(diffs) <= 16.0, f"tempo transition too abrupt: {sounds}"
    assert "rit." in words, f"expected rit. marking, got {words}"
    assert sc.summary["prunedImpossible"] >= 6, f"expected pedal bass retriggers pruned: {sc.summary}"
    print(f"  [OK] smooth tempo + rit. + pedal bass retrigger cleanup: sounds={sounds}, pruned={sc.summary['prunedImpossible']}")


if __name__ == "__main__":
    sc = test_engrave_and_xml_measure_sums()
    test_overrides_key_and_time()
    test_compound_meter_detection()
    test_pm2s_hand_override()
    test_biomech_playability_8va_and_clefs()
    test_smooth_tempo_and_pedal_retriggers()
    test_musescore_roundtrip(sc)
    print("ALL PIANOSCORE TESTS PASSED")
