#!/usr/bin/env python3
"""Regression & verification tests for dynamic chunk planning, seamless MIDI
stitching (drift alignment + cross-seam sustains + dedup), and ScoreModel
stitching -> MusicXML / MSCX."""

from fractions import Fraction as F
import os
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import inscript_convert as ic
import stitch
import transcribe_job as tj


def test_plan_segments():
    # Short song fits in 1 chunk
    s1 = stitch.plan_segments(20, 30)
    assert len(s1) == 1 and s1[0]["start"] == 0.0 and s1[0]["end"] == 20.0, s1

    # 4-minute song on Free tier (30s cap)
    s_free = stitch.plan_segments(240, 30)
    assert len(s_free) >= 9, s_free
    for seg in s_free:
        assert seg["end"] - seg["start"] <= 28.6, f"Exceeded safe cap: {seg}"
    for i in range(len(s_free) - 1):
        ov = s_free[i]["end"] - s_free[i + 1]["start"]
        assert 2.0 <= ov <= 4.1, f"Bad overlap: {ov}"
    assert s_free[0]["start"] == 0.0 and s_free[-1]["end"] == 240.0

    # 4-minute song on Pro tier (120s cap) -> 3 balanced segments (~83s each, 4s overlap)
    s_pro = stitch.plan_segments(240, 120)
    assert len(s_pro) == 3, s_pro
    durs = [seg["end"] - seg["start"] for seg in s_pro]
    assert max(durs) - min(durs) < 1.5, f"Segments not balanced: {durs}"
    assert s_pro[-1]["end"] == 240.0
    print(f"  [OK] plan_segments: free={len(s_free)} segs, pro={len(s_pro)} segs ({[round(d,1) for d in durs]})")


def test_midi_stitch_alignment_and_sustain():
    # Ground truth: 60-second melody with a sustained note crossing the ~28s seam
    gt_notes = []
    # 0..60s: quarter-note scale at 120 BPM (0.5s each), plus a long C4 note held from 27.5s to 29.5s
    for k in range(120):
        t = k * 0.5
        pitch = 60 + (k % 12)
        if 27.4 <= t <= 29.1:
            continue
        gt_notes.append({"onset": t, "offset": t + 0.42, "pitch": pitch, "vel": 84, "channel": 0, "program": 0})
    # Long sustained chord across the seam (27.5s -> 29.5s)
    gt_notes.append({"onset": 27.5, "offset": 29.5, "pitch": 60, "vel": 90, "channel": 0, "program": 0})
    gt_notes.append({"onset": 27.5, "offset": 29.5, "pitch": 64, "vel": 88, "channel": 0, "program": 0})
    gt_notes.sort(key=lambda n: (n["onset"], n["pitch"]))

    # Slice into 2 overlapping chunks: [0, 30] and [26, 60]
    # Introduce a deliberate +115ms audio crop drift into chunk 1!
    drift = 0.115

    def slice_notes(t0, t1, extra_shift=0.0):
        out = []
        for n in gt_notes:
            if n["offset"] <= t0 or n["onset"] >= t1:
                continue
            on = max(0.0, n["onset"] - t0 - extra_shift)
            off = min(t1 - t0, n["offset"] - t0 - extra_shift)
            if off - on > 0.05:
                out.append({**n, "onset": on, "offset": off})
        return out

    m0 = stitch.write_midi_events(slice_notes(0.0, 30.0))
    m1 = stitch.write_midi_events(slice_notes(26.0, 60.0, extra_shift=drift))

    merged_bytes, seams = stitch.stitch_midis([
        {"midi": m0, "crop_start": 0.0, "crop_end": 30.0},
        {"midi": m1, "crop_start": 26.0, "crop_end": 60.0},
    ])
    assert merged_bytes and merged_bytes.startswith(b"MThd")
    assert len(seams) == 1
    # Alignment should recover the +115ms drift within 15ms!
    corr_ms = seams[0]["correction_ms"]
    assert abs(corr_ms - 115.0) < 15.0, f"Drift alignment missed: got {corr_ms}ms (expected ~115ms)"

    parsed = stitch.parse_midi_events(merged_bytes)
    # Check sustained C4 & E4 at 27.5s -> 29.5s are NOT duplicated and NOT cut short
    c4_seam = [n for n in parsed["notes"] if n["pitch"] == 60 and 27.0 <= n["onset"] <= 29.6]
    assert len(c4_seam) == 1, f"Expected 1 continuous C4 across seam, got {c4_seam}"
    assert c4_seam[0]["offset"] >= 29.3, f"C4 was cut short at seam: {c4_seam[0]}"
    assert abs(parsed["duration"] - 60.0) < 0.5, f"Total duration wrong: {parsed['duration']}"
    print(f"  [OK] stitch_midis: recovered {corr_ms:.1f}ms drift (true 115.0ms), seam note dur={c4_seam[0]['offset']-c4_seam[0]['onset']:.2f}s, total={parsed['duration']:.1f}s")


def test_model_stitch_and_xml():
    def make_model(n_bars, start_pitch=60):
        m = ic.ScoreModel()
        m.title = "Part"
        m.metres = [(F(0), 4, 4)]
        m.keys = [(F(0), 0)]
        m.tempos = [(F(0), 120.0)]
        m.staff_clefs = {0: [(F(0), "treble")]}
        m.end = F(n_bars)
        vb = ic.VoiceBuf(1, 0)
        steps = ["C", "D", "E", "F", "G", "A", "B"]
        for bar in range(n_bars):
            for beat in range(4):
                onset = F(bar) + F(beat, 4)
                st = steps[(bar * 4 + beat + start_pitch) % 7]
                vb.add_note(ic.Note(onset, F(1, 4), st, 0, 4, vel=80))
        vb.build_chords()
        m.voices = [vb]
        return m

    # Two 8-bar (16s at 120 BPM) models with 4s (2-bar) overlap -> stitched should be 14 bars (28s)
    m0 = make_model(8, 0)
    m1 = make_model(8, 6)
    merged = stitch.stitch_models([
        {"model": m0, "crop_start": 0.0, "crop_end": 16.0},
        {"model": m1, "crop_start": 12.0, "crop_end": 28.0},
    ], title="Full Stitched Song")

    assert merged is not None
    assert merged.end == F(14), f"Expected 14 bars, got {merged.end}"
    xml_str = ic.model_to_musicxml(merged)
    root_xml = ET.fromstring(xml_str)  # must be valid XML
    n_pitches = len(root_xml.findall(".//pitch"))
    assert n_pitches == 56, f"Expected 56 stitched MusicXML notes, got {n_pitches}"
    mscx_str = ic.model_to_mscx(merged)
    root_mscx = ET.fromstring(mscx_str)
    n_mscx_notes = len(root_mscx.findall(".//Note"))
    assert n_mscx_notes == 56, f"Expected 56 stitched MSCX notes, got {n_mscx_notes}"
    print(f"  [OK] stitch_models: 8+8 bars (2-bar overlap) -> {merged.end} bars, {n_pitches} MusicXML notes, {n_mscx_notes} MSCX notes")


def test_link_detection():
    assert tj.detect_link("https://www.youtube.com/watch?v=dQw4w9WgXcQ")["kind"] == "youtube"
    assert tj.detect_link("https://youtu.be/dQw4w9WgXcQ")["video_id"] == "dQw4w9WgXcQ"
    assert tj.detect_link("https://music.youtube.com/watch?v=dQw4w9WgXcQ")["kind"] == "youtube"
    assert tj.detect_link("https://www.songscription.ai/scores/24498528-199d-403c-8932-1f05daf141d4")["kind"] == "songscription"
    assert tj.detect_link("https://www.tiktok.com/@user/video/12345")["kind"] == "tiktok"
    assert tj.detect_link("https://www.instagram.com/reel/abc123/")["kind"] == "instagram"
    print("  [OK] detect_link: YouTube, Shorts/Music, Instagram, TikTok, Songscription")


if __name__ == "__main__":
    test_plan_segments()
    test_midi_stitch_alignment_and_sustain()
    test_model_stitch_and_xml()
    test_link_detection()
    print("ALL STITCH TESTS PASSED")
