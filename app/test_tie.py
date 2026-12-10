import re
import xml.etree.ElementTree as ET
from fractions import Fraction as F

import inscript_convert as ic

score = {
    "end": {"at": {"den": 1, "num": 3}},
    "metres": [{"at": {"time": {"den": 1, "num": 0}}, "id": "x1", "scope": {"kind": "score"},
                "time": {"fractions": [{"beats": 4, "beatType": 4}], "symbol": "normal"}}],
    "keys": [{"at": {"at": {"time": {"den": 1, "num": 0}}}, "fifths": 0, "id": "x2",
              "scope": {"kind": "part", "part": "p1"}}],
    "tempos": [{"at": {"at": {"time": {"den": 1, "num": 0}}}, "id": "x3", "quarterBpm": 120.0,
                "scope": {"kind": "score"}}],
    "automation": [],
    "marks": [],
    "parts": [{"id": "p1", "instruments": [{"id": "i1", "midi": {"channel": 1, "program": 1},
                                            "sound": "keyboard.piano"}],
               "staves": [
                   {"clefs": [{"at": {"at": {"time": {"den": 1, "num": 0}}, "edge": "entry",
                                      "on": "site-edge"}, "clef": "treble", "id": "c1"}],
                    "content": [], "id": "s1", "lines": [], "presentation": {},
                    "voices": [{"id": "v1", "number": 1,
                                "presence": [{"clock": {"kind": "flow"}, "start": {"den": 1, "num": 0},
                                              "end": {"den": 1, "num": 3}}],
                                "notes": [
                                    {"at": {"clock": {"kind": "flow"}, "offset": {"den": 4, "num": 3}},
                                     "duration": {"den": 2, "num": 1}, "id": "n1",
                                     "pitch": {"alter": 0, "octave": 4, "step": "C"}},
                                ]}]}],
               }],
}

m = ic.build_from_score(score, title="TieTest")
xml = ic.model_to_musicxml(m)
ET.fromstring(xml)
ties = re.findall(r'<tie type="(\w+)"/>', xml)
tied = re.findall(r'<tied type="(\w+)"/>', xml)
assert ties == ["start", "stop"], f"unexpected <tie>: {ties}"
assert tied == ["start", "stop"], f"unexpected <tied>: {tied}"
assert "<work-title>TieTest</work-title>" in xml
assert "<forward>" not in xml
print("musicxml ties:", ties, "tied:", tied, "| xml well-formed OK")

mscx = ic.model_to_mscx(m)
ET.fromstring(mscx)
spanners = re.findall(r'<Spanner type="Tie">\s*(?:<Tie/>\s*)?<(next|prev)>\s*<location[^>]*fractions="([^"]+)"', mscx)
assert spanners == [("next", "1/4"), ("prev", "-1/4")], f"unexpected spanners: {spanners}"
assert "<voice>" in mscx and "<Segment>" not in mscx
print("mscx spanners:", spanners, "| mscx well-formed OK")

# Test in-bar split duration (5/8 = half + eighth) + grand staff + wrap_mscz container
score2 = {
    "end": {"at": {"den": 1, "num": 1}},
    "metres": [{"at": {"time": {"den": 1, "num": 0}}, "id": "x1", "scope": {"kind": "score"},
                "time": {"fractions": [{"beats": 4, "beatType": 4}], "symbol": "normal"}}],
    "keys": [{"at": {"at": {"time": {"den": 1, "num": 0}}}, "fifths": 0, "id": "x2",
              "scope": {"kind": "part", "part": "p1"}}],
    "tempos": [{"at": {"at": {"time": {"den": 1, "num": 0}}}, "id": "x3", "quarterBpm": 120.0,
                "scope": {"kind": "score"}}],
    "automation": [],
    "marks": [],
    "parts": [{"id": "p1", "instruments": [{"id": "i1", "midi": {"channel": 1, "program": 1},
                                            "sound": "keyboard.piano"}],
               "staves": [
                   {"clefs": [], "content": [], "id": "s1", "lines": [], "presentation": {},
                    "voices": [{"id": "v1", "number": 1, "presence": [],
                                "notes": [{"at": {"clock": {"kind": "flow"}, "offset": {"den": 1, "num": 0}},
                                           "duration": {"den": 8, "num": 5}, "id": "n1",
                                           "pitch": {"alter": 0, "octave": 4, "step": "E"}}]}]},
                   {"clefs": [], "content": [], "id": "s2", "lines": [], "presentation": {},
                    "voices": [{"id": "v2", "number": 1, "presence": [],
                                "notes": [{"at": {"clock": {"kind": "flow"}, "offset": {"den": 1, "num": 0}},
                                           "duration": {"den": 1, "num": 1}, "id": "n2",
                                           "pitch": {"alter": 0, "octave": 3, "step": "C"}}]}]},
               ]}],
}
m2 = ic.build_from_score(score2, title="SplitTest")
xml2 = ic.model_to_musicxml(m2)
ET.fromstring(xml2)
assert "<forward>" not in xml2, "stray <forward> in in-bar split!"
assert xml2.count('<tied type="start"/>') == 1 and xml2.count('<tied type="stop"/>') == 1
assert xml2.count("<clef ") == 2
mscx2 = ic.model_to_mscx(m2)
ET.fromstring(mscx2)
assert '<Staff id="1">' in mscx2 and '<Staff id="2">' in mscx2
import zipfile, io
zbytes = ic.wrap_mscz(mscx2, inner_name="My_Song")
with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
    cxml = zf.read("META-INF/container.xml").decode("utf-8")
    assert 'full-path="My_Song.mscx"' in cxml
    assert "My_Song.mscx" in zf.namelist()
print("in-bar split + grand staff + wrap_mscz OK")

durs = re.findall(r"<duration>(\d+)</duration>", xml)
print("durations:", durs, "| divisions:", re.search(r"<divisions>(\d+)</divisions>", xml).group(1))

# Test ornaments (trill, turn, mordent), articulations, arpeggio, fermata, tremolo,
# slur, glissando, hairpin, pedal, octave-line, direction-text, grace note,
# explicit accidental, and mid-piece clef change.
score3 = {
    "end": {"at": {"den": 1, "num": 2}},
    "metres": [{"at": {"time": {"den": 1, "num": 0}}, "id": "m1", "scope": {"kind": "score"},
                "time": {"fractions": [{"beats": 4, "beatType": 4}], "symbol": "normal"}}],
    "keys": [{"at": {"at": {"time": {"den": 1, "num": 0}}}, "fifths": 5, "id": "k1",
              "scope": {"kind": "part", "part": "p1"}}],
    "tempos": [{"at": {"at": {"time": {"den": 1, "num": 0}}}, "id": "t1", "quarterBpm": 120.0,
                "scope": {"kind": "score"}}],
    "automation": [],
    "marks": [
        {"id": "o1", "kind": "ornament", "ornament": "trill", "seq": 1,
         "where": {"ids": ["n1"], "on": "notes"}},
        {"id": "o2", "kind": "articulation", "articulation": "staccato", "seq": 2,
         "where": {"ids": ["n2"], "on": "notes"}},
        {"id": "o3", "kind": "arpeggio", "form": "arpeggiated", "direction": "up", "seq": 3,
         "where": {"ids": ["n3", "n4"], "on": "notes"}},
        {"id": "o4", "kind": "fermata", "shape": "normal", "type": "upright", "seq": 4,
         "where": {"id": "n5", "on": "element"}},
        {"id": "o5", "kind": "tremolo", "strokes": 2, "seq": 5,
         "where": {"ids": ["n2"], "on": "notes"}},
        {"id": "o6", "kind": "slur", "seq": 6,
         "where": {"from": {"id": "n1", "on": "element"}, "to": {"id": "n2", "on": "element"}}},
        {"id": "o7", "kind": "glissando", "lineType": "wavy", "seq": 7,
         "where": {"from": {"id": "n2", "on": "element"}, "to": {"id": "n3", "on": "element"}}},
        {"id": "o8", "kind": "hairpin", "direction": "crescendo", "seq": 8,
         "where": {"from": {"at": {"time": {"den": 1, "num": 0}}, "on": "time", "staff": "s1"},
                   "to": {"at": {"time": {"den": 1, "num": 1}}, "on": "time"}}},
        {"id": "o9", "kind": "pedal", "seq": 9,
         "where": {"from": {"at": {"time": {"den": 1, "num": 0}}, "on": "time", "staff": "s2"},
                   "to": {"at": {"time": {"den": 1, "num": 1}}, "on": "time"}}},
        {"id": "o10", "kind": "octave-line", "soundingShift": 12, "seq": 10,
         "where": {"from": {"at": {"time": {"den": 1, "num": 1}}, "on": "time", "staff": "s1"},
                   "to": {"at": {"time": {"den": 1, "num": 2}}, "on": "time"}}},
        {"id": "o11", "kind": "direction-text", "text": "espressivo", "seq": 11,
         "where": {"at": {"time": {"den": 1, "num": 0}}, "on": "time", "staff": "s1"}},
    ],
    "parts": [{"id": "p1", "instruments": [{"id": "i1", "sound": "keyboard.piano"}],
               "staves": [
                   {"id": "s1", "clefs": [{"at": {"at": {"time": {"den": 1, "num": 0}}}, "clef": "treble"}],
                    "voices": [{"id": "v1", "number": 1, "notes": [
                        {"id": "ng", "slash": True,
                         "at": {"clock": {"kind": "grace", "part": "p1", "at": {"time": {"den": 1, "num": 0}}},
                                "offset": {"den": 1, "num": 0}},
                         "duration": {"den": 8, "num": 1}, "pitch": {"step": "A", "alter": 1, "octave": 5}},
                        {"id": "n1", "accidental": "show",
                         "at": {"clock": {"kind": "flow"}, "offset": {"den": 1, "num": 0}},
                         "duration": {"den": 4, "num": 1}, "pitch": {"step": "G", "alter": 1, "octave": 5}},
                        {"id": "n2",
                         "at": {"clock": {"kind": "flow"}, "offset": {"den": 4, "num": 1}},
                         "duration": {"den": 4, "num": 1}, "pitch": {"step": "F", "alter": 2, "octave": 5}},
                        {"id": "n3",
                         "at": {"clock": {"kind": "flow"}, "offset": {"den": 2, "num": 1}},
                         "duration": {"den": 2, "num": 1}, "pitch": {"step": "G", "alter": 1, "octave": 4}},
                        {"id": "n4",
                         "at": {"clock": {"kind": "flow"}, "offset": {"den": 2, "num": 1}},
                         "duration": {"den": 2, "num": 1}, "pitch": {"step": "B", "alter": 0, "octave": 4}},
                        {"id": "n5",
                         "at": {"clock": {"kind": "flow"}, "offset": {"den": 1, "num": 1}},
                         "duration": {"den": 1, "num": 1}, "pitch": {"step": "D", "alter": 1, "octave": 5}},
                    ]}]},
                   {"id": "s2", "clefs": [
                       {"at": {"at": {"time": {"den": 1, "num": 0}}}, "clef": "bass"},
                       {"at": {"at": {"time": {"den": 1, "num": 1}}}, "clef": "treble"},
                    ],
                    "voices": [{"id": "v2", "number": 1, "notes": [
                        {"id": "b1", "at": {"clock": {"kind": "flow"}, "offset": {"den": 1, "num": 0}},
                         "duration": {"den": 1, "num": 1}, "pitch": {"step": "G", "alter": 1, "octave": 2}},
                        {"id": "b2", "at": {"clock": {"kind": "flow"}, "offset": {"den": 1, "num": 1}},
                         "duration": {"den": 1, "num": 1}, "pitch": {"step": "G", "alter": 1, "octave": 4}},
                    ]}]},
               ]}],
}
m3 = ic.build_from_score(score3, title="MarksTest")
xml3 = ic.model_to_musicxml(m3)
ET.fromstring(xml3)
for expected in [
    "<grace slash=\"yes\"/>",
    "<accidental>sharp</accidental>",
    "<accidental>double-sharp</accidental>",
    "<ornaments><trill-mark/></ornaments>",
    "<articulations><staccato/></articulations>",
    "<tremolo type=\"single\">2</tremolo>",
    '<arpeggiate direction="up"/>',
    "<fermata type=\"upright\"/>",
    '<slur type="start" number="1"/>',
    '<slur type="stop" number="1"/>',
    '<glissando line-type="wavy" type="start" number="1"/>',
    '<glissando type="stop" number="1"/>',
    '<wedge type="crescendo"/>',
    '<wedge type="stop"/>',
    '<pedal type="start" line="yes"/>',
    '<pedal type="stop" line="yes"/>',
    '<octave-shift type="down" size="8"/>',
    '<octave-shift type="stop"/>',
    "<words>espressivo</words>",
]:
    assert expected in xml3, f"missing in MusicXML: {expected}"
# Verify mid-piece clef change on staff 2 in bar 2
clef2_count = xml3.count('<clef number="2">')
assert clef2_count == 2, f"expected 2 clefs for staff 2, got {clef2_count}"

mscx3 = ic.model_to_mscx(m3)
ET.fromstring(mscx3)
for expected in [
    "<acciaccatura/>",
    "<subtype>ornamentTrill</subtype>",
    "<subtype>articStaccatoAbove</subtype>",
    "<Tremolo>",
    "<Arpeggio>",
    "<Fermata>",
    "<Clef>",
]:
    assert expected in mscx3, f"missing in MSCX: {expected}"
print("ornaments, articulations, arpeggio, fermata, tremolo, slur, glissando, hairpin, pedal, 8va, grace, accidentals, clefs OK")
