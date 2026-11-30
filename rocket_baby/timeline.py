"""Shared timeline for "Rocket Baby" — an original 16-second looping nursery rhyme Short.

120 BPM, 4/4. One bar = 2 s, one beat = 0.5 s. 8 bars = 16 s, then it loops.
"""

BPM = 120
BEAT = 60.0 / BPM          # 0.5 s
BAR = 4 * BEAT             # 2.0 s
N_BARS = 8
DURATION = N_BARS * BAR    # 16 s
FPS = 30
W, H = 1080, 1920

# Melody written in C major, transposed into G major for the voice range.
TRANSPOSE = -5

# (bar, beat-in-bar, word, midi note in C, length in beats)
LYRICS = [
    # Bar 0 — hook: countdown + blast off
    (0, 0.0, "Three!", 67, 0.5),
    (0, 1.0, "Two!", 64, 0.5),
    (0, 2.0, "One!", 60, 0.5),
    (0, 3.0, "Blast", 72, 0.5),
    (0, 3.5, "off!", 72, 0.5),
    # Bar 1
    (1, 0.0, "Zoom", 64, 0.5),
    (1, 0.5, "zoom", 67, 0.5),
    (1, 1.0, "zoom,", 72, 1.0),
    (1, 2.0, "to", 69, 0.5),
    (1, 2.5, "the", 67, 0.5),
    (1, 3.0, "moon!", 64, 1.0),
    # Bar 2
    (2, 0.0, "Up,", 60, 0.5),
    (2, 0.5, "up,", 64, 0.5),
    (2, 1.0, "up,", 67, 1.0),
    (2, 2.0, "rocket", 69, 1.0),
    (2, 3.0, "baby!", 67, 1.0),
    # Bar 3
    (3, 0.0, "Twinkle", 72, 1.0),
    (3, 1.0, "stars,", 67, 1.0),
    (3, 2.0, "hello", 69, 1.0),
    (3, 3.0, "Mars!", 67, 1.0),
    # Bar 4
    (4, 0.0, "Boop", 65, 0.5),
    (4, 0.5, "the", 65, 0.5),
    (4, 1.0, "moon!", 69, 1.0),
    (4, 2.0, "Boop!", 72, 0.5),
    (4, 2.5, "Boop!", 72, 0.5),
    (4, 3.0, "Boop!", 72, 1.0),
    # Bar 5
    (5, 0.0, "Spin", 67, 0.5),
    (5, 0.5, "around", 64, 1.5),
    (5, 2.0, "and", 60, 0.5),
    (5, 2.5, "loop", 64, 0.5),
    (5, 3.0, "de", 65, 0.5),
    (5, 3.5, "loop!", 67, 0.5),
    # Bar 6
    (6, 0.0, "Bumpy,", 67, 1.0),
    (6, 1.0, "bumpy,", 67, 1.0),
    (6, 2.0, "coming", 62, 1.0),
    (6, 3.0, "down!", 60, 1.0),
    # Bar 7
    (7, 0.0, "BOING!", 72, 1.0),
    (7, 1.0, "Back", 67, 0.5),
    (7, 1.5, "home", 69, 0.5),
    (7, 2.0, "on", 67, 0.5),
    (7, 2.5, "the", 64, 0.5),
    (7, 3.0, "ground!", 60, 1.0),
]

# Two chords per bar (C-major names; transposed at synthesis time).
CHORDS = [
    ("C", "C"), ("C", "F"), ("C", "G"), ("F", "C"),
    ("F", "C"), ("C", "G"), ("C", "G"), ("G", "C"),
]


def word_time(bar, beat):
    return bar * BAR + beat * BEAT


def words_with_times():
    out = []
    for bar, beat, word, note, length in LYRICS:
        t0 = word_time(bar, beat)
        out.append(dict(bar=bar, t0=t0, t1=t0 + length * BEAT, word=word,
                        note=note + TRANSPOSE, beats=length))
    return out
