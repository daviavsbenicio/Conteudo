"""Synthesizes the full soundtrack for "Rocket Baby": sung vocals (Kokoro TTS pitched onto the
melody with rubberband), bouncy kids-band backing (drums, bass, ukulele, glockenspiel) and
cartoon sound effects. Writes mix.wav plus mouth.json (per-video-frame vocal envelope).

Usage: python audio.py <assets_dir> <out_dir>
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

from timeline import (BAR, BEAT, CHORDS, DURATION, FPS, TRANSPOSE, words_with_times)

SR = 44100
TAIL = 3.0                       # extra seconds rendered, then wrapped onto the start (seamless loop)
N = int((DURATION + TAIL) * SR)
rng = np.random.default_rng(7)


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def t_axis(dur):
    return np.arange(int(dur * SR)) / SR


def add(buf, t, sig, gain=1.0):
    i = int(round(t * SR))
    if i < 0:
        sig = sig[-i:]
        i = 0
    j = min(len(buf), i + len(sig))
    if j > i:
        buf[i:j] += gain * sig[: j - i]


def env_ad(n, a=0.003, d=0.3):
    t = np.arange(n) / SR
    e = np.exp(-t / d)
    na = max(1, int(a * SR))
    e[:na] *= np.linspace(0, 1, na)
    return e


def lowpass(x, cutoff):
    """One-pole lowpass (cheap, smooth)."""
    a = np.exp(-2 * np.pi * cutoff / SR)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc = (1 - a) * x[i] + a * acc
        y[i] = acc
    return y


def fft_filter(x, lo=None, hi=None):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    m = np.ones_like(f)
    if lo:
        m *= 1 / (1 + (lo / np.maximum(f, 1e-3)) ** 4)
    if hi:
        m *= 1 / (1 + (f / hi) ** 4)
    return np.fft.irfft(X * m, len(x))


# ----------------------------------------------------------------------------- instruments
CHORD_NOTES = {"C": [0, 4, 7], "F": [5, 9, 12], "G": [7, 11, 14]}


def bell(freq, dur=1.2, vel=1.0):
    t = t_axis(dur)
    out = np.zeros_like(t)
    for ratio, amp, dec in [(1, 1, 0.9), (2.76, 0.45, 0.35), (5.4, 0.22, 0.15), (8.93, 0.1, 0.07)]:
        out += amp * np.sin(2 * np.pi * freq * ratio * t) * np.exp(-t / dec)
    out *= env_ad(len(t), 0.002, 10)
    return vel * out


def pluck(freq, dur=1.0, bright=0.5):
    """Karplus-Strong ukulele-ish pluck."""
    n = int(dur * SR)
    p = max(2, int(SR / freq))
    buf = rng.uniform(-1, 1, p)
    buf = lowpass(buf, 2000 + 6000 * bright)
    out = np.empty(n)
    for i in range(n):
        v = buf[i % p]
        out[i] = v
        buf[i % p] = 0.996 * 0.5 * (v + buf[(i + 1) % p])
    return out * env_ad(n, 0.001, 0.5)


def bass_note(freq, dur=0.45):
    t = t_axis(dur)
    s = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t)
    s = np.tanh(1.6 * s) * env_ad(len(t), 0.004, 0.25)
    s[-200:] *= np.linspace(1, 0, 200)
    return s


def kick():
    t = t_axis(0.35)
    f = 50 + 120 * np.exp(-t / 0.03)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t / 0.12)


def clap():
    t = t_axis(0.25)
    n = fft_filter(rng.uniform(-1, 1, len(t)), lo=900, hi=6000)
    e = np.exp(-t / 0.06)
    for off in (0.0, 0.011, 0.022):
        k = int(off * SR)
        e[k:k + 80] += 0.6
    body = 0.3 * np.sin(2 * np.pi * 220 * t) * np.exp(-t / 0.03)
    return (n * e + body) * 0.7


def shaker():
    t = t_axis(0.07)
    return fft_filter(rng.uniform(-1, 1, len(t)), lo=6000) * np.exp(-t / 0.018) * 0.5


def crash():
    t = t_axis(1.8)
    return fft_filter(rng.uniform(-1, 1, len(t)), lo=4000) * np.exp(-t / 0.5) * 0.6


# ----------------------------------------------------------------------------- sound effects
def sweep(f0, f1, dur, shape="exp", wave="sin", vib=0.0):
    t = t_axis(dur)
    if shape == "exp":
        f = f0 * (f1 / f0) ** (t / dur)
    else:
        f = f0 + (f1 - f0) * (t / dur)
    if vib:
        f = f * (1 + vib * np.sin(2 * np.pi * 18 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) if wave == "sin" else np.sign(np.sin(ph)) * 0.5
    return s


def bloop(up=True):
    d = 0.16
    s = sweep(300, 900, d) if up else sweep(900, 300, d)
    return s * env_ad(len(s), 0.002, 0.08)


def boop():
    s = sweep(620, 260, 0.18)
    return s * env_ad(len(s), 0.002, 0.09)


def pop():
    s = sweep(1400, 500, 0.05)
    return s * env_ad(len(s), 0.001, 0.02)


def whoosh(dur=0.5, f0=300, f1=3000):
    n = int(dur * SR)
    noise = rng.uniform(-1, 1, n)
    # band sweep by crossfading lowpassed copies
    lo = fft_filter(noise, lo=f0, hi=f0 * 4)
    hi = fft_filter(noise, lo=f1 / 3, hi=f1)
    x = np.linspace(0, 1, n)
    s = lo * (1 - x) + hi * x
    return s * np.sin(np.pi * x) ** 1.5


def slide_whistle(f0, f1, dur):
    s = sweep(f0, f1, dur, vib=0.015)
    e = np.ones_like(s)
    k = int(0.02 * SR)
    e[:k] = np.linspace(0, 1, k)
    e[-k:] = np.linspace(1, 0, k)
    return s * e * 0.5


def sparkle(dur=0.6, count=7, base=2000):
    out = np.zeros(int(dur * SR) + SR)
    for _ in range(count):
        f = base * 2 ** (rng.integers(0, 12) / 6)
        add(out, rng.uniform(0, dur), bell(f, 0.5, 0.25))
    return out


def boing(dur=0.7, f0=180):
    t = t_axis(dur)
    f = f0 * (1 + 0.6 * np.exp(-t / 0.15) * np.sin(2 * np.pi * 14 * t)) * (1.4 - 0.4 * t / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) + 0.35 * np.sin(2 * ph)
    return np.tanh(1.5 * s) * env_ad(len(t), 0.002, 0.3) * 0.7


def thud():
    t = t_axis(0.25)
    f = 70 + 80 * np.exp(-t / 0.02)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.08)
    return s + 0.3 * fft_filter(rng.uniform(-1, 1, len(t)), hi=800) * np.exp(-t / 0.03)


def poof():
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    s = fft_filter(rng.uniform(-1, 1, n), lo=200, hi=2500) * np.exp(-t / 0.12)
    return s * 0.8


def rumble(dur):
    n = int(dur * SR)
    b = np.cumsum(rng.uniform(-1, 1, n))
    b -= lowpass(b, 2)  # remove drift
    b = fft_filter(b, lo=30, hi=220)
    b /= np.abs(b).max() + 1e-9
    t = np.arange(n) / SR
    return b * (0.8 + 0.2 * np.sin(2 * np.pi * 7 * t))


# ----------------------------------------------------------------------------- vocals
def estimate_f0(x, sr):
    win = int(0.04 * sr)
    hop = win // 2
    f0s, ws = [], []
    lo, hi = int(sr / 450), int(sr / 110)
    for i in range(0, len(x) - win, hop):
        fr = x[i:i + win] * np.hanning(win)
        e = np.sqrt(np.mean(fr ** 2))
        if e < 0.02:
            continue
        ac = np.correlate(fr, fr, "full")[win - 1:]
        ac /= ac[0] + 1e-9
        k = lo + np.argmax(ac[lo:hi])
        if ac[k] > 0.45:
            f0s.append(sr / k)
            ws.append(e)
    if not f0s:
        return 210.0
    return float(np.median(f0s))


def trim(x, sr, th=0.015):
    env = np.convolve(np.abs(x), np.ones(int(0.01 * sr)) / int(0.01 * sr), "same")
    idx = np.where(env > th)[0]
    if len(idx) == 0:
        return x
    a = max(0, idx[0] - int(0.01 * sr))
    b = min(len(x), idx[-1] + int(0.03 * sr))
    return x[a:b]


def rubberband(x, sr, pitch, tempo, tmp):
    src = os.path.join(tmp, "in.wav")
    dst = os.path.join(tmp, "out.wav")
    sf.write(src, x, sr)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af",
                    f"rubberband=pitch={pitch:.5f}:tempo={tempo:.5f}:formant=shifted:pitchq=quality,"
                    f"aresample={SR}", dst], check=True)
    y, _ = sf.read(dst)
    return y


def make_vocals(assets):
    from kokoro_onnx import Kokoro
    k = Kokoro(os.path.join(assets, "kokoro.onnx"), os.path.join(assets, "voices.bin"))
    vox = np.zeros(N)
    tmp = tempfile.mkdtemp()
    cache = {}
    for w in words_with_times():
        text = w["word"]
        spoken = text.replace("BOING", "Boing")
        if spoken not in cache:
            s, sr = k.create(spoken, voice="af_heart", speed=1.15, lang="en-us")
            cache[spoken] = (trim(np.asarray(s, dtype=np.float64), sr), sr)
        s, sr = cache[spoken]
        f0 = estimate_f0(s, sr)
        target = midi_hz(w["note"])
        # sing a touch above the target for a bright, kid-like tone, clamp extreme shifts
        ratio = float(np.clip(target / f0, 0.8, 2.3))
        slot = (w["t1"] - w["t0"]) * 0.92
        cur = len(s) / sr
        tempo = max(1.0, cur / slot) if cur > slot else max(0.8, cur / slot)  # stretch long words, gently lengthen short
        y = rubberband(s, sr, ratio, tempo, tmp)
        y = y / (np.abs(y).max() + 1e-9)
        fade = int(0.015 * SR)
        y[-fade:] *= np.linspace(1, 0, fade)
        add(vox, w["t0"] - 0.02, y, 0.8)
    # light doubling for a sing-along chorus feel
    d = int(0.018 * SR)
    vox = vox + 0.35 * np.concatenate([np.zeros(d), vox[:-d]])
    return vox


# ----------------------------------------------------------------------------- arrangement
def make_music():
    drums = np.zeros(N)
    bass = np.zeros(N)
    uke = np.zeros(N)
    glock = np.zeros(N)
    root_shift = TRANSPOSE

    for bar in range(8):
        tb = bar * BAR
        if bar == 0:
            # countdown hits + riser into blast-off
            for b in range(3):
                add(drums, tb + b * BEAT, kick(), 0.9)
                add(drums, tb + b * BEAT, clap(), 0.35)
            for i in range(8):
                add(drums, tb + 3 * BEAT + i * BEAT / 8, kick(), 0.25 + 0.06 * i)
        else:
            for b in range(4):
                t = tb + b * BEAT
                if b in (0, 2):
                    add(drums, t, kick(), 0.9)
                else:
                    add(drums, t, clap(), 0.55)
                add(drums, t, shaker(), 0.5)
                add(drums, t + BEAT / 2, shaker(), 0.35)
        if bar == 7:
            add(drums, tb + 3 * BEAT + BEAT / 2, kick(), 0.5)

        for half, chord in enumerate(CHORDS[bar]):
            notes = [n + 60 + root_shift for n in CHORD_NOTES[chord]]
            root = CHORD_NOTES[chord][0] + 36 + root_shift
            for b in range(2):
                t = tb + (half * 2 + b) * BEAT
                if bar == 0 and t >= 3 * BEAT:
                    continue
                bnote = root if b == 0 else root + 7
                add(bass, t, bass_note(midi_hz(bnote)), 0.55)
                # ukulele: down strum on the beat, lighter up strum on the off-beat
                for i, n in enumerate(notes + [notes[0] + 12]):
                    add(uke, t + i * 0.012, pluck(midi_hz(n), 0.45, 0.6), 0.22)
                for i, n in enumerate(reversed(notes)):
                    add(uke, t + BEAT / 2 + i * 0.01, pluck(midi_hz(n + 12), 0.3, 0.8), 0.1)

    # glockenspiel doubles the vocal melody two octaves up
    for w in words_with_times():
        add(glock, w["t0"], bell(midi_hz(w["note"] + 24), 1.0, 0.35))
    return drums, bass, uke, glock


def make_sfx():
    fx = np.zeros(N)
    # countdown bloops + blast-off
    for i in range(3):
        add(fx, i * BEAT, bloop(True), 0.25)
    add(fx, 1.5, crash(), 0.55)
    add(fx, 1.45, whoosh(0.8, 200, 4000), 0.6)
    # rocket engine bed while flying
    r = rumble(12.6)
    e = np.ones_like(r)
    k = int(0.3 * SR)
    e[:k] = np.linspace(0, 1, k)
    e[-k:] = np.linspace(1, 0, k)
    add(fx, 1.5, r * e, 0.22)
    # zoom zoom zoom
    for t in (2.0, 2.25, 2.5):
        add(fx, t, whoosh(0.3, 500, 5000), 0.35)
    # up up up
    for i, t in enumerate((4.0, 4.25, 4.5)):
        add(fx, t, slide_whistle(500 * 1.25 ** i, 900 * 1.25 ** i, 0.22), 0.35)
    # twinkle stars + hello Mars
    add(fx, 6.0, sparkle(0.9, 9, 2200), 0.6)
    add(fx, 7.0, sparkle(0.6, 5, 1600), 0.4)
    # boops
    for t in (8.0, 9.0, 9.25, 9.5):
        add(fx, t, boop(), 0.5)
        add(fx, t + 0.02, pop(), 0.25)
        add(fx, t, sparkle(0.25, 3, 2600), 0.3)
    # spin + loop-de-loop
    add(fx, 10.0, slide_whistle(500, 1300, 0.6), 0.35)
    add(fx, 11.0, slide_whistle(1300, 450, 0.8), 0.35)
    add(fx, 10.0, whoosh(1.0, 300, 4000), 0.35)
    # bumpy (one bump per syllable)
    for t in (12.0, 12.25, 12.5, 12.75):
        add(fx, t, thud(), 0.5)
    add(fx, 13.0, whoosh(0.6, 3000, 300), 0.3)
    # rocket poofs back into a toy, baby drops, BOING landing
    add(fx, 13.5, poof(), 0.55)
    add(fx, 13.5, sparkle(0.4, 6, 2400), 0.4)
    add(fx, 13.55, slide_whistle(1200, 400, 0.45), 0.25)
    add(fx, 14.0, thud(), 0.5)
    add(fx, 14.0, boing(0.9), 0.6)
    return fx


def reverb(x, rt=0.9, mix=0.18):
    n = int(rt * 1.6 * SR)
    t = np.arange(n) / SR
    ir = rng.uniform(-1, 1, n) * np.exp(-t / (rt / 6.9) * 1.0)
    ir = fft_filter(ir, lo=200, hi=6000)
    ir /= np.sqrt(np.sum(ir ** 2))
    L = len(x) + n
    nfft = 1 << (L - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(ir, nfft), nfft)[: len(x)]
    return x + mix * y


def main():
    assets, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    vox = make_vocals(assets)
    drums, bass, uke, glock = make_music()
    fx = make_sfx()

    def norm(x):
        return x / (np.abs(x).max() + 1e-9)

    vox_n = norm(vox)
    music = 0.55 * norm(drums) + 0.42 * norm(bass) + 0.38 * norm(uke) + 0.3 * norm(glock)
    mix = reverb(1.0 * vox_n, 1.0, 0.16) + reverb(music, 0.8, 0.12) + 0.55 * norm(fx)

    # wrap the tail onto the start so the loop point is seamless
    L = int(DURATION * SR)
    loop = mix[:L].copy()
    loop[: N - L] += mix[L:]
    loop = np.tanh(1.1 * loop / (np.abs(loop).max() + 1e-9)) * 0.89

    sf.write(os.path.join(out, "mix.wav"), np.stack([loop, loop], 1), SR, subtype="PCM_16")

    # per-frame mouth-open envelope from the dry vocal
    v = vox_n[:L]
    hop = SR // FPS
    env = np.array([np.sqrt(np.mean(v[i * hop:(i + 1) * hop] ** 2)) for i in range(int(DURATION * FPS))])
    env = env / (np.percentile(env, 97) + 1e-9)
    env = np.clip(env, 0, 1)
    sm = np.convolve(env, [0.25, 0.5, 0.25], "same")
    with open(os.path.join(out, "mouth.json"), "w") as f:
        json.dump([round(float(x), 3) for x in sm], f)
    print("wrote", out)


if __name__ == "__main__":
    main()
