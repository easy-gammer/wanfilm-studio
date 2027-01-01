import numpy as np
import wave

SR = 48000


def midi_hz(m):
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


def _saw(freq, dur, nh=8, roll=1.15, phase=0.0, sr=SR):
    n = int(max(1, round(dur * sr)))
    if np.isscalar(freq):
        t = np.arange(n, dtype=np.float64) / sr
        out = np.zeros(n, dtype=np.float64)
        for k in range(1, nh + 1):
            if freq * k > sr * 0.45:
                break
            out += np.sin(2.0 * np.pi * freq * k * t + phase * k) / (k ** roll)
    else:
        f = np.asarray(freq, dtype=np.float64)
        if len(f) != n:
            f = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(f)), f)
        ph = 2.0 * np.pi * np.cumsum(f) / sr
        out = np.zeros(n, dtype=np.float64)
        for k in range(1, nh + 1):
            out += np.sin(k * ph + phase * k) / (k ** roll)
    return out.astype(np.float32)


def fft_filter(x, lo=None, hi=None, order=2, sr=SR):
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    X = np.fft.rfft(x.astype(np.float64))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    H = np.ones(len(f), dtype=np.float64)
    if hi is not None:
        H /= np.sqrt(1.0 + (f / max(hi, 1e-6)) ** (2 * order))
    if lo is not None:
        r = np.zeros(len(f), dtype=np.float64)
        pos = f > 0
        r[pos] = lo / f[pos]
        H *= 1.0 / np.sqrt(1.0 + r ** (2 * order))
        H[0] = 0.0
    return np.fft.irfft(X * H, n=n).astype(np.float32)


def box_smooth(x, win):
    win = max(1, int(win))
    if win <= 1:
        return x.astype(np.float32)
    x = x.astype(np.float64)
    pad = win // 2
    xp = np.concatenate([np.full(pad, x[0]), x, np.full(win - pad, x[-1])])
    c = np.cumsum(np.concatenate([[0.0], xp]))
    y = (c[win:win + len(x)] - c[:len(x)]) / win
    return y.astype(np.float32)


def _norm(x, peak=1.0):
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    if m < 1e-12:
        return x.astype(np.float32)
    return (x * (peak / m)).astype(np.float32)


def fade_edges_ones(n, fi, fo):
    env = np.ones(n, dtype=np.float32)
    a = min(int(fi * SR), n // 2)
    b = min(int(fo * SR), n // 2)
    if a > 0:
        env[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32)
    if b > 0:
        env[-b:] = np.linspace(1.0, 0.0, b, dtype=np.float32)
    return env


def place(buf, x, start, gain=1.0, pan=0.0):
    n = len(buf)
    i0 = int(round(start * SR))
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        l = gain * (1.0 - max(0.0, pan))
        r = gain * (1.0 + min(0.0, pan))
        if i0 < 0:
            x = x[-i0:]
            i0 = 0
        m = min(len(x), n - i0)
        if m <= 0:
            return
        buf[i0:i0 + m, 0] += x[:m] * l
        buf[i0:i0 + m, 1] += x[:m] * r
    else:
        if i0 < 0:
            x = x[-i0:]
            i0 = 0
        m = min(len(x), n - i0)
        if m <= 0:
            return
        buf[i0:i0 + m, :] += x[:m, :] * gain


def reverb(x, decay=1.8, wet=0.3, seed=0, lo=140.0, hi=4500.0, sr=SR):
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    if n == 0:
        return x
    rng = np.random.default_rng(seed)
    n_ir = int(min(decay * 2.4, 6.0) * sr)
    tt = np.arange(n_ir, dtype=np.float64) / sr
    ir = rng.standard_normal(n_ir) * np.exp(-tt / max(decay, 0.05))
    ir = fft_filter(ir.astype(np.float32), lo=lo, hi=hi, order=2).astype(np.float64)
    ramp = min(n_ir, int(0.006 * sr))
    ir[:ramp] *= np.linspace(0.0, 1.0, ramp)
    ir /= (np.sqrt((ir ** 2).sum()) + 1e-9)
    N = 1 << int(np.ceil(np.log2(n + n_ir - 1)))
    y = np.fft.irfft(np.fft.rfft(x, N) * np.fft.rfft(ir, N), N)[:n].astype(np.float32)
    return (x * (1.0 - wet) + y * wet).astype(np.float32)


def taiko(f0=105.0, dur=0.55, decay=0.16, up=0.30, gain=1.0, rng=None):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f = f0 * (up + (1.0 - up) * np.exp(-t / 0.045))
    ph = 2.0 * np.pi * np.cumsum(f) / SR
    body = (np.sin(ph) + 0.35 * np.sin(2.0 * ph)) * np.exp(-t / decay)
    if rng is None:
        rng = np.random.default_rng(0)
    skin = fft_filter(rng.standard_normal(n).astype(np.float32), lo=140.0, hi=1800.0)
    skin = (skin * np.exp(-t / 0.032)).astype(np.float32)
    click = fft_filter(rng.standard_normal(n).astype(np.float32), lo=1800.0, hi=6500.0)
    click = (click * np.exp(-t / 0.012)).astype(np.float32)
    crack = fft_filter(rng.standard_normal(n).astype(np.float32), lo=1100.0, hi=5600.0)
    crack = (crack * np.exp(-t / 0.045)).astype(np.float32)
    x = body + 0.75 * skin + 0.50 * click + 0.85 * crack
    x = np.tanh(1.35 * x)
    k = int(min(n, 0.03 * SR))
    x[-k:] *= np.linspace(1.0, 0.0, k)
    return _norm(x) * gain


def hat(rng):
    n = int(0.11 * SR)
    t = np.arange(n, dtype=np.float64) / SR
    x = rng.standard_normal(n).astype(np.float32)
    x = fft_filter(x, lo=4200.0, hi=11000.0, order=2)
    x = x * np.exp(-t / 0.028).astype(np.float32) * np.minimum(1.0, t / 0.002).astype(np.float32)
    k = int(min(n, 0.015 * SR))
    x[-k:] *= np.linspace(1.0, 0.0, k, dtype=np.float32)
    return _norm(x)


def make_drum_bank(rng, nvar=3):
    bank = {}
    specs = {
        "K": (72.0, 0.24, 0.70, 0.60),
        "B": (108.0, 0.17, 0.62, 0.55),
        "M": (150.0, 0.12, 0.60, 0.40),
        "H": (205.0, 0.08, 0.55, 0.26),
    }
    for kind, (f0, decay, up, dur) in specs.items():
        bank[kind] = [taiko(f0 * rng.uniform(0.94, 1.06), dur, decay, up, 1.0, rng) for _ in range(nvar)]
    bank["T"] = [hat(rng) for _ in range(max(4, nvar * 2))]
    return bank


def thump(freq=56.0, dur=0.28, dec=0.08, gain=1.0):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f = freq * (0.65 + 0.35 * np.exp(-t / 0.035))
    x = np.sin(2.0 * np.pi * np.cumsum(f) / SR) * np.exp(-t / dec)
    x *= np.minimum(1.0, t / 0.006)
    x = fft_filter(x.astype(np.float32), hi=300.0, order=2)
    return _norm(x) * gain


def bell(freq, dur=4.5, gain=1.0, seed=0):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    parts = [(1.0, 1.0, 1.5), (2.76, 0.55, 0.9), (5.40, 0.30, 0.5), (8.93, 0.16, 0.28)]
    x = np.zeros(n, dtype=np.float64)
    for r, a, d in parts:
        if freq * r > SR * 0.45:
            continue
        x += a * np.sin(2.0 * np.pi * freq * r * t + r * 0.7) * np.exp(-t / d)
    x *= np.minimum(1.0, t / 0.004)
    x = reverb(x.astype(np.float32), decay=min(2.6, dur * 0.6), wet=0.3, seed=seed)
    return _norm(x) * gain


def impact(root_hz=60.0, dur=3.0, gain=1.0, seed=0):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f = root_hz * (0.75 + 0.9 * np.exp(-t / 0.06))
    sub = np.sin(2.0 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.55)
    body = np.sin(2.0 * np.pi * root_hz * t) * np.exp(-t / 0.6) * np.minimum(1.0, t / 0.01)
    rng = np.random.default_rng(seed)
    rum = rng.standard_normal(n).astype(np.float32)
    for _ in range(3):
        rum = box_smooth(rum, int(SR / 170))
    rum = (rum * np.exp(-t / 0.33)).astype(np.float32)
    rum = _norm(rum)
    crack = fft_filter(rng.standard_normal(n).astype(np.float32), lo=700.0, hi=4500.0, order=2)
    crack = _norm(crack * np.exp(-t / 0.028).astype(np.float32) * np.minimum(1.0, t / 0.001).astype(np.float32))
    x = np.tanh(1.8 * (sub + 0.5 * body + 0.45 * rum + 0.80 * crack))
    x = reverb(x.astype(np.float32), decay=min(1.9, dur * 0.7), wet=0.36, seed=seed + 3)
    return _norm(x) * gain


def braam(root_hz, dur=7.0, gain=0.5, seed=0):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    out = np.zeros((n, 2), dtype=np.float32)
    env = (np.minimum(1.0, t / 0.045) * np.exp(-t / (dur * 0.40))).astype(np.float32)
    for side, det in enumerate((-0.0035, 0.0035)):
        f = root_hz * (1.0 + det)
        x = (
            _saw(f, dur, nh=20, roll=0.85)
            + 0.65 * _saw(f * 1.5, dur, nh=14, roll=0.95, phase=0.5)
            + 0.60 * _saw(f * 3.0, dur, nh=10, roll=1.0, phase=0.2)
            + 0.45 * _saw(f * 4.0, dur, nh=8, roll=1.0, phase=0.7)
            + 0.25 * np.sin(2.0 * np.pi * f * 0.5 * t).astype(np.float32)
        ) * env
        x = np.tanh(1.8 * x)
        x = fft_filter(x, lo=24.0, hi=1800.0, order=2)
        x = reverb(x, decay=2.4, wet=0.38, seed=seed + side)
        out[:, side] = x
    return out * gain


def riser(dur=6.0, gain=0.4, seed=0):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    env = (t / dur) ** 2.2
    env *= np.minimum(1.0, (dur - t) / 0.15)
    f = 140.0 * (1.0 + 5.0 * (t / dur) ** 2)
    ph = 2.0 * np.pi * np.cumsum(f) / SR
    tone = (np.sin(ph) + 0.4 * np.sin(2 * ph) + 0.2 * np.sin(3 * ph)).astype(np.float32)
    rng = np.random.default_rng(seed)
    noise = fft_filter(rng.standard_normal(n).astype(np.float32), lo=900.0, hi=6000.0, order=2)
    noise = _norm(noise)
    x = (0.55 * tone + 0.75 * noise) * env.astype(np.float32)
    x = reverb(x.astype(np.float32), decay=1.2, wet=0.25, seed=seed)
    return _norm(x) * gain


def whoosh(dur=0.9, gain=0.3, reverse=False, seed=0):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(seed)
    x = fft_filter(rng.standard_normal(n).astype(np.float32), lo=280.0, hi=2200.0, order=2)
    env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 2.0
    x = _norm(x * env.astype(np.float32))
    pos = t / dur
    if reverse:
        pos = 1.0 - pos
    out = np.stack([x * (1.0 - pos), x * pos], axis=1).astype(np.float32)
    return out * gain


def wind(dur, gain=0.08, seed=0):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(seed)
    x = fft_filter(rng.standard_normal(n).astype(np.float32), lo=110.0, hi=950.0, order=1)
    x = box_smooth(x, int(SR / 420))
    x = box_smooth(x, int(SR / 420))
    amp = (0.55 + 0.25 * np.sin(2 * np.pi * 0.11 * t + 0.3) + 0.20 * np.sin(2 * np.pi * 0.047 * t + 1.7)).astype(np.float32)
    x = _norm(x * amp)
    l = (0.72 + 0.22 * np.sin(2 * np.pi * 0.13 * t)).astype(np.float32)
    r = (0.72 - 0.22 * np.sin(2 * np.pi * 0.13 * t)).astype(np.float32)
    return np.stack([x * l, x * r], axis=1) * gain


def fire(dur, gain=0.1, seed=0):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(seed)
    out = np.zeros((n, 2), dtype=np.float32)
    rum = rng.standard_normal(n).astype(np.float32)
    for _ in range(3):
        rum = box_smooth(rum, int(SR / 110))
    rum = (rum * (0.6 + 0.4 * np.sin(2 * np.pi * 0.17 * t + 0.2)).astype(np.float32)).astype(np.float32)
    rum = _norm(rum)
    out[:, 0] += rum * 0.5
    out[:, 1] += rum * 0.5
    n_click = int(dur * 9)
    for _ in range(n_click):
        t0 = rng.uniform(0.0, max(0.01, dur - 0.06))
        d = rng.uniform(0.008, 0.030)
        m = int(d * SR)
        tt = np.arange(m, dtype=np.float64) / SR
        c = rng.standard_normal(m).astype(np.float32) * np.exp(-tt / rng.uniform(0.002, 0.008)).astype(np.float32)
        c = fft_filter(c, lo=rng.uniform(900, 2200), hi=rng.uniform(3500, 6500), order=2)
        c = _norm(c) * rng.uniform(0.15, 0.7)
        place(out, c, t0, gain=1.0, pan=rng.uniform(-0.8, 0.8))
    return out * gain


def pluck(freq, dur=0.26, gain=1.0, bright=3400.0):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    x = _saw(freq, dur, nh=12, roll=0.9)
    x = x * np.exp(-t / 0.085).astype(np.float32) * np.minimum(1.0, t / 0.004).astype(np.float32)
    x = fft_filter(x, lo=freq * 0.7, hi=min(bright, 6000.0), order=2)
    return _norm(x) * gain


def brass(freq, dur=0.45, gain=1.0):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    x = _saw(freq, dur, nh=12, roll=1.0) + 0.6 * _saw(freq * 1.5, dur, nh=10) + 0.5 * _saw(freq * 2.0, dur, nh=8)
    env = (np.minimum(1.0, t / 0.025) * np.exp(-t / (dur * 0.55))).astype(np.float32)
    x = np.tanh(1.6 * (x * env))
    x = fft_filter(x.astype(np.float32), lo=freq * 0.8, hi=min(freq * 10 + 1200, 5200), order=2)
    return _norm(x) * gain


def horn(freq, dur, rng, gain=1.0, attack=0.09):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    vib = 1.0 + 0.0048 * np.sin(2.0 * np.pi * 5.0 * t + rng.uniform(0, 6.28))
    ph = 2.0 * np.pi * np.cumsum(freq * vib) / SR
    x = np.zeros(n, dtype=np.float64)
    for k in range(1, 13):
        x += np.sin(k * ph + 0.2 * k) / (k ** 0.98)
    env = np.clip(np.minimum(1.0, t / max(attack, 1e-3)) * np.minimum(1.0, (dur - t) / 0.22), 0.0, 1.0)
    env *= (0.85 + 0.15 * np.minimum(1.0, t / (dur * 0.5 + 1e-6)))
    x = x * env
    breath = box_smooth(rng.standard_normal(n).astype(np.float32), max(1, int(SR / 2200)))
    x = (x + 0.05 * breath * env).astype(np.float32)
    x = fft_filter(x, lo=freq * 0.75, hi=min(freq * 9.0 + 1600.0, 5600.0), order=2)
    x = reverb(x, decay=1.4, wet=0.28, seed=int(rng.integers(0, 10000)))
    return _norm(x) * gain


def make_bed(root_hz, dur, bright=1.0):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    x = (
        _saw(root_hz, dur, nh=8, roll=1.15)
        + 0.60 * _saw(root_hz * 2.0, dur, nh=7, roll=1.2, phase=0.3)
        + 0.55 * _saw(root_hz * 1.5, dur, nh=5, roll=1.3, phase=0.5)
        + 0.28 * _saw(root_hz * 4.0, dur, nh=5, roll=1.25, phase=0.8)
        + 0.15 * np.sin(2.0 * np.pi * root_hz * 0.5 * t).astype(np.float32)
    )
    lfo = (1.0 + 0.14 * np.sin(2 * np.pi * 0.055 * t + 0.4) + 0.07 * np.sin(2 * np.pi * 0.021 * t)).astype(np.float32)
    x = x * lfo
    x = fft_filter(x, hi=min(420.0 + 700.0 * bright, 1800.0), order=2)
    return (x * fade_edges_ones(n, 2.0, 2.5)).astype(np.float32)


def make_pad(root_hz, semis, dur, rng):
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    out = np.zeros(n, dtype=np.float64)
    for j, s in enumerate(semis):
        f = root_hz * 4.0 * (2.0 ** (s / 12.0))
        vib = 1.0 + 0.0028 * np.sin(2.0 * np.pi * (4.3 + 0.37 * j) * t + 1.3 * j)
        ph = 2.0 * np.pi * np.cumsum(f * vib) / SR
        out += np.sin(ph) + 0.45 * np.sin(2 * ph + 0.4 * j) + 0.22 * np.sin(3 * ph + 0.7 * j)
    out /= len(semis)
    x = fft_filter(out.astype(np.float32), lo=root_hz * 3.0, hi=min(8.0 * root_hz * 4 + 1800, 4200), order=2)
    return (x * fade_edges_ones(n, 2.5, 2.5)).astype(np.float32)


CHAPTER_META = [
    dict(root=38, mode="minor", level=0.22, bpm=64, style="prologue"),
    dict(root=38, mode="minor", level=0.36, bpm=74, style="village"),
    dict(root=34, mode="minor", level=0.46, bpm=84, style="tension"),
    dict(root=38, mode="minor", level=0.50, bpm=72, style="oath"),
    dict(root=43, mode="minor", level=0.58, bpm=100, style="gathering"),
    dict(root=34, mode="minor", level=0.66, bpm=108, style="march"),
    dict(root=36, mode="minor", level=0.80, bpm=116, style="battle"),
    dict(root=38, mode="minor", level=0.92, bpm=124, style="battle_heavy"),
    dict(root=33, mode="minor", level=0.55, bpm=60, style="dark"),
    dict(root=38, mode="minor", level=1.00, bpm=132, style="duel"),
    dict(root=38, mode="major", level=0.42, bpm=76, style="dawn"),
]

CHARS = {
    "K": ("K", 1.0), "k": ("K", 0.78),
    "B": ("B", 1.0), "b": ("B", 0.82), "o": ("B", 0.62),
    "M": ("M", 0.85), "m": ("M", 0.60),
    "H": ("H", 0.75), "h": ("H", 0.46), "i": ("H", 0.30),
    "T": ("T", 1.15), "t": ("T", 0.80),
}

DRUM_BARS = {
    "gathering": [
        ["B...h...M...h..."],
        ["B...h...M.m.h..."],
        ["B...h.m.M...h..."],
        ["B...h...M.mmhhh."],
    ],
    "march": [
        ["K...B.m.B...h.h."],
        ["k.b.B.m.B...h.m."],
        ["K...B...B...h.h."],
        ["K...B.h.B..mhhh."],
    ],
    "battle": [
        ["K...B.h.B...m.hh", "..t...t...t...t."],
        ["b.h.B..mB...h.m.", "..t...t...t...t."],
        ["K...B...B.m.h.h.", "..t...t...t...t."],
        ["K..mB.m.B.mmhhh.", "......t.t.t.tttt"],
    ],
    "battle_heavy": [
        ["K.h.B.m.B.h.m.hh", "....k.......k...", "t.t.t.t.t.t.t.t."],
        ["K..mB.h.B..m.hhh", "k...k...k...k...", "t.t.t.t.t.t.t.t."],
        ["b.h.B.m.B.h.m.h.", "k...k...k...k...", "t.t.t.t.t.t.t.t."],
        ["K.mmB.h.B.mmhhh.", "....k...k.k.kkkk", "t.t.t.t.tttttttt"],
    ],
    "duel": [
        ["K...B.m.B.m.mh.h", "k...k...k...k...", "t.t.t.t.t.t.t.t."],
        ["b.m.B.h.B.m.mhhh", "k...k...k...k...", "t.t.t.t.t.t.t.t."],
        ["K.h.B.m.B.m.mh.h", "k...k...k...k...", "t.t.t.t.t.t.t.t."],
        ["K.mmB.m.B.mmhhh.", "k...k.k.k.k.kkkk", "t.t.t.t.tttttttt"],
    ],
    "dawn": [
        ["b.......m......."],
        ["....b.......m..."],
        ["b.......m......."],
        ["....b...m......."],
    ],
}


def drum_bar(style, bar_i):
    bars = DRUM_BARS.get(style)
    if bars is None:
        if style == "tension":
            return [(0, 0.9, "B"), (0, 0.7, "K")] if bar_i % 2 == 0 else []
        if style == "oath":
            return [(0, 0.75, "B")] if bar_i % 2 == 0 else []
        if style == "dark":
            return [(0, 1.0, "K"), (0, 0.9, "B")] if bar_i % 2 == 0 else []
        return []
    ev = []
    for layer in bars[bar_i % len(bars)]:
        if len(layer) != 16:
            raise ValueError("bad pattern %r" % layer)
        for st, ch in enumerate(layer):
            if ch in CHARS:
                kind, vel = CHARS[ch]
                ev.append((st, vel, kind))
    return ev


def schedule_ostinato(buf, dur, bpm, mode, root_hz, style, level):
    if style in ("gathering", "march"):
        steps = [0, 2, 4, 6, 8, 10, 12, 14]
        seq_minor = [0, 0, 7, 0, 12, 7, 3, 7]
        seq_major = [0, 0, 7, 4, 12, 7, 4, 7]
        gain = 0.30 + 0.18 * level
    elif style in ("battle", "battle_heavy", "duel"):
        steps = list(range(16))
        seq_minor = [0, 7, 12, 7, 3, 7, 12, 15, 0, 7, 12, 7, 3, 7, 12, 7]
        seq_major = seq_minor
        gain = 0.24 + 0.17 * level
    elif style == "dawn":
        steps = [0, 2, 4, 6, 8, 10, 12, 14]
        seq_minor = [0, 7, 12, 7, 0, 7, 12, 7]
        seq_major = [0, 7, 12, 16, 12, 7, 4, 7]
        gain = 0.24
    elif style == "village":
        steps = [0, 4, 8, 12]
        seq_minor = [0, 7, 12, 7]
        seq_major = [0, 7, 12, 7]
        gain = 0.25
    else:
        return
    seq = seq_major if mode == "major" else seq_minor
    base = root_hz * (4.0 if style in ("village", "dawn") else 8.0)
    notes = [base * 2.0 ** (s / 12.0) for s in seq]
    cache = {}
    beat = 60.0 / bpm
    bar = 4.0 * beat
    s16 = bar / 16.0
    tpos = 0.0
    while tpos < dur - 0.05:
        for k, st in enumerate(steps):
            tt = tpos + st * s16
            if tt >= dur - 0.02:
                continue
            f = notes[k % len(notes)]
            key = round(f, 2)
            if key not in cache:
                cache[key] = pluck(f, 0.26, 1.0, bright=4500.0)
            if st % 4 == 0:
                acc = 1.2
            elif st % 2 == 0:
                acc = 1.0
            else:
                acc = 0.78
            pan = -0.3 if (k % 2 == 0) else 0.3
            place(buf, cache[key], tt, gain=gain * acc, pan=pan)
        tpos += bar


def schedule_horn(buf, dur, bpm, mode, root_hz, style, level, rng):
    motif = None
    base = root_hz * 4.0
    gain = 0.26
    if style == "village":
        motif = [(0, 2, 0), (2, 2, 3), (4, 2, 7), (6, 1, 5), (7, 1, 3), (8, 4, 0), (12, 2, 3), (14, 2, 7), (16, 6, 12)]
    elif style == "oath":
        motif = [(0, 3, 0), (3, 1, 3), (4, 3, 7), (8, 2, 8), (10, 2, 7), (12, 4, 3)]
    elif style == "march":
        motif = [(0, 2, 7), (2, 2, 7), (4, 1, 8), (5, 1, 7), (6, 2, 3), (8, 2, 5), (10, 2, 7), (12, 4, 0)]
    elif style == "duel":
        motif = [(0, 1, 12), (1, 1, 10), (2, 1, 8), (3, 1, 7), (4, 2, 8), (6, 1, 7), (7, 1, 5), (8, 4, 7),
                 (12, 2, 8), (14, 2, 10), (16, 2, 12), (18, 6, 14)]
        gain = 0.28
    elif style == "battle_heavy":
        motif = [(0, 2, 0), (0, 2, 7), (8, 2, 0), (8, 2, 3)]
        gain = 0.24
    elif style == "dawn":
        if mode == "major":
            motif = [(0, 4, 0), (4, 2, 4), (6, 2, 7), (8, 4, 12), (12, 2, 11), (14, 2, 7), (16, 6, 4)]
        else:
            motif = [(0, 4, 0), (4, 2, 3), (6, 2, 7), (8, 4, 12), (12, 2, 10), (14, 2, 7), (16, 6, 3)]
        gain = 0.30
    elif style == "dark":
        motif = [(0, 6, 0), (8, 1, 1), (9, 7, -1)]
        base = root_hz * 2.0
        gain = 0.20
    if motif is None:
        return
    gain *= (0.7 + 0.4 * level)
    beat = 60.0 / bpm
    length = max(b + d for b, d, _ in motif)
    gap = 4.0
    tpos = 0.6
    while tpos < dur - 1.0:
        for (b, d, semi) in motif:
            tt = tpos + b * beat
            if tt > dur - 0.3:
                continue
            f = base * 2.0 ** (semi / 12.0)
            nd = min(d * beat * 0.96, dur - tt)
            if nd < 0.12:
                continue
            pan = -0.15 if style in ("village", "dawn") else 0.1
            place(buf, horn(f, nd, rng, gain=gain, attack=min(0.12, nd * 0.3)), tt, 1.0, pan=pan)
        tpos += (length + gap) * beat


def schedule_brass(buf, dur, bpm, mode, root_hz, style, level, rng):
    if style not in ("battle",):
        return
    beat = 60.0 / bpm
    bar = 4.0 * beat
    base = root_hz * 2.0
    gain = 0.30 * (0.75 + 0.35 * level)
    tpos = 0.0
    while tpos < dur - 0.5:
        for st in (0, 8):
            tt = tpos + st * (bar / 16.0)
            if tt > dur - 0.4:
                continue
            place(buf, brass(base, dur=min(0.9, 2.2 * beat), gain=gain), tt, 1.0, pan=-0.2)
            place(buf, brass(base * 2.0 ** (7 / 12.0), dur=min(0.9, 2.2 * beat), gain=gain * 0.55), tt, 1.0, pan=0.25)
        tpos += bar


def schedule_heartbeat(buf, dur, bpm, gain, min_period=2.4):
    period = max((60.0 / bpm) * 4.0, min_period)
    tt = 0.5
    h1 = thump(57.0, 0.30, 0.085, 1.0)
    h2 = thump(50.0, 0.28, 0.07, 0.75)
    while tt < dur - 0.5:
        place(buf, h1, tt, gain=gain)
        place(buf, h2, tt + 0.18, gain=gain)
        tt += period


def render_section(idx, dur, seed=0, meta=None):
    meta = _eff_meta(idx, meta)
    style = meta["style"]
    lvl = meta["level"]
    bpm = meta["bpm"]
    mode = meta["mode"]
    root = midi_hz(meta["root"])
    rng = np.random.default_rng(seed + idx * 101)
    n = int(round(dur * SR))
    buf = np.zeros((n, 2), dtype=np.float32)
    bright = 0.45 + 0.8 * lvl
    place(buf, make_bed(root, dur, bright), 0.0, gain=0.26 * (0.65 + 0.55 * lvl))
    if style != "prologue":
        if mode == "major":
            semis = [0, 4, 7, 12]
        elif style == "dark":
            semis = [0, 3, 6, 12]
        else:
            semis = [0, 3, 7, 12]
        pad = make_pad(root, semis, dur, rng)
        pg = 1.10 if style == "dawn" else 0.95
        place(buf, pad, 0.0, gain=pg * (0.60 + 0.50 * lvl))
    if style in ("prologue", "dawn", "dark"):
        place(buf, wind(dur + 1.0, gain=0.075 if style != "dawn" else 0.06, seed=seed + idx), 0.0)
    if style in ("village", "battle_heavy", "dark"):
        fg = 0.12 if style in ("village", "battle_heavy") else 0.05
        place(buf, fire(dur, gain=fg, seed=seed + idx + 7), 0.0)
    bank = make_drum_bank(rng, 3)
    dgain_map = {
        "gathering": 0.55, "march": 0.62, "battle": 0.62, "battle_heavy": 0.66,
        "duel": 0.68, "tension": 0.50, "oath": 0.45, "dark": 0.55, "dawn": 0.42,
        "village": 0.0, "prologue": 0.0,
    }
    dg = dgain_map.get(style, 0.0) * (0.72 + 0.4 * lvl)
    if dg > 0:
        beat = 60.0 / bpm
        bar = 4.0 * beat
        s16 = bar / 16.0
        bar_i = 0
        tpos = 0.0
        while tpos < dur - 0.05:
            for st, vel, kind in drum_bar(style, bar_i):
                tt = tpos + st * s16
                if tt >= dur - 0.03:
                    continue
                v = bank[kind][int(rng.integers(0, len(bank[kind])))]
                pan = float(rng.uniform(-0.18, 0.18))
                place(buf, v, tt, gain=dg * vel * (1.0 + rng.uniform(-0.06, 0.06)), pan=pan)
            tpos += bar
            bar_i += 1
    schedule_ostinato(buf, dur, bpm, mode, root, style, lvl)
    schedule_horn(buf, dur, bpm, mode, root, style, lvl, rng)
    schedule_brass(buf, dur, bpm, mode, root, style, lvl, rng)
    if style in ("prologue", "oath", "dark"):
        hg = {"prologue": 0.14, "oath": 0.30, "dark": 0.34}[style]
        schedule_heartbeat(buf, dur, bpm, hg, min_period=3.0 if style != "dark" else 2.6)
    if style in ("village", "oath", "dawn", "dark"):
        place(buf, bell(root * 4.0, 4.5, gain=0.16 if style != "dark" else 0.13, seed=seed + idx), 0.5, pan=0.2)
    buf *= (0.35 + 0.62 * lvl)
    buf *= fade_edges_ones(n, 1.0, 1.5)[:, None]
    return buf


def render_title(dur, seed=0):
    n = int(round(dur * SR))
    rng = np.random.default_rng(seed + 9001)
    buf = np.zeros((n, 2), dtype=np.float32)
    root = midi_hz(38)
    place(buf, wind(dur + 1.0, gain=0.12, seed=seed + 1), 0.0)
    place(buf, make_bed(root, dur, 0.6), 0.0, gain=0.35)
    place(buf, bell(root * 4.0, 5.0, gain=0.20, seed=seed + 2), 0.5, pan=-0.15)
    place(buf, bell(root * 8.0 * 1.5, 4.0, gain=0.07, seed=seed + 3), 1.2, pan=0.3)
    if dur > 5.0:
        place(buf, braam(root, min(dur - 0.4, 7.0), gain=0.50, seed=seed + 4), 1.0)
        place(buf, impact(58.0, 3.0, gain=0.45, seed=seed + 5), 1.0)
        place(buf, riser(min(5.5, max(1.5, dur - 2.0)), gain=0.34, seed=seed + 6), max(0.2, dur - 2.0 - 4.0))
    if dur > 8.0:
        place(buf, horn(root * 4.0, min(4.0, dur - 4.0), rng, gain=0.08, attack=0.6), 2.2)
    buf *= fade_edges_ones(n, 0.6, 1.5)[:, None]
    return buf


def render_end(dur, seed=0):
    n = int(round(dur * SR))
    rng = np.random.default_rng(seed + 7001)
    buf = np.zeros((n, 2), dtype=np.float32)
    root = midi_hz(38)
    place(buf, wind(dur + 1.0, gain=0.08, seed=seed + 1), 0.0)
    place(buf, make_bed(root, dur, 0.55), 0.0, gain=0.38)
    place(buf, make_pad(root, [0, 4, 7, 12], dur, rng), 0.0, gain=0.30)
    place(buf, bell(root * 4.0, 5.0, gain=0.20, seed=seed + 2), 0.6)
    beat = 0.72
    motif = [(0, 4, 0), (4, 2, 4), (6, 2, 7), (8, 4, 12), (12, 2, 11), (14, 2, 7), (16, 6, 4)]
    t0 = 1.2
    for b, d, semi in motif:
        tt = t0 + b * beat
        if tt > dur - 1.0:
            break
        nd = min(d * beat * 1.05, dur - tt - 0.2)
        place(buf, horn(root * 4.0 * 2.0 ** (semi / 12.0), nd, rng, gain=0.14, attack=min(0.25, nd * 0.3)), tt, pan=0.1)
    place(buf, thump(52.0, 0.5, 0.22, 1.0), 0.15, gain=0.5)
    buf *= fade_edges_ones(n, 1.0, 3.5)[:, None]
    return buf


def _eff_meta(idx, meta):
    base = dict(CHAPTER_META[idx]) if isinstance(idx, int) and 0 <= idx < len(CHAPTER_META) else dict(CHAPTER_META[0])
    if meta:
        base.update(meta)
    return base


def _compose_render(task):
    kind, dur, arg, seed = task[:4]
    meta = task[4] if len(task) > 4 else None
    if kind == "title":
        return render_title(dur, seed)
    if kind == "end":
        return render_end(dur, seed)
    return render_section(int(arg), dur, seed, meta)


def compose(total, marks, out_wav, seed=11, sr=SR, workers=1):
    n = int(round(total * sr))
    mix = np.zeros((n, 2), dtype=np.float32)
    ts, te = marks.get("title", (0.0, 0.0))
    td = te - ts
    es, ee = marks.get("end", (total, total))
    ed = ee - es
    chaps = []
    for ent in marks.get("chapters", []):
        if len(ent) >= 4:
            idx, s, e, cmeta = ent[0], ent[1], ent[2], ent[3]
        else:
            idx, s, e = ent
            cmeta = None
        if e - s > 0.3:
            chaps.append((idx, s, e, cmeta))
    tasks = []
    if td > 0.5:
        tasks.append(("title", float(td), 0.0, seed))
    for idx, s, e, cmeta in chaps:
        tasks.append(("sec", float(e - s), float(idx), seed, cmeta))
    if ed > 0.5:
        tasks.append(("end", float(ed), 0.0, seed))
    segs = None
    if workers and workers > 1 and len(tasks) > 1:
        try:
            import concurrent.futures as _cf
            with _cf.ProcessPoolExecutor(max_workers=min(int(workers), len(tasks))) as ex:
                segs = list(ex.map(_compose_render, tasks))
        except Exception as _ex:
            print("parallel compose failed, using serial:", repr(_ex), flush=True)
            segs = None
    if segs is None:
        segs = [_compose_render(t_) for t_ in tasks]
    it = iter(segs)
    if td > 0.5:
        place(mix, next(it), ts)
        place(mix, whoosh(1.1, gain=0.30, seed=seed + 11), max(0.0, te - 0.9))
        place(mix, impact(60.0, 2.6, gain=0.32, seed=seed + 12), max(0.0, ts + 0.9))
    for idx, s, e, cmeta in chaps:
        dur = e - s
        place(mix, next(it), s)
        meta = _eff_meta(idx, cmeta)
        lvl = meta["level"]
        place(mix, impact(midi_hz(meta["root"]), 2.6, gain=0.16 + 0.20 * lvl, seed=seed + 100 + idx), s)
        if meta["style"] in ("battle", "battle_heavy", "duel", "dark", "march"):
            bd = min(5.5, max(2.0, dur * 0.25))
            place(mix, braam(midi_hz(meta["root"]), bd, gain=0.24 + 0.24 * lvl, seed=seed + 200 + idx), s + 0.02)
        if idx > 0:
            place(mix, whoosh(0.85, gain=0.24 + 0.08 * lvl, seed=seed + 300 + idx), max(0.0, s - 0.8))
    if ed > 0.5:
        place(mix, next(it), es)
        place(mix, impact(64.0, 2.8, gain=0.22, seed=seed + 400), es)
        place(mix, whoosh(0.9, gain=0.20, seed=seed + 401), max(0.0, es - 0.8))
    peak = float(np.max(np.abs(mix)))
    if peak > 0:
        g = 1.15 / peak
        for i in range(0, n, sr * 5):
            seg = mix[i:i + sr * 5]
            seg[:] = np.tanh(seg * g)
        p2 = float(np.max(np.abs(mix)))
        if p2 > 0:
            mix *= (0.90 / p2)
    fi = int(0.8 * sr)
    fo = int(3.0 * sr)
    mix[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)[:, None]
    mix[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)[:, None]
    pcm = np.clip(mix, -1, 1)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    rms = float(np.sqrt(np.mean(mix.astype(np.float64) ** 2)))
    return dict(duration=total, peak_before=round(peak, 3), rms_after=round(rms, 4), path=out_wav)


if __name__ == "__main__":
    import sys, time
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    for style, bars in DRUM_BARS.items():
        for bar in bars:
            for layer in bar:
                assert len(layer) == 16, (style, layer, len(layer))
    t_all = time.time()
    for idx in range(11):
        t0 = time.time()
        seg = render_section(idx, 10.0, seed=11)
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        print(idx, CHAPTER_META[idx]["style"], "rms", round(rms, 4), "peak", round(float(np.abs(seg).max()), 3),
              "in", round(time.time() - t0, 2), "s", flush=True)
    t0 = time.time()
    seg = render_title(8.0, seed=11)
    print("title rms", round(float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))), 4), "peer", round(float(np.abs(seg).max()), 3), "in", round(time.time() - t0, 2), flush=True)
    t0 = time.time()
    seg = render_end(10.0, seed=11)
    print("end rms", round(float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))), 4), "peak", round(float(np.abs(seg).max()), 3), "in", round(time.time() - t0, 2), flush=True)
    seq = [(0, 6.0), (1, 8.0), (3, 8.0), (6, 8.0), (7, 8.0), (8, 6.0), (9, 8.0), (10, 6.0)]
    marks = {"title": (0.0, 5.0), "chapters": [], "end": (0, 0)}
    t = 5.0
    for idx, d in seq:
        marks["chapters"].append((idx, t, t + d))
        t += d
    marks["end"] = (t, t + 8.0)
    total = t + 8.0
    t0 = time.time()
    info = compose(total, marks, out_dir + "/test_score.wav")
    print("compose", round(time.time() - t0, 1), "s", info, "total_wall", round(time.time() - t_all, 1), flush=True)
