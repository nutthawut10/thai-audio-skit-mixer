"""Procedural stereo SFX and background music synthesizers built with NumPy & SciPy."""

import numpy as np
from scipy import signal

from dsp_utils import SR, add_stereo, pink_noise


def synth_pad_chord(freqs, dur, sr=SR, brightness=1600.0, detune=0.004, attack=0.6, release=0.9):
    """Warm stereo analog-style pad chord."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    out = np.zeros((n, 2))
    for i, f in enumerate(freqs):
        ph_l = 2 * np.pi * f * (1 - detune) * t
        ph_r = 2 * np.pi * f * (1 + detune) * t
        sig_l = 0.65 * np.sin(ph_l) + 0.25 * np.sin(2 * ph_l) + 0.10 * np.sin(3 * ph_l)
        sig_r = 0.65 * np.sin(ph_r) + 0.25 * np.sin(2 * ph_r) + 0.10 * np.sin(3 * ph_r)
        pan = 0.35 + 0.30 * (i / max(1, len(freqs) - 1))
        out[:, 0] += sig_l * (1 - pan) + sig_r * pan * 0.4
        out[:, 1] += sig_r * pan + sig_l * (1 - pan) * 0.4
    out /= (len(freqs) * 1.1)
    sos = signal.butter(2, brightness, btype="lowpass", fs=sr, output="sos")
    out[:, 0] = signal.sosfilt(sos, out[:, 0])
    out[:, 1] = signal.sosfilt(sos, out[:, 1])
    env = np.ones(n)
    a_n = min(int(attack * sr), n // 2)
    r_n = min(int(release * sr), n // 2)
    if a_n > 0:
        env[:a_n] = np.sin(np.linspace(0, np.pi / 2, a_n)) ** 2
    if r_n > 0:
        env[-r_n:] = np.cos(np.linspace(0, np.pi / 2, r_n)) ** 2
    return out * env[:, None]


def synth_underwater_ambience(dur, rng, sr=SR, intensity=1.0):
    """Organic underwater ocean current + gentle stereo bubbles."""
    n = int(dur * sr)
    out = np.zeros((n, 2))
    sos = signal.butter(3, [55, 340], btype="bandpass", fs=sr, output="sos")
    t = np.arange(n) / sr
    mod_l = 0.75 + 0.25 * np.sin(2 * np.pi * 0.17 * t)
    mod_r = 0.75 + 0.25 * np.sin(2 * np.pi * 0.13 * t + 1.4)
    out[:, 0] = signal.sosfilt(sos, pink_noise(n, rng, sr)) * mod_l * 0.18
    out[:, 1] = signal.sosfilt(sos, pink_noise(n, rng, sr)) * mod_r * 0.18

    n_bubbles = int(dur * 2.2 * intensity)
    for _ in range(n_bubbles):
        b_start = rng.uniform(0.1, max(0.2, dur - 0.3))
        b_dur = rng.uniform(0.055, 0.12)
        bn = int(b_dur * sr)
        bt = np.arange(bn) / sr
        f0 = rng.uniform(280, 620)
        f1 = f0 * rng.uniform(1.6, 2.3)
        phase = 2 * np.pi * (f0 * bt + 0.5 * (f1 - f0) / b_dur * bt ** 2)
        b_env = np.sin(np.pi * bt / b_dur) ** 1.5 * np.exp(-bt * 8.0)
        bub = np.sin(phase) * b_env * rng.uniform(0.04, 0.11)
        pan = rng.uniform(0.15, 0.85)
        add_stereo(out, np.column_stack([bub * (1 - pan), bub * pan]), b_start, 1.0, sr)

    fade = min(int(0.8 * sr), n // 4)
    out[:fade] *= np.linspace(0, 1, fade)[:, None]
    out[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return out


def synth_bubble_whoosh(dur=1.6, rng=None, sr=SR):
    """Underwater swimming transition whoosh + rising bubble stream."""
    if rng is None:
        rng = np.random.default_rng(101)
    n = int(dur * sr)
    t = np.arange(n) / sr
    out = np.zeros((n, 2))
    sos = signal.butter(3, [140, 1100], btype="bandpass", fs=sr, output="sos")
    env = np.sin(np.pi * t / dur) ** 1.6
    pan_l = np.cos(np.pi * 0.5 * t / dur)
    pan_r = np.sin(np.pi * 0.5 * t / dur)
    out[:, 0] = signal.sosfilt(sos, pink_noise(n, rng, sr)) * env * pan_l * 0.28
    out[:, 1] = signal.sosfilt(sos, pink_noise(n, rng, sr)) * env * pan_r * 0.28
    for _ in range(24):
        b_start = rng.uniform(0.15, dur - 0.25)
        b_dur = rng.uniform(0.045, 0.095)
        bn = int(b_dur * sr)
        bt = np.arange(bn) / sr
        f0 = rng.uniform(320, 780)
        f1 = f0 * rng.uniform(1.8, 2.5)
        phase = 2 * np.pi * (f0 * bt + 0.5 * (f1 - f0) / b_dur * bt ** 2)
        bub = np.sin(phase) * (np.sin(np.pi * bt / b_dur) ** 1.4) * 0.14
        pan = np.clip(b_start / dur + rng.uniform(-0.15, 0.15), 0.1, 0.9)
        add_stereo(out, np.column_stack([bub * (1 - pan), bub * pan]), b_start, 1.0, sr)
    return out


def synth_coastal_waves(dur, rng, sr=SR):
    """Gentle stereo ocean waves on shore."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    out = np.zeros((n, 2))
    sos = signal.butter(2, [180, 2200], btype="bandpass", fs=sr, output="sos")
    wave_l = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.14 * t)) ** 2
    wave_r = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.14 * t + 0.45)) ** 2
    out[:, 0] = signal.sosfilt(sos, pink_noise(n, rng, sr)) * wave_l * 0.10
    out[:, 1] = signal.sosfilt(sos, pink_noise(n, rng, sr)) * wave_r * 0.10
    fade = min(int(1.0 * sr), n // 4)
    out[:fade] *= np.linspace(0, 1, fade)[:, None]
    out[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return out


def synth_chime_ping(freq=1046.5, dur=0.9, sr=SR):
    """Crisp celebratory sparkle chime."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    s = (0.60 * np.sin(2 * np.pi * freq * t) +
         0.28 * np.sin(2 * np.pi * freq * 1.5 * t) * np.exp(-t * 5.0) +
         0.16 * np.sin(2 * np.pi * freq * 2.0 * t) * np.exp(-t * 6.5))
    env = (1 - np.exp(-t * 180.0)) * np.exp(-t * 4.5)
    sig = s * env * 0.22
    return np.column_stack([sig * 0.92, sig * 1.0])


def synth_whale_call(dur=3.2, sr=SR):
    """Deep underwater whale song vocalization."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    f_curve = 210.0 + 70.0 * np.sin(np.pi * t / dur) - 55.0 * (t / dur)
    phase = 2 * np.pi * np.cumsum(f_curve) / sr
    sig = 0.65 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.10 * np.sin(3 * phase)
    sos = signal.butter(3, 750.0, btype="lowpass", fs=sr, output="sos")
    sig = signal.sosfilt(sos, sig)
    env = np.sin(np.pi * t / dur) ** 1.4
    return np.column_stack([sig * env * 0.14, sig * env * 0.10])


def synth_sad_cello_melody(dur, sr=SR):
    """Emotional legato string/cello melody in D minor."""
    n = int(dur * sr)
    out = np.zeros((n, 2))
    melody = [
        (0.8, 3.2, 293.66), (3.8, 2.8, 349.23), (6.4, 2.4, 329.63), (8.6, 3.0, 293.66),
        (11.4, 2.6, 261.63), (13.8, 2.8, 220.00), (16.4, 2.4, 233.08), (18.6, 2.8, 220.00),
    ]
    for t0, nd, f in melody:
        if t0 >= dur - 0.5:
            break
        nd = min(nd, dur - t0)
        nn = int(nd * sr)
        t = np.arange(nn) / sr
        vib = 1.0 + 0.004 * np.sin(2 * np.pi * 4.8 * t)
        ph = 2 * np.pi * np.cumsum(f * vib) / sr
        tone = 0.55 * np.sin(ph) + 0.28 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph)
        sos = signal.butter(2, 1100.0, btype="lowpass", fs=sr, output="sos")
        tone = signal.sosfilt(sos, tone)
        env = np.sin(np.pi * t / nd) ** 1.2
        add_stereo(out, np.column_stack([tone * env * 0.11, tone * env * 0.13]), t0, 1.0, sr)
    return out


def synth_idea_ding(sr=SR):
    """Bright double chime."""
    out = np.zeros((int(1.2 * sr), 2))
    add_stereo(out, synth_chime_ping(1318.51, 0.75, sr), 0.0, 0.75, sr)
    add_stereo(out, synth_chime_ping(1760.00, 0.95, sr), 0.10, 0.85, sr)
    return out


def synth_cave_wind_and_drips(dur, rng, sr=SR):
    """Eerie cavernous underwater wind + echoing resonant water drips."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    out = np.zeros((n, 2))
    sos = signal.butter(3, [220, 620], btype="bandpass", fs=sr, output="sos")
    mod = 0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t)
    w_l = signal.sosfilt(sos, pink_noise(n, rng, sr)) * mod * 0.09
    w_r = signal.sosfilt(sos, pink_noise(n, rng, sr)) * (1.0 - 0.4 * mod) * 0.09
    out += np.column_stack([w_l, w_r])

    for dt in np.arange(1.2, dur - 1.5, 3.7):
        dt_j = dt + rng.uniform(-0.6, 0.6)
        pan = rng.uniform(0.15, 0.85)
        for delay, amp in [(0.0, 0.16), (0.28, 0.07), (0.56, 0.03)]:
            dn = int(0.08 * sr)
            tt = np.arange(dn) / sr
            f0 = rng.uniform(950, 1350)
            ph = 2 * np.pi * (f0 * tt + 0.5 * 1600.0 * tt ** 2)
            drip = np.sin(ph) * np.exp(-tt * 42.0) * amp
            add_stereo(out, np.column_stack([drip * (1 - pan), drip * pan]), dt_j + delay, 1.0, sr)
    fade = min(int(0.8 * sr), n // 4)
    out[:fade] *= np.linspace(0, 1, fade)[:, None]
    out[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return out


def synth_witch_entrance_boom(dur=2.8, rng=None, sr=SR):
    """Dramatic low sub-drop boom + eerie metallic shimmer."""
    if rng is None:
        rng = np.random.default_rng(77)
    n = int(dur * sr)
    t = np.arange(n) / sr
    f_drop = 38.0 + 75.0 * np.exp(-t * 3.5)
    ph = 2 * np.pi * np.cumsum(f_drop) / sr
    sub = np.sin(ph) * (1 - np.exp(-t * 35.0)) * np.exp(-t * 1.45) * 0.36
    shim = (0.5 * np.sin(2 * np.pi * 554.37 * t) + 0.5 * np.sin(2 * np.pi * 783.99 * t)) * \
           (1 - np.exp(-t * 6.0)) * np.exp(-t * 1.1) * 0.07
    sos = signal.butter(2, [40, 260], btype="bandpass", fs=sr, output="sos")
    rumb = signal.sosfilt(sos, pink_noise(n, rng, sr)) * np.exp(-t * 1.6) * 0.22
    return np.column_stack([sub + shim + rumb, sub - shim * 0.8 + rumb])


def synth_epic_magic_transform(dur=2.7, rng=None, sr=SR):
    """Magical transformation: energy charge-up + harp sparkle + rising bubbles + water splash."""
    if rng is None:
        rng = np.random.default_rng(202)
    n = int(dur * sr)
    out = np.zeros((n, 2))

    cn = int(1.35 * sr)
    ct = np.arange(cn) / sr
    f_sw = 240.0 * (2.0 ** (ct / 0.65))
    ph = 2 * np.pi * np.cumsum(f_sw) / sr
    sw = np.sin(ph) * (ct / 1.35) ** 1.5 * np.exp(-np.maximum(ct - 1.15, 0) * 14.0) * 0.14
    add_stereo(out, np.column_stack([sw, sw * 0.9]), 0.0, 1.0, sr)

    notes = [587.33, 739.99, 880.0, 1108.73, 1174.66, 1318.51, 1479.98, 1760.0, 2217.46, 2349.32]
    for i, f in enumerate(notes):
        t0 = 0.06 + i * 0.105
        ch = synth_chime_ping(f, dur=1.25, sr=sr) * 0.72
        pan = 0.15 + 0.7 * (i / (len(notes) - 1))
        ch[:, 0] *= (1.15 - pan * 0.5)
        ch[:, 1] *= (0.65 + pan * 0.5)
        add_stereo(out, ch, t0, 1.0, sr)

    add_stereo(out, synth_bubble_whoosh(1.1, rng, sr), 0.65, 0.85, sr)

    sn = int(1.15 * sr)
    st = np.arange(sn) / sr
    sos_lo = signal.butter(2, [120, 900], btype="bandpass", fs=sr, output="sos")
    sos_hi = signal.butter(2, [1200, 7500], btype="bandpass", fs=sr, output="sos")
    sp_env_lo = (1 - np.exp(-st * 30.0)) * np.exp(-st * 4.5)
    sp_env_hi = (1 - np.exp(-st * 22.0)) * np.exp(-st * 3.0)
    sp_l = (signal.sosfilt(sos_lo, pink_noise(sn, rng, sr)) * sp_env_lo * 0.28 +
            signal.sosfilt(sos_hi, pink_noise(sn, rng, sr)) * sp_env_hi * 0.24)
    sp_r = (signal.sosfilt(sos_lo, pink_noise(sn, rng, sr)) * sp_env_lo * 0.28 +
            signal.sosfilt(sos_hi, pink_noise(sn, rng, sr)) * sp_env_hi * 0.24)
    add_stereo(out, np.column_stack([sp_l, sp_r]), 1.40, 1.0, sr)
    return out


def synth_seagull_calls(dur=2.6, sr=SR):
    """Distant coastal seagull cries."""
    n = int(dur * sr)
    out = np.zeros((n, 2))
    calls = [(0.15, 0.42, 2350, 1550, 0.25), (0.68, 0.38, 2200, 1400, 0.28), (1.35, 0.45, 2500, 1650, 0.72)]
    for t0, cd, f_hi, f_lo, pan in calls:
        cn = int(cd * sr)
        t = np.arange(cn) / sr
        fc = f_lo + (f_hi - f_lo) * np.sin(np.pi * (t / cd) ** 0.65)
        ph = 2 * np.pi * np.cumsum(fc) / sr
        cry = (0.7 * np.sin(ph) + 0.3 * np.sin(2 * ph)) * (np.sin(np.pi * t / cd) ** 1.3) * 0.065
        add_stereo(out, np.column_stack([cry * (1 - pan), cry * pan]), t0, 1.0, sr)
    return out


def synth_toxic_bubbling(dur, rng, sr=SR):
    """Ominous chemical bubbling & low industrial hum."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    out = np.zeros((n, 2))
    hum = (0.6 * np.sin(2 * np.pi * 60.0 * t) + 0.4 * np.sin(2 * np.pi * 120.0 * t)) * 0.045
    out[:, 0] += hum
    out[:, 1] += hum
    for _ in range(int(dur * 3.0)):
        bt0 = rng.uniform(0.1, max(0.2, dur - 0.25))
        bd = rng.uniform(0.06, 0.13)
        bn = int(bd * sr)
        tt = np.arange(bn) / sr
        f0 = rng.uniform(160, 360)
        f1 = f0 * rng.uniform(1.4, 2.0)
        ph = 2 * np.pi * (f0 * tt + 0.5 * (f1 - f0) / bd * tt ** 2)
        bub = np.sin(ph) * (np.sin(np.pi * tt / bd) ** 1.4) * 0.085
        pan = rng.uniform(0.2, 0.8)
        add_stereo(out, np.column_stack([bub * (1 - pan), bub * pan]), bt0, 1.0, sr)
    fade = min(int(0.8 * sr), n // 4)
    out[:fade] *= np.linspace(0, 1, fade)[:, None]
    out[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return out


def synth_cinematic_braaam(dur=2.4, sr=SR):
    """Dramatic cinematic shock brass/sub BRAAAM sting."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    s = np.zeros(n)
    for f, a in [(55.0, 0.45), (110.0, 0.35), (155.56, 0.20), (220.0, 0.15), (311.13, 0.08)]:
        s += a * np.sin(2 * np.pi * f * t)
    s = np.tanh(s * 1.8)
    sos = signal.butter(2, 650.0, btype="lowpass", fs=sr, output="sos")
    s = signal.sosfilt(sos, s)
    env = (1 - np.exp(-t * 25.0)) * np.exp(-t * 1.35)
    sig = s * env * 0.28
    return np.column_stack([sig, sig])


def synth_dun_dun_accent(sr=SR):
    """Short dramatic double-hit shock accent."""
    out = np.zeros((int(1.6 * sr), 2))
    for t0, f, amp in [(0.0, 130.81, 0.24), (0.22, 98.00, 0.28)]:
        nn = int(1.1 * sr)
        t = np.arange(nn) / sr
        hit = (0.6 * np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 1.5 * t) +
               0.15 * np.sin(2 * np.pi * f * 2.0 * t)) * (1 - np.exp(-t * 60.0)) * np.exp(-t * 3.8)
        add_stereo(out, np.column_stack([hit * amp, hit * amp]), t0, 1.0, sr)
    return out


def synth_heartbeat_tension(dur, sr=SR):
    """Subtle dramatic heartbeat pulse."""
    n = int(dur * sr)
    out = np.zeros((n, 2))
    period = 0.85
    t_cur = 0.1
    while t_cur < dur - 0.4:
        for off, f, amp in [(0.0, 58.0, 0.20), (0.20, 48.0, 0.14)]:
            hn = int(0.18 * sr)
            t = np.arange(hn) / sr
            beat = np.sin(2 * np.pi * f * t * np.exp(-t * 3.0)) * np.exp(-t * 20.0) * amp
            add_stereo(out, np.column_stack([beat, beat]), t_cur + off, 1.0, sr)
        t_cur += period
    fade = min(int(0.6 * sr), n // 4)
    out[:fade] *= np.linspace(0, 1, fade)[:, None]
    out[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return out


def synth_whoosh_stab(dur=0.65, freq=1046.5, rng=None, sr=SR):
    """Crisp rising air-whoosh into a bright chime stab."""
    if rng is None:
        rng = np.random.default_rng(88)
    n = int((dur + 0.8) * sr)
    out = np.zeros((n, 2))
    wn = int(dur * sr)
    wt = np.arange(wn) / sr
    sos = signal.butter(2, [600, 4500], btype="bandpass", fs=sr, output="sos")
    env = (wt / dur) ** 2.2 * np.exp(-np.maximum(wt - dur * 0.85, 0) * 35.0)
    w_l = signal.sosfilt(sos, pink_noise(wn, rng, sr)) * env * 0.18
    w_r = signal.sosfilt(sos, pink_noise(wn, rng, sr)) * env * 0.18
    add_stereo(out, np.column_stack([w_l, w_r]), 0.0, 1.0, sr)
    add_stereo(out, synth_chime_ping(freq, 0.95, sr), dur * 0.82, 0.90, sr)
    return out


def synth_party_popper_and_cheer(dur=2.6, rng=None, sr=SR):
    """Party popper pop + sparkling confetti shimmer + crowd cheer/applause."""
    if rng is None:
        rng = np.random.default_rng(505)
    n = int(dur * sr)
    out = np.zeros((n, 2))
    pn = int(0.14 * sr)
    pt = np.arange(pn) / sr
    pop_thump = np.sin(2 * np.pi * (180.0 * np.exp(-pt * 28.0)) * pt) * np.exp(-pt * 30.0) * 0.32
    sos_pop = signal.butter(2, [900, 6500], btype="bandpass", fs=sr, output="sos")
    pop_crack = signal.sosfilt(sos_pop, rng.standard_normal(pn)) * np.exp(-pt * 45.0) * 0.25
    add_stereo(out, np.column_stack([pop_thump + pop_crack, pop_thump + pop_crack]), 0.02, 1.0, sr)

    notes = [523.25, 659.25, 783.99, 1046.5, 1318.51, 1567.98, 2093.0]
    for i, f in enumerate(notes):
        t0 = 0.05 + i * 0.055
        ch = synth_chime_ping(f, 1.1, sr) * 0.60
        pan = 0.2 + 0.6 * (i / (len(notes) - 1))
        ch[:, 0] *= (1.15 - pan * 0.45)
        ch[:, 1] *= (0.7 + pan * 0.45)
        add_stereo(out, ch, t0, 1.0, sr)

    t = np.arange(n) / sr
    sos_ap = signal.butter(2, [650, 4200], btype="bandpass", fs=sr, output="sos")
    env = (1 - np.exp(-t * 10.0)) * np.exp(-np.maximum(t - 0.9, 0) * 1.4)
    clap_l = signal.sosfilt(sos_ap, pink_noise(n, rng, sr)) * (0.65 + 0.35 * np.abs(np.sin(2 * np.pi * 7.2 * t))) * env * 0.18
    clap_r = signal.sosfilt(sos_ap, pink_noise(n, rng, sr)) * (0.65 + 0.35 * np.abs(np.sin(2 * np.pi * 6.8 * t + 0.9))) * env * 0.18
    out += np.column_stack([clap_l, clap_r])
    return out


def synth_fireworks_finale(dur=3.8, rng=None, sr=SR):
    """Festive New Year fireworks bursts + applause."""
    if rng is None:
        rng = np.random.default_rng(2027)
    n = int(dur * sr)
    out = np.zeros((n, 2))
    bursts = [(0.25, 0.25, 0.95), (0.85, 0.78, 1.0), (1.45, 0.48, 0.85)]
    for bt0, pan, scale in bursts:
        bn = int(0.85 * sr)
        t = np.arange(bn) / sr
        boom = np.sin(2 * np.pi * (68.0 * np.exp(-t * 4.5)) * t) * np.exp(-t * 5.2) * 0.26 * scale
        sos_cr = signal.butter(2, [1800, 9000], btype="bandpass", fs=sr, output="sos")
        raw_cr = rng.standard_normal(bn)
        mask = (rng.random(bn) > 0.992).astype(float)
        crackle = signal.sosfilt(sos_cr, raw_cr * (0.35 + 2.2 * mask)) * (1 - np.exp(-t * 45.0)) * np.exp(-t * 3.4) * 0.22 * scale
        burst_sig = boom + crackle
        add_stereo(out, np.column_stack([burst_sig * (1 - pan * 0.5), burst_sig * (0.5 + pan * 0.5)]), bt0, 1.0, sr)

    add_stereo(out, synth_party_popper_and_cheer(dur, rng, sr), 0.0, 1.05, sr)
    return out


def synth_siiq_stage_bgm_v2(dur, rng, sr=SR):
    """Upbeat 116 BPM stage anthem (C -> G -> Am -> F)."""
    n = int(dur * sr)
    out = np.zeros((n, 2))
    beat = 60.0 / 116.0
    bar = beat * 4.0
    chords = [
        ([261.63, 329.63, 392.00, 523.25], 130.81, [523.25, 659.25, 783.99, 659.25]),
        ([246.94, 293.66, 392.00, 493.88], 98.00,  [587.33, 783.99, 659.25, 587.33]),
        ([220.00, 261.63, 329.63, 440.00], 110.00, [523.25, 659.25, 587.33, 523.25]),
        ([174.61, 261.63, 349.23, 440.00], 87.31,  [440.00, 523.25, 659.25, 783.99]),
    ]
    t_cur = 0.0
    bar_idx = 0
    while t_cur < dur - 0.5:
        c_freqs, bass_f, lead_notes = chords[bar_idx % len(chords)]
        seg_dur = min(bar + 0.15, dur - t_cur)

        pad = synth_pad_chord(c_freqs, seg_dur, sr=sr, brightness=2800.0, detune=0.0035, attack=0.12, release=0.35)
        add_stereo(out, pad, t_cur, 0.24, sr)

        for step, lf in enumerate(lead_notes):
            lt0 = t_cur + step * beat
            if lt0 >= dur - 0.2:
                break
            ln = int(0.42 * sr)
            lt = np.arange(ln) / sr
            mel = (0.65 * np.sin(2 * np.pi * lf * lt) +
                   0.25 * np.sin(2 * np.pi * lf * 2 * lt) * np.exp(-lt * 6.0)) * np.exp(-lt * 7.5)
            pan = 0.35 if step % 2 == 0 else 0.65
            add_stereo(out, np.column_stack([mel * (1 - pan), mel * pan]), lt0, 0.11, sr)

        for b_i in range(4):
            bt0 = t_cur + b_i * beat
            if bt0 >= dur - 0.15:
                break
            if b_i in (0, 2):
                kn = int(0.14 * sr)
                kt = np.arange(kn) / sr
                kick = np.sin(2 * np.pi * (48.0 + 95.0 * np.exp(-kt * 32.0)) * kt) * np.exp(-kt * 16.0) * 0.18
                add_stereo(out, np.column_stack([kick, kick]), bt0, 1.0, sr)
            else:
                cn = int(0.08 * sr)
                ct = np.arange(cn) / sr
                sos_cl = signal.butter(2, [1100, 4500], btype="bandpass", fs=sr, output="sos")
                clap = signal.sosfilt(sos_cl, rng.standard_normal(cn)) * np.exp(-ct * 42.0) * 0.08
                add_stereo(out, np.column_stack([clap, clap]), bt0, 1.0, sr)

        for b_off in (0.5, 1.5, 2.5, 3.5):
            st0 = t_cur + b_off * beat
            if st0 >= dur - 0.1:
                break
            sn = int(0.045 * sr)
            st_arr = np.arange(sn) / sr
            sos_sh = signal.butter(2, [5500, 11000], btype="bandpass", fs=sr, output="sos")
            sh = signal.sosfilt(sos_sh, rng.standard_normal(sn)) * np.exp(-st_arr * 65.0) * 0.04
            add_stereo(out, np.column_stack([sh, sh]), st0, 1.0, sr)

        for b_off in (0.0, 1.5, 2.0):
            bt0 = t_cur + b_off * beat
            if bt0 >= dur - 0.25:
                break
            bn = int(0.45 * sr)
            bt = np.arange(bn) / sr
            bass = np.sin(2 * np.pi * bass_f * bt) * (1 - np.exp(-bt * 45)) * np.exp(-bt * 5.0) * 0.16
            add_stereo(out, np.column_stack([bass, bass]), bt0, 1.0, sr)

        t_cur += bar
        bar_idx += 1

    fi = min(int(0.6 * sr), n // 4)
    fo = min(int(2.4 * sr), n // 3)
    out[:fi] *= np.linspace(0, 1, fi)[:, None]
    out[-fo:] *= np.linspace(1, 0, fo)[:, None]
    return out


def synth_mystical_gong(dur=3.5, sr=SR):
    """Deep mysterious temple gong toll."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    freqs = [110.0, 162.0, 238.0, 311.0, 445.0, 612.0]
    amps = [0.42, 0.28, 0.20, 0.14, 0.09, 0.05]
    s = np.zeros(n)
    for f, a in zip(freqs, amps):
        s += a * np.sin(2 * np.pi * f * t + 0.3 * np.sin(2 * np.pi * 2.5 * t)) * np.exp(-t * (0.85 + f / 400.0))
    sig = s * (1 - np.exp(-t * 45.0)) * 0.24
    return np.column_stack([sig * 0.95, sig * 1.0])


def synth_funny_boing_pop(sr=SR):
    """Comedic cartoon elastic boing micro-accent."""
    dur = 0.55
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = 240.0 + 280.0 * (1 - np.exp(-t * 9.0)) + 45.0 * np.sin(2 * np.pi * 24.0 * t) * np.exp(-t * 5.0)
    ph = 2 * np.pi * np.cumsum(f) / sr
    sig = (0.75 * np.sin(ph) + 0.25 * np.sin(2 * ph)) * (1 - np.exp(-t * 90.0)) * np.exp(-t * 6.5) * 0.20
    return np.column_stack([sig * 0.9, sig])


def synth_potion_glug(rng, sr=SR):
    """Subtle 4-bubble cauldron glug micro-SFX."""
    out = np.zeros((int(0.8 * sr), 2))
    for k in range(4):
        t0 = k * 0.14 + rng.uniform(0.0, 0.03)
        bd = rng.uniform(0.06, 0.095)
        bn = int(bd * sr)
        tt = np.arange(bn) / sr
        f0 = rng.uniform(220, 420)
        f1 = f0 * 2.1
        ph = 2 * np.pi * (f0 * tt + 0.5 * (f1 - f0) / bd * tt ** 2)
        bub = np.sin(ph) * (np.sin(np.pi * tt / bd) ** 1.4) * 0.16
        pan = 0.35 + 0.30 * (k / 3.0)
        add_stereo(out, np.column_stack([bub * (1 - pan), bub * pan]), t0, 1.0, sr)
    return out


def synth_soft_magic_sparkle(sr=SR):
    """Delicate 3-note magic wand twinkle."""
    out = np.zeros((int(1.0 * sr), 2))
    for i, f in enumerate([1174.66, 1567.98, 2093.0]):
        add_stereo(out, synth_chime_ping(f, 0.75, sr), i * 0.08, 0.45, sr)
    return out


def synth_sad_sonar_ping(sr=SR):
    """Distant melancholic underwater sonar bell ping."""
    dur = 2.2
    n = int(dur * sr)
    t = np.arange(n) / sr
    s = (0.7 * np.sin(2 * np.pi * 523.25 * t) + 0.3 * np.sin(2 * np.pi * 392.0 * t)) * \
        (1 - np.exp(-t * 60.0)) * np.exp(-t * 1.9) * 0.12
    return np.column_stack([s * 0.85, s])


def synth_eerie_creak(dur=1.4, sr=SR):
    """Creepy abandoned-lair creaking door / eerie groan."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    rate = 18.0 + 14.0 * np.sin(np.pi * t / dur)
    ph = 2 * np.pi * np.cumsum(rate) / sr
    creak = np.sin(ph + 2.5 * np.sin(2 * np.pi * 420.0 * t)) * (np.sin(np.pi * t / dur) ** 1.3)
    sos = signal.butter(3, [320, 1800], btype="bandpass", fs=sr, output="sos")
    creak = signal.sosfilt(sos, creak) * 0.14
    return np.column_stack([creak * 1.0, creak * 0.7])


def synth_question_pluck(sr=SR):
    """Curious upward two-note marimba/harp pluck."""
    out = np.zeros((int(0.85 * sr), 2))
    for t0, f in [(0.0, 587.33), (0.16, 783.99)]:
        nn = int(0.55 * sr)
        t = np.arange(nn) / sr
        p = (0.75 * np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * f * 2 * t)) * np.exp(-t * 9.0) * 0.16
        add_stereo(out, np.column_stack([p * 0.9, p]), t0, 1.0, sr)
    return out


def synth_footsteps_approach(n_steps=5, step_gap=0.28, rng=None, sr=SR):
    """Crisp footsteps walking over concrete/gravel."""
    if rng is None:
        rng = np.random.default_rng(111)
    dur = n_steps * step_gap + 0.3
    out = np.zeros((int(dur * sr), 2))
    sos_th = signal.butter(2, [80, 380], btype="bandpass", fs=sr, output="sos")
    sos_gr = signal.butter(2, [1400, 5200], btype="bandpass", fs=sr, output="sos")
    for k in range(n_steps):
        t0 = k * step_gap + rng.uniform(-0.02, 0.02)
        sn = int(0.11 * sr)
        t = np.arange(sn) / sr
        env = (1 - np.exp(-t * 140.0)) * np.exp(-t * 36.0)
        thump = signal.sosfilt(sos_th, rng.standard_normal(sn)) * env * 0.30
        grit = signal.sosfilt(sos_gr, rng.standard_normal(sn)) * env * 0.14
        step = (thump + grit) * (0.65 + 0.35 * (k / max(1, n_steps - 1)))
        pan = 0.35 + 0.30 * (k % 2)
        add_stereo(out, np.column_stack([step * (1 - pan), step * pan]), t0, 1.0, sr)
    return out


def synth_pipe_pour_splash(dur=1.9, rng=None, sr=SR):
    """Wastewater pouring from a pipe into the ocean."""
    if rng is None:
        rng = np.random.default_rng(112)
    n = int(dur * sr)
    t = np.arange(n) / sr
    sos = signal.butter(3, [400, 3200], btype="bandpass", fs=sr, output="sos")
    env = np.sin(np.pi * t / dur) ** 1.2
    mod = 0.75 + 0.25 * np.sin(2 * np.pi * 8.5 * t)
    pour_l = signal.sosfilt(sos, pink_noise(n, rng, sr)) * env * mod * 0.14
    pour_r = signal.sosfilt(sos, pink_noise(n, rng, sr)) * env * mod * 0.14
    return np.column_stack([pour_l, pour_r])


def synth_acid_sizzle(dur=1.6, rng=None, sr=SR):
    """Chemical/acid corrosive sizzle."""
    if rng is None:
        rng = np.random.default_rng(113)
    n = int(dur * sr)
    t = np.arange(n) / sr
    sos = signal.butter(3, [2600, 9200], btype="bandpass", fs=sr, output="sos")
    env = (1 - np.exp(-t * 14.0)) * np.exp(-np.maximum(t - 0.5, 0) * 2.2)
    sz_l = signal.sosfilt(sos, rng.standard_normal(n)) * env * 0.10
    sz_r = signal.sosfilt(sos, rng.standard_normal(n)) * env * 0.10
    return np.column_stack([sz_l, sz_r])


def synth_clean_water_stream(dur=2.8, rng=None, sr=SR):
    """Refreshing clean bubbling stream + gentle bright chimes."""
    if rng is None:
        rng = np.random.default_rng(114)
    n = int(dur * sr)
    t = np.arange(n) / sr
    sos = signal.butter(2, [900, 4800], btype="bandpass", fs=sr, output="sos")
    env = np.sin(np.pi * t / dur) ** 1.4
    out = np.column_stack([
        signal.sosfilt(sos, pink_noise(n, rng, sr)) * env * 0.08,
        signal.sosfilt(sos, pink_noise(n, rng, sr)) * env * 0.08,
    ])
    for i, f in enumerate([1046.5, 1318.5, 1568.0, 2093.0]):
        add_stereo(out, synth_chime_ping(f, 0.7, sr), 0.15 + i * 0.14, 0.35, sr)
    return out


def synth_tech_innovation_sparkle(sr=SR):
    """Crisp futuristic rising synth-blip sparkle."""
    out = np.zeros((int(1.2 * sr), 2))
    for i, f in enumerate([880.0, 1174.66, 1567.98, 1760.0, 2349.32]):
        t0 = i * 0.065
        nn = int(0.35 * sr)
        t = np.arange(nn) / sr
        blip = (0.7 * np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 2 * t)) * np.exp(-t * 14.0) * 0.12
        pan = 0.25 + 0.5 * (i / 4.0)
        add_stereo(out, np.column_stack([blip * (1 - pan), blip * pan]), t0, 1.0, sr)
    return out
