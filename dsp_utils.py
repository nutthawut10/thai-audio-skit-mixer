"""Core DSP utilities for voice cleanup, timbre matching, mixing, and EBU R128 mastering."""

import json
import os
import subprocess
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import gaussian_filter1d

SR = 48000


def biquad_peaking(fc, gain_db, q, sr=SR):
    """Design a peaking EQ biquad filter."""
    amp = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * fc / sr
    alpha = np.sin(w0) / (2 * q)
    b0 = 1 + alpha * amp
    b1 = -2 * np.cos(w0)
    b2 = 1 - alpha * amp
    a0 = 1 + alpha / amp
    a1 = -2 * np.cos(w0)
    a2 = 1 - alpha / amp
    return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0


def biquad_highshelf(fc, gain_db, slope=0.8, sr=SR):
    """Design a high-shelf EQ biquad filter."""
    amp = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * fc / sr
    alpha = np.sin(w0) / 2 * np.sqrt((amp + 1 / amp) * (1 / slope - 1) + 2)
    cw = np.cos(w0)
    sa = 2 * np.sqrt(amp) * alpha
    b0 = amp * ((amp + 1) + (amp - 1) * cw + sa)
    b1 = -2 * amp * ((amp - 1) + (amp + 1) * cw)
    b2 = amp * ((amp + 1) + (amp - 1) * cw - sa)
    a0 = (amp + 1) - (amp - 1) * cw + sa
    a1 = 2 * ((amp - 1) - (amp + 1) * cw)
    a2 = (amp + 1) - (amp - 1) * cw - sa
    return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0


def spectral_denoise(y, sr=SR, prop_decrease=0.78):
    """Gentle STFT Wiener-style stationary noise reduction using quietest 12% of frames."""
    n_fft = 2048
    hop = 512
    _, _, z_spec = signal.stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mag = np.abs(z_spec)
    power = mag ** 2

    frame_energy = np.mean(power, axis=0)
    thresh = np.percentile(frame_energy, 12)
    noise_frames = power[:, frame_energy <= thresh]
    noise_psd = np.median(noise_frames, axis=1, keepdims=True) * 1.45

    kernel = np.array([[0.2, 0.6, 0.2]])
    smooth_power = signal.convolve2d(power, kernel, mode="same", boundary="symm")

    snr = np.maximum(smooth_power - noise_psd, 0.0) / (smooth_power + 1e-12)
    gain = (1.0 - prop_decrease) + prop_decrease * (snr ** 0.75)
    gain = signal.convolve2d(gain, np.ones((3, 3)) / 9.0, mode="same", boundary="symm")
    gain = np.clip(gain, 0.16, 1.0)

    _, y_clean = signal.istft(z_spec * gain, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    return y_clean[:len(y)]


def de_ess(y, sr=SR, thresh_db=-24.0, max_red_db=4.5):
    """Split-band dynamic de-esser targeting 5.5 kHz - 9.5 kHz sibilance."""
    sos_bp = signal.butter(4, [5500, 9500], btype="bandpass", fs=sr, output="sos")
    sib = signal.sosfiltfilt(sos_bp, y)
    win = int(sr * 0.006)
    env = np.sqrt(signal.convolve(sib ** 2, np.ones(win) / win, mode="same") + 1e-12)
    env_db = 20 * np.log10(env + 1e-12)
    over = np.maximum(env_db - thresh_db, 0.0)
    red_db = np.minimum(over * 0.65, max_red_db)
    gain = 10 ** (-red_db / 20.0)
    return y - sib * (1.0 - gain)


def vocal_eq_and_cleanup(y, sr=SR):
    """Full studio voice cleanup chain: HPF, spectral NR, de-mud/presence/air EQ, de-esser."""
    y = y * 0.85
    sos_hp = signal.butter(4, 85.0, btype="highpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos_hp, y)
    y = spectral_denoise(y, sr=sr, prop_decrease=0.78)

    b1, a1 = biquad_peaking(300.0, -2.5, 1.1, sr)
    b2, a2 = biquad_peaking(3200.0, +2.2, 1.0, sr)
    b3, a3 = biquad_highshelf(9500.0, +1.5, 0.8, sr)
    y = signal.lfilter(b1, a1, y)
    y = signal.lfilter(b2, a2, y)
    y = signal.lfilter(b3, a3, y)

    return de_ess(y, sr=sr, thresh_db=-24.0, max_red_db=4.5)


def active_rms_db(seg, sr=SR):
    """Compute RMS dB over active frames (top 60% energy) so pauses do not skew leveling."""
    hop = int(sr * 0.02)
    if len(seg) < hop * 2:
        return 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-12)
    n = len(seg) // hop
    frames = seg[:n * hop].reshape(n, hop)
    energy = np.mean(frames ** 2, axis=1)
    cutoff = np.percentile(energy, 40)
    active = energy[energy >= cutoff]
    if len(active) == 0:
        active = energy
    return 10 * np.log10(np.mean(active) + 1e-12)


def make_witch_reverb_ir(sr=SR, duration=0.55):
    """Create a dark, mystical stereo cave impulse response."""
    rng = np.random.default_rng(42)
    n = int(sr * duration)
    t = np.arange(n) / sr
    ir = np.zeros((n, 2), dtype=np.float64)
    for delay_ms, amp, pan in [(18, 0.35, 0.3), (34, 0.28, 0.7), (53, 0.22, 0.25), (79, 0.18, 0.75)]:
        idx = int(delay_ms * sr / 1000)
        if idx < n:
            ir[idx, 0] += amp * (1 - pan)
            ir[idx, 1] += amp * pan
    decay = np.exp(-t * 4.8)
    for ch in range(2):
        noise = rng.standard_normal(n) * decay * 0.14
        sos_lp = signal.butter(2, 3200.0, btype="lowpass", fs=sr, output="sos")
        ir[:, ch] += signal.sosfilt(sos_lp, noise)
    ir[:int(0.012 * sr)] *= np.linspace(0, 1, int(0.012 * sr))[:, None]
    return ir


def soft_compressor(y, sr=SR, thresh_db=-16.5, ratio=2.8, attack_ms=10.0, release_ms=130.0):
    """Smooth stereo-linked RMS vocal compressor."""
    mono = np.mean(np.abs(y), axis=1) if y.ndim == 2 else np.abs(y)
    chunk = int(sr * 0.002)
    n_chunks = int(np.ceil(len(mono) / chunk))
    env_c = np.zeros(n_chunks)
    att_c = np.exp(-chunk / (sr * attack_ms / 1000.0))
    rel_c = np.exp(-chunk / (sr * release_ms / 1000.0))
    cur = 0.0
    for i in range(n_chunks):
        val = np.sqrt(np.mean(mono[i * chunk:(i + 1) * chunk] ** 2))
        if val > cur:
            cur = att_c * cur + (1 - att_c) * val
        else:
            cur = rel_c * cur + (1 - rel_c) * val
        env_c[i] = cur
    env = np.interp(np.arange(len(mono)), np.arange(n_chunks) * chunk, env_c)
    env_db = 20 * np.log10(env + 1e-12)
    over = np.maximum(env_db - thresh_db, 0.0)
    gr_db = over * (1.0 - 1.0 / ratio)
    gain = 10 ** (-gr_db / 20.0)
    if y.ndim == 2:
        return y * gain[:, None]
    return y * gain


def pink_noise(n, rng, sr=SR):
    """Generate pink noise via 1/f spectral shaping."""
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    spec = np.fft.rfft(white)
    scale = 1.0 / np.maximum(freqs, 20.0) ** 0.5
    scale[0] = 0.0
    out = np.fft.irfft(spec * scale, n=n)
    return out / (np.std(out) + 1e-12)


def add_stereo(buf, clip, start_s, gain=1.0, sr=SR):
    """Mix a stereo clip into stereo buffer at start_s."""
    idx = int(start_s * sr)
    if idx >= len(buf) or idx + len(clip) <= 0:
        return
    src_start = max(0, -idx)
    dst_start = max(0, idx)
    length = min(len(clip) - src_start, len(buf) - dst_start)
    if length > 0:
        buf[dst_start:dst_start + length] += clip[src_start:src_start + length] * gain


def trim_silence(y, thresh=0.015, pad_s=0.04, sr=SR):
    """Trim leading and trailing silence from a mono waveform."""
    idx = np.where(np.abs(y) > thresh)[0]
    if len(idx) == 0:
        return y
    i0 = max(0, idx[0] - int(pad_s * sr))
    i1 = min(len(y), idx[-1] + int(pad_s * sr))
    return y[i0:i1]


def carve_bgm_vocal_pocket(bgm_st, sr=SR):
    """Dip 2.5 kHz on BGM by -3.5 dB so instrumental frequencies do not mask Thai speech."""
    b, a = biquad_peaking(2500.0, -3.5, 0.9, sr)
    out = bgm_st.copy()
    out[:, 0] = signal.lfilter(b, a, out[:, 0])
    out[:, 1] = signal.lfilter(b, a, out[:, 1])
    return out


def compute_voiced_ltas(y, sr=SR, n_fft=2048):
    """Compute smoothed Long-Term Average Spectrum over active voiced frames."""
    _, _, z_spec = signal.stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft // 2, window="hann")
    mag = np.abs(z_spec)
    frame_e = np.mean(mag ** 2, axis=0)
    active = mag[:, frame_e >= np.percentile(frame_e, 45)]
    ltas = np.mean(active, axis=1) + 1e-8
    ltas_smooth = gaussian_filter1d(np.log(ltas), sigma=5.0)
    return np.exp(ltas_smooth)


def match_witch_timbre_clarity_protected(src_y, ref_y, sr=SR, strength=0.58):
    """Transfer chest/vocal-tract formants (150Hz-2.4kHz) while preserving Thai consonant clarity."""
    n_fft = 2048
    ltas_ref = compute_voiced_ltas(ref_y, sr=sr, n_fft=n_fft)
    ltas_src = compute_voiced_ltas(src_y, sr=sr, n_fft=n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    ratio = ltas_ref / (ltas_src + 1e-8)
    mid_mask = (freqs >= 300) & (freqs <= 2500)
    ratio /= np.median(ratio[mid_mask])
    ratio_db = np.clip(20 * np.log10(ratio + 1e-8), -8.0, +8.0)

    weight = np.full_like(freqs, strength)
    weight[freqs < 120] = 0.0
    weight[freqs > 2600] = strength * 0.30
    transfer = 10 ** ((ratio_db * weight) / 20.0)

    _, _, z_spec = signal.stft(src_y, fs=sr, nperseg=n_fft, noverlap=n_fft // 2, window="hann")
    _, y_out = signal.istft(z_spec * transfer[:, None], fs=sr, nperseg=n_fft, noverlap=n_fft // 2, window="hann")
    return y_out[:len(src_y)]


def crisp_witch_eq(y, sr=SR):
    """Balanced clarity + natural warmth EQ for Thai TTS voice matching."""
    sos_hp = signal.butter(4, 95.0, btype="highpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos_hp, y)
    b1, a1 = biquad_peaking(260.0, -1.8, 1.0, sr)
    b2, a2 = biquad_peaking(3100.0, +2.8, 1.0, sr)
    b3, a3 = biquad_highshelf(7200.0, +1.6, 0.8, sr)
    y = signal.lfilter(b1, a1, y)
    y = signal.lfilter(b2, a2, y)
    y = signal.lfilter(b3, a3, y)
    return y


def load_sfx_slice(sfx_dir, filename, t0, t1, target_rms_db=-17.0, fade_in_s=0.15, fade_out_s=0.25, sr=SR):
    """Load an optional external WAV slice from sfx_dir; returns silence if the asset is not provided."""
    path = os.path.join(sfx_dir, filename)
    dur_samples = max(1, int((t1 - t0) * sr))
    if not os.path.exists(path):
        return np.zeros((dur_samples, 2), dtype=np.float64)

    y, file_sr = sf.read(path)
    if file_sr != sr:
        raise ValueError(f"Expected {sr} Hz WAV for {filename}, got {file_sr} Hz")
    if y.ndim == 1:
        y = np.column_stack([y, y])
    i0 = int(t0 * sr)
    i1 = min(len(y), int(t1 * sr))
    seg = y[i0:i1].copy()

    cur_rms = active_rms_db(np.mean(seg, axis=1), sr)
    seg *= 10 ** ((target_rms_db - cur_rms) / 20.0)

    fi = min(int(fade_in_s * sr), len(seg) // 3)
    fo = min(int(fade_out_s * sr), len(seg) // 3)
    if fi > 0:
        seg[:fi] *= np.linspace(0, 1, fi)[:, None]
    if fo > 0:
        seg[-fo:] *= np.linspace(1, 0, fo)[:, None]
    return seg


def run_ffmpeg_loudnorm(in_wav, out_file, codec_args, sr=SR):
    """2-pass EBU R128 loudness normalization to -14.0 LUFS / -1.0 dBTP."""
    cmd1 = [
        "ffmpeg", "-y", "-i", in_wav,
        "-af", "loudnorm=I=-14:TP=-1.0:LRA=7:print_format=json",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd1, capture_output=True, text=True, check=True)
    stderr = res.stderr
    j_start = stderr.rfind("{")
    j_end = stderr.rfind("}") + 1
    stats = json.loads(stderr[j_start:j_end])

    ln_filter = (
        f"loudnorm=I=-14:TP=-1.0:LRA=7:linear=true:"
        f"measured_I={stats['input_i']}:"
        f"measured_LRA={stats['input_lra']}:"
        f"measured_TP={stats['input_tp']}:"
        f"measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}"
    )
    cmd2 = ["ffmpeg", "-y", "-i", in_wav, "-af", ln_filter, "-ar", str(sr)] + codec_args + [out_file]
    subprocess.run(cmd2, capture_output=True, text=True, check=True)
    return stats
