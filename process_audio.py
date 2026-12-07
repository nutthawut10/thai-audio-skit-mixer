"""
Thai Audio Skit Mixer (v11 Production Pipeline)

Automated audio editing, vocal restoration, Thai TTS voice-timbre matching,
procedural stereo SFX/BGM synthesis, sidechain auto-ducking, and 2-pass
EBU R128 loudness mastering (-14.0 LUFS / -1.0 dBTP).
"""

import argparse
import os
import subprocess
import numpy as np
import soundfile as sf
import librosa
from gtts import gTTS
from scipy import signal

from dsp_utils import (
    SR,
    active_rms_db,
    add_stereo,
    carve_bgm_vocal_pocket,
    crisp_witch_eq,
    load_sfx_slice,
    make_witch_reverb_ir,
    match_witch_timbre_clarity_protected,
    run_ffmpeg_loudnorm,
    soft_compressor,
    trim_silence,
    vocal_eq_and_cleanup,
)
from sfx_synth import (
    synth_acid_sizzle,
    synth_bubble_whoosh,
    synth_cave_wind_and_drips,
    synth_chime_ping,
    synth_cinematic_braaam,
    synth_clean_water_stream,
    synth_coastal_waves,
    synth_dun_dun_accent,
    synth_eerie_creak,
    synth_epic_magic_transform,
    synth_fireworks_finale,
    synth_footsteps_approach,
    synth_funny_boing_pop,
    synth_heartbeat_tension,
    synth_idea_ding,
    synth_mystical_gong,
    synth_pad_chord,
    synth_party_popper_and_cheer,
    synth_pipe_pour_splash,
    synth_potion_glug,
    synth_question_pluck,
    synth_sad_cello_melody,
    synth_sad_sonar_ping,
    synth_seagull_calls,
    synth_siiq_stage_bgm_v2,
    synth_soft_magic_sparkle,
    synth_tech_innovation_sparkle,
    synth_toxic_bubbling,
    synth_underwater_ambience,
    synth_whale_call,
    synth_whoosh_stab,
    synth_witch_entrance_boom,
)

# ==============================================================================
# VERIFIED EDIT DECISION LIST (EDL)
# Each entry: (start_s, end_s, gap_before_s, scene, role, tag)
# ==============================================================================
SEGMENTS = [
    # --- SCENE 1: UNDERWATER TRAGEDY ---
    (6.820, 12.460, 0.80, 1, "loud",   "s1_cry_family"),
    (12.720, 14.840, 0.28, 1, "normal", "s1_male_agree"),
    (15.100, 21.540, 0.30, 1, "normal", "s1_sea_creatures"),
    (21.940, 26.060, 0.35, 1, "normal", "s1_suggest_witch"),
    (26.820, 28.880, 0.38, 1, "loud",   "s1_lets_go"),

    # --- SCENE 2: SQUID WITCH'S LAIR ---
    (31.480, 33.700, 1.50, 2, "normal", "s2_arrive_lair"),
    (34.220, 36.800, 0.35, 2, "normal", "s2_go_inside"),
    (38.020, 42.900, 0.70, 2, "witch",  "s2_witch_1"),
    (43.160, 45.100, 0.28, 2, "witch",  "s2_witch_2"),
    (45.620, 46.440, 0.38, 2, "normal", "s2_up_there"),
    (46.720, 48.300, 0.25, 2, "normal", "s2_what_mean"),
    (56.720, 58.200, 0.45, 2, "witch",  "s2_witch_land1"),
    (58.460, 59.940, 0.24, 2, "witch",  "s2_witch_land2"),
    (60.720, 62.380, 0.45, 2, "normal", "s2_how_go_up"),
    (63.600, 70.140, 0.55, 2, "witch",  "s2_witch_bless"),

    # --- SCENE 3: ON LAND / FACTORY ---
    (72.560, 73.920, 2.20, 3, "normal", "s3_human_world"),
    (74.560, 76.540, 0.40, 3, "normal", "s3_must_be_it"),
    (76.860, 79.400, 0.28, 3, "normal", "s3_toxic_poison"),
    (80.740, 84.060, 0.55, 3, "normal", "s3_see_humans"),
    (85.380, 89.440, 0.55, 3, "normal", "s3_confront"),
    (93.000, 94.700, 0.40, 3, "normal", "s3_is_it_toxin"),
    (95.240, 98.520, 0.35, 3, "normal", "s3_factory_yes"),
    (99.200, 100.820, 0.35, 3, "normal", "s3_cant_do_that"),
    (101.240, 102.240, 0.28, 3, "loud",  "s3_why"),
    (102.760, 103.800, 0.30, 3, "normal", "s3_because_tox"),
    (104.240, 109.480, 0.26, 3, "normal", "s3_corrosive"),
    (110.720, 112.220, 0.42, 3, "normal", "s3_male_and"),
    (112.520, 115.200, 0.24, 3, "normal", "s3_male_seafood"),
    (115.540, 117.660, 0.24, 3, "normal", "s3_male_accum"),
    (118.080, 123.920, 0.45, 3, "normal", "s3_agree_treat"),
    (124.200, 128.920, 0.26, 3, "normal", "s3_three_sys"),
    (130.080, 133.960, 0.50, 3, "normal", "s3_better_sea"),
    (134.300, 136.320, 0.30, 3, "loud",   "s3_yay"),

    # --- SCENE 4: S-I-I-Q FINALE ---
    (137.180, 141.480, 1.10, 4, "loud",   "s4_power_siiq"),
    (146.720, 147.400, 0.55, 4, "normal", "s4_S"),
    (147.680, 152.000, 0.22, 4, "normal", "s4_synergy"),
    (152.600, 153.260, 0.45, 4, "normal", "s4_I1"),
    (153.660, 154.720, 0.25, 4, "normal", "s4_innovation"),
    (155.480, 159.600, 0.30, 4, "normal", "s4_innov_desc"),
    (160.420, 164.820, 0.45, 4, "normal", "s4_I2_ethics"),
    (165.200, 170.660, 0.45, 4, "normal", "s4_Q_quality"),
    (171.800, 174.620, 0.50, 4, "loud",   "s4_final_siiq"),
]


def build_clear_witch_spell(witch_ref_clean, witch_ir_light, rng, sfx_dir):
    """Synthesize Thai TTS spell clauses, match reference vocal timbre, and layer micro-SFX."""
    clauses = [
        ("sp11_1", "โอม มะลึกกึกกึ๋ย มะลึกกึกกึ๋ย",          1.13, 0.22),
        ("sp11_2", "นะโม เจ้าแม่ปลาหมึก แปดหนวด",            1.14, 0.25),
        ("sp11_3", "จงมีสองขา เดินขึ้นบกไปจัดการโรงงาน",      1.16, 0.22),
        ("sp11_4", "อย่าเพิ่งโดนจับไปย่างน้ำจิ้มซีฟู้ดนะลูก", 1.15, 0.32),
        ("sp11_5", "โอม เพี้ยง จงกลายเป็นมนุษย์ ณ บัดนี้",    1.12, 0.12),
    ]

    processed = []
    for name, text, rate, pause_after in clauses:
        tts = gTTS(text=text, lang="th", slow=False)
        mp3_tmp = f"{name}.mp3"
        wav_tmp = f"{name}_48k.wav"
        tts.save(mp3_tmp)
        subprocess.run(
            ["ffmpeg", "-y", "-i", mp3_tmp, "-ac", "1", "-ar", str(SR), wav_tmp],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        y_raw, _ = sf.read(wav_tmp)
        y_trim = trim_silence(y_raw, thresh=0.014, pad_s=0.03, sr=SR)
        y_fast = librosa.effects.time_stretch(y_trim, rate=rate)
        y_pitch = librosa.effects.pitch_shift(y_fast, sr=SR, n_steps=-1.85, bins_per_octave=12)
        y_matched = match_witch_timbre_clarity_protected(y_pitch, witch_ref_clean, sr=SR, strength=0.55)
        y_clear = crisp_witch_eq(y_matched, sr=SR)

        fn = min(int(0.014 * SR), len(y_clear) // 4)
        y_clear[:fn] *= np.linspace(0, 1, fn)
        y_clear[-fn:] *= np.linspace(1, 0, fn)

        cur = active_rms_db(y_clear, SR)
        y_clear *= 10 ** ((-14.8 - cur) / 20.0)
        processed.append((y_clear, pause_after))

        for tmp in (mp3_tmp, wav_tmp):
            if os.path.exists(tmp):
                os.remove(tmp)

    times = []
    cur_t = 0.14
    for seg, pause_after in processed:
        times.append((cur_t, seg))
        cur_t += len(seg) / SR + pause_after

    laugh_start = cur_t
    laugh_raw = load_sfx_slice(sfx_dir, "nat_laugh2.wav", 0.05, 2.55, target_rms_db=-16.0, fade_in_s=0.05, fade_out_s=0.30)
    laugh_mono = np.mean(laugh_raw, axis=1)
    if np.max(np.abs(laugh_mono)) > 1e-6:
        laugh_matched = match_witch_timbre_clarity_protected(laugh_mono, witch_ref_clean, sr=SR, strength=0.45)
        cur_l = active_rms_db(laugh_matched, SR)
        laugh_matched *= 10 ** ((-16.0 - cur_l) / 20.0)
    else:
        laugh_matched = laugh_mono

    spell_dur = laugh_start + len(laugh_matched) / SR + 0.12
    n = int((spell_dur + 2.0) * SR)
    v_bus = np.zeros((n, 2), dtype=np.float64)
    fx_bus = np.zeros((n, 2), dtype=np.float64)

    def place_in_witch_cave(seg, t0, wet_amt=0.09):
        wet_l = signal.fftconvolve(seg, witch_ir_light[:, 0], mode="full")
        wet_r = signal.fftconvolve(seg, witch_ir_light[:, 1], mode="full")
        wet = np.column_stack([wet_l, wet_r]) * wet_amt
        dry = np.zeros_like(wet)
        dry[:len(seg), 0] = seg
        dry[:len(seg), 1] = seg
        add_stereo(v_bus, dry + wet, t0, 1.0)

    for (t0, seg) in times:
        place_in_witch_cave(seg, t0, wet_amt=0.09)
    place_in_witch_cave(laugh_matched, laugh_start, wet_amt=0.14)

    funny_bgm = load_sfx_slice(sfx_dir, "funny_bgm.wav", 0.0, spell_dur + 0.25, target_rms_db=-25.2, fade_in_s=0.18, fade_out_s=0.55)
    funny_bgm = carve_bgm_vocal_pocket(funny_bgm, SR)
    add_stereo(fx_bus, funny_bgm, 0.0, 1.0)

    (t1, _s1), (t2, s2), (t3, s3), (t4, s4), (t5, _s5) = times
    add_stereo(fx_bus, synth_mystical_gong(2.3, SR), 0.0, 0.35)
    add_stereo(fx_bus, synth_soft_magic_sparkle(SR), t1 + 0.15, 0.65)
    add_stereo(fx_bus, synth_potion_glug(rng, SR), t2 + len(s2) / SR - 0.35, 0.85)
    add_stereo(fx_bus, synth_soft_magic_sparkle(SR), t3 + len(s3) / SR - 0.15, 0.55)
    add_stereo(fx_bus, synth_funny_boing_pop(SR), t4 + len(s4) / SR + 0.01, 0.85)
    add_stereo(fx_bus, synth_chime_ping(1318.51, 0.9, SR), t5 + 0.42, 0.70)
    add_stereo(fx_bus, synth_chime_ping(1760.00, 0.9, SR), t5 + 0.52, 0.65)

    return v_bus, fx_bus, spell_dur


def run_pipeline(input_file, sfx_dir, output_dir, output_prefix):
    os.makedirs(output_dir, exist_ok=True)
    work_wav = os.path.join(output_dir, "work_orig.wav")

    print(f"1. Loading & cleaning source audio: {input_file}")
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input audio file not found: {input_file}")

    subprocess.run(
        ["ffmpeg", "-y", "-i", input_file, "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s24le", work_wav],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    y_raw, sr = sf.read(work_wav)
    assert sr == SR

    y_clean = vocal_eq_and_cleanup(y_raw, sr=SR)
    witch_ir_light = make_witch_reverb_ir(sr=SR, duration=0.55)
    rng = np.random.default_rng(202611)

    witch_ref_clean = np.concatenate([
        y_clean[int(38.02 * SR):int(45.10 * SR)],
        y_clean[int(56.72 * SR):int(59.94 * SR)],
        y_clean[int(63.60 * SR):int(70.14 * SR)],
    ])

    print("2. Building Thai TTS Witch Spell with timbre matching...")
    spell_voice, spell_sfx, spell_dur = build_clear_witch_spell(witch_ref_clean, witch_ir_light, rng, sfx_dir)

    print("3. Assembling dialogue timeline...")
    timeline = []
    cur_t = 0.0
    spell_start_t = 0.0
    for (s0, s1, gap, scene, role, tag) in SEGMENTS:
        if tag == "s1_cry_family":
            gap = 1.25
        elif tag == "s2_witch_1":
            gap = 0.95
        elif tag == "s3_human_world":
            spell_start_t = cur_t + 0.22
            gap = 0.22 + spell_dur + 2.20
        cur_t += gap
        dur = s1 - s0
        timeline.append({
            "src_start": s0, "src_end": s1, "dst_start": cur_t, "dst_end": cur_t + dur,
            "scene": scene, "role": role, "tag": tag,
        })
        cur_t += dur

    total_dur = cur_t + 3.8
    n_total = int(total_dur * SR)
    voice_bus = np.zeros((n_total, 2), dtype=np.float64)

    fade_n = int(0.020 * SR)
    for item in timeline:
        i0 = int(item["src_start"] * SR)
        i1 = int(item["src_end"] * SR)
        seg = y_clean[i0:i1].copy()

        cur_rms = active_rms_db(seg, sr=SR)
        target_rms = -15.6 if item["role"] == "loud" else -17.0
        gain_db = np.clip(target_rms - cur_rms, -5.5, +6.5)
        seg *= 10 ** (gain_db / 20.0)

        fn = min(fade_n, len(seg) // 4)
        seg[:fn] *= np.linspace(0, 1, fn)
        seg[-fn:] *= np.linspace(1, 0, fn)

        seg_st = np.column_stack([seg, seg])
        if item["role"] == "witch":
            wet_l = signal.fftconvolve(seg, witch_ir_light[:, 0], mode="full")
            wet_r = signal.fftconvolve(seg, witch_ir_light[:, 1], mode="full")
            wet = np.column_stack([wet_l, wet_r]) * 0.11
            dry_pad = np.zeros_like(wet)
            dry_pad[:len(seg_st)] = seg_st
            seg_st = dry_pad + wet

        add_stereo(voice_bus, seg_st, item["dst_start"], 1.0)

    add_stereo(voice_bus, spell_voice, spell_start_t, 1.0)
    voice_bus = soft_compressor(voice_bus, sr=SR, thresh_db=-15.5, ratio=2.5, attack_ms=10.0, release_ms=130.0)
    by_tag = {item["tag"]: item for item in timeline}

    print("4. Synthesizing story-beat stereo SFX & music layers...")
    sfx_bus = np.zeros((n_total, 2), dtype=np.float64)

    # --- SCENE 1: Underwater Tragedy ---
    s1_end = by_tag["s1_lets_go"]["dst_end"] + 0.3
    add_stereo(sfx_bus, synth_underwater_ambience(s1_end + 1.2, rng, intensity=1.3), 0.0, 0.78)
    add_stereo(sfx_bus, synth_whale_call(3.4), 0.05, 0.95)
    add_stereo(sfx_bus, synth_sad_cello_melody(s1_end), 0.0, 0.90)
    for c_t, c_d, c_f in [
        (0.2, 6.4, [146.83, 220.0, 293.66, 349.23]),
        (6.2, 6.2, [116.54, 233.08, 293.66, 349.23]),
        (12.0, 5.8, [196.0, 233.08, 293.66, 392.0]),
        (17.2, 5.5, [164.81, 220.0, 277.18, 329.63]),
    ]:
        if c_t < s1_end:
            add_stereo(sfx_bus, synth_pad_chord(c_f, min(c_d, s1_end - c_t + 0.6), brightness=1250.0), c_t, 0.24)
    add_stereo(sfx_bus, synth_sad_sonar_ping(SR), by_tag["s1_sea_creatures"]["dst_start"] + 3.0, 0.85)
    add_stereo(sfx_bus, synth_idea_ding(), by_tag["s1_suggest_witch"]["dst_start"] - 0.08, 0.85)
    add_stereo(sfx_bus, synth_bubble_whoosh(1.75, rng), by_tag["s1_lets_go"]["dst_end"] - 0.12, 1.05)

    # --- SCENE 2: Squid Witch's Lair ---
    s2_start = by_tag["s2_arrive_lair"]["dst_start"] - 0.4
    add_stereo(sfx_bus, synth_underwater_ambience(spell_start_t - s2_start + 0.4, rng, intensity=0.55), s2_start, 0.40)
    add_stereo(sfx_bus, synth_cave_wind_and_drips(spell_start_t - s2_start + 0.4, rng), s2_start, 0.95)
    add_stereo(
        sfx_bus,
        synth_pad_chord([73.42, 110.0, 174.61, 277.18], spell_start_t - s2_start + 0.3, brightness=880.0, attack=1.0, release=0.6),
        s2_start,
        0.25,
    )
    add_stereo(sfx_bus, synth_eerie_creak(1.4, SR), by_tag["s2_arrive_lair"]["dst_start"] + 0.2, 0.85)
    add_stereo(sfx_bus, synth_bubble_whoosh(0.9, rng), by_tag["s2_go_inside"]["dst_end"] - 0.2, 0.60)
    add_stereo(sfx_bus, synth_witch_entrance_boom(2.8, rng), by_tag["s2_witch_1"]["dst_start"] - 0.55, 0.95)
    add_stereo(sfx_bus, synth_question_pluck(SR), by_tag["s2_what_mean"]["dst_end"] - 0.15, 0.90)
    add_stereo(sfx_bus, synth_question_pluck(SR), by_tag["s2_how_go_up"]["dst_end"] - 0.10, 0.75)

    add_stereo(sfx_bus, spell_sfx, spell_start_t, 1.0)
    add_stereo(sfx_bus, synth_epic_magic_transform(2.65, rng), spell_start_t + spell_dur - 0.28, 1.05)

    # --- SCENE 3: On Land / Factory Confrontation ---
    s3_start = by_tag["s3_human_world"]["dst_start"] - 0.4
    s3_tox = by_tag["s3_toxic_poison"]["dst_start"]
    s3_hope = by_tag["s3_agree_treat"]["dst_start"]
    s3_end = by_tag["s3_yay"]["dst_end"] + 0.4
    add_stereo(sfx_bus, synth_coastal_waves(s3_end - s3_start, rng), s3_start, 0.72)
    add_stereo(sfx_bus, synth_seagull_calls(2.6), by_tag["s3_human_world"]["dst_start"] - 0.15, 0.95)
    add_stereo(sfx_bus, synth_toxic_bubbling(s3_hope - s3_tox, rng), s3_tox, 0.90)
    add_stereo(sfx_bus, synth_cinematic_braaam(2.4), s3_tox - 0.12, 0.85)
    add_stereo(sfx_bus, synth_footsteps_approach(5, 0.26, rng, SR), by_tag["s3_see_humans"]["dst_end"] - 0.75, 0.95)
    add_stereo(sfx_bus, synth_pipe_pour_splash(1.9, rng, SR), by_tag["s3_confront"]["dst_start"] + 1.2, 0.95)
    add_stereo(sfx_bus, synth_cinematic_braaam(2.0), by_tag["s3_is_it_toxin"]["dst_start"] - 0.10, 0.65)
    add_stereo(sfx_bus, synth_dun_dun_accent(), by_tag["s3_factory_yes"]["dst_start"] - 0.05, 0.80)
    add_stereo(sfx_bus, synth_dun_dun_accent(), by_tag["s3_why"]["dst_start"] - 0.04, 0.65)
    add_stereo(sfx_bus, synth_acid_sizzle(1.6, rng, SR), by_tag["s3_corrosive"]["dst_start"] + 0.65, 1.0)
    hb_start = by_tag["s3_because_tox"]["dst_start"]
    add_stereo(sfx_bus, synth_heartbeat_tension(s3_hope - hb_start), hb_start, 0.85)
    add_stereo(sfx_bus, synth_idea_ding(), s3_hope - 0.10, 0.75)
    add_stereo(sfx_bus, synth_clean_water_stream(2.8, rng, SR), by_tag["s3_agree_treat"]["dst_start"] + 2.4, 0.95)
    hope_dur = s3_end - s3_hope + 0.6
    add_stereo(sfx_bus, synth_pad_chord([261.63, 329.63, 392.0, 523.25], hope_dur * 0.58, brightness=2200.0, attack=0.8, release=1.1), s3_hope, 0.27)
    add_stereo(sfx_bus, synth_pad_chord([196.0, 293.66, 392.0, 493.88, 587.33], hope_dur * 0.55, brightness=2400.0, attack=0.8, release=1.2), s3_hope + hope_dur * 0.45, 0.28)
    t3s = by_tag["s3_three_sys"]["dst_start"]
    add_stereo(sfx_bus, synth_chime_ping(1046.5, 0.7), t3s + 1.1, 0.45)
    add_stereo(sfx_bus, synth_chime_ping(1318.5, 0.7), t3s + 2.3, 0.45)
    add_stereo(sfx_bus, synth_chime_ping(1568.0, 0.8), t3s + 3.4, 0.50)
    add_stereo(sfx_bus, synth_soft_magic_sparkle(SR), by_tag["s3_better_sea"]["dst_start"] + 1.8, 0.85)
    add_stereo(sfx_bus, synth_party_popper_and_cheer(2.6, rng), by_tag["s3_yay"]["dst_start"] - 0.05, 0.95)

    # --- SCENE 4: Finale ---
    s4_start = by_tag["s4_power_siiq"]["dst_start"] - 0.6
    s4_dur = total_dur - s4_start
    add_stereo(sfx_bus, synth_siiq_stage_bgm_v2(s4_dur, rng), s4_start, 0.95)
    add_stereo(sfx_bus, synth_whoosh_stab(0.55, 1046.5, rng), by_tag["s4_power_siiq"]["dst_start"] - 0.45, 0.85)
    add_stereo(sfx_bus, synth_whoosh_stab(0.42, 1046.50, rng), by_tag["s4_S"]["dst_start"] - 0.36, 0.82)
    add_stereo(sfx_bus, synth_whoosh_stab(0.42, 1174.66, rng), by_tag["s4_I1"]["dst_start"] - 0.36, 0.82)
    add_stereo(sfx_bus, synth_tech_innovation_sparkle(SR), by_tag["s4_innov_desc"]["dst_start"] + 2.2, 0.90)
    add_stereo(sfx_bus, synth_whoosh_stab(0.42, 1318.51, rng), by_tag["s4_I2_ethics"]["dst_start"] - 0.36, 0.82)
    add_stereo(sfx_bus, synth_whoosh_stab(0.45, 1567.98, rng), by_tag["s4_Q_quality"]["dst_start"] - 0.38, 0.88)
    fin_t = by_tag["s4_final_siiq"]["dst_start"]
    add_stereo(sfx_bus, synth_pad_chord([261.63, 329.63, 392.0, 523.25, 659.25, 783.99], 3.9, brightness=3200.0, attack=0.2, release=2.2), fin_t + 0.15, 0.32)
    add_stereo(sfx_bus, synth_fireworks_finale(3.8, rng), fin_t + 0.18, 1.0)

    print("5. Applying sidechain auto-ducking & EBU R128 mastering...")
    v_mono = np.mean(np.abs(voice_bus), axis=1)
    chunk = int(SR * 0.005)
    n_c = int(np.ceil(len(v_mono) / chunk))
    duck_c = np.ones(n_c)
    att = np.exp(-chunk / (SR * 0.045))
    rel = np.exp(-chunk / (SR * 0.260))
    cur = 1.0
    sp_c0 = int(spell_start_t * SR / chunk)
    sp_c1 = int((spell_start_t + spell_dur) * SR / chunk)
    for i in range(n_c):
        rms = np.sqrt(np.mean(v_mono[i * chunk:(i + 1) * chunk] ** 2))
        min_duck = 0.42 if (sp_c0 <= i <= sp_c1) else 0.46
        target = min_duck if rms > 0.015 else 1.0
        cur = att * cur + (1 - att) * target if target < cur else rel * cur + (1 - rel) * target
        duck_c[i] = cur
    duck_env = np.interp(np.arange(len(v_mono)), np.arange(n_c) * chunk, duck_c)

    full_mix = voice_bus + sfx_bus * duck_env[:, None]
    pk = np.max(np.abs(full_mix))
    if pk > 0.92:
        full_mix *= (0.92 / pk)

    work_mix = os.path.join(output_dir, "work_full_mix.wav")
    sf.write(work_mix, full_mix, SR, subtype="PCM_24")

    mp3_out = os.path.join(output_dir, f"{output_prefix}.mp3")
    m4a_out = os.path.join(output_dir, f"{output_prefix}.m4a")
    stats = run_ffmpeg_loudnorm(work_mix, mp3_out, ["-c:a", "libmp3lame", "-b:a", "320k"])
    run_ffmpeg_loudnorm(work_mix, m4a_out, ["-c:a", "aac", "-b:a", "256k"])

    for tmp in (work_wav, work_mix):
        if os.path.exists(tmp):
            os.remove(tmp)

    print(
        f"\nDONE! Duration: {total_dur:.2f}s | "
        f"Pre-master I={stats['input_i']} LUFS -> Mastered -14.0 LUFS / -1.0 dBTP\n"
        f"Outputs:\n  - {mp3_out}\n  - {m4a_out}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Thai Audio Skit Mixer & Mastering Pipeline")
    parser.add_argument(
        "--input",
        default=os.getenv("INPUT_AUDIO", "input_skit.m4a"),
        help="Path to raw input audio recording (m4a/wav/mp3)",
    )
    parser.add_argument(
        "--sfx-dir",
        default=os.getenv("SFX_DIR", "./assets/sfx"),
        help="Directory containing optional external WAV SFX assets (funny_bgm.wav, nat_laugh2.wav)",
    )
    parser.add_argument(
        "--output-dir",
        default=os.getenv("OUTPUT_DIR", "./output"),
        help="Directory for mastered MP3/M4A outputs",
    )
    parser.add_argument(
        "--output-prefix",
        default="skit_mastered_full_sfx",
        help="Output filename prefix",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.input, args.sfx_dir, args.output_dir, args.output_prefix)
