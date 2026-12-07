<div align="center">

![Thai Audio Skit Mixer Hero Banner](docs/images/hero-banner.png)

# Thai Audio Skit Mixer / ระบบตัดต่อและมิกซ์เสียงละครสั้นภาษาไทย

**Automated Python Audio Restoration, Thai TTS Voice-Timbre Transfer, Procedural Stereo SFX/BGM Synthesis, Sidechain Auto-Ducking & EBU R128 (-14 LUFS) Mastering Pipeline**

*ไปป์ไลน์ตัดต่อและมิกซ์เสียงละครสั้นภาษาไทยแบบอัตโนมัติด้วย Python ครบวงจรตั้งแต่การลดเสียงรบกวนและปรับแต่งเสียงพูด, สร้างเสียงพากย์ภาษาไทยด้วย gTTS พร้อมจูนโทนเสียงให้กลมกลืน (LTAS Timbre Matching), สังเคราะห์เอฟเฟกต์เสียงสเตอริโอและดนตรีประกอบกว่า 30 แบบ, Auto-Ducking อัตโนมัติ จนถึงมาสเตอริ่งมาตรฐาน -14 LUFS*

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/DSP-NumPy%20%26%20SciPy-013243?style=flat-square&logo=scipy&logoColor=white" alt="NumPy & SciPy" />
  <img src="https://img.shields.io/badge/Audio-Librosa%20%26%20SoundFile-A855F7?style=flat-square" alt="Librosa & SoundFile" />
  <img src="https://img.shields.io/badge/Thai%20TTS-gTTS-EC4899?style=flat-square" alt="gTTS" />
  <img src="https://img.shields.io/badge/Mastering-FFmpeg%20EBU%20R128-007808?style=flat-square&logo=ffmpeg&logoColor=white" alt="FFmpeg" />
  <img src="https://img.shields.io/badge/License-MIT-22C55E?style=flat-square" alt="MIT License" />
</p>

</div>

---

## English Documentation

### Overview
**Thai Audio Skit Mixer** is an end-to-end, reproducible Python audio post-production pipeline originally crafted for multi-scene Thai voice dramas and stage skits. Instead of manually editing clips in a DAW, the pipeline uses a verified **Edit Decision List (EDL)** to remove retakes and dead air, restores studio vocal clarity with custom STFT/biquad DSP, synthesizes Thai TTS lines matched to a real speaker's vocal-tract timbre, generates 30+ procedural stereo sound effects and background music beds purely in NumPy/SciPy, applies sidechain auto-ducking, and masters to broadcast-ready **-14.0 LUFS / -1.0 dBTP** MP3 & AAC files via FFmpeg.

### Key Features
- **Studio Vocal Cleanup (`dsp_utils.py`)**: 85 Hz 4th-order Butterworth high-pass filter, STFT Wiener-style stationary noise reduction, de-mud (`-2.5 dB @ 300 Hz`), presence (`+2.2 dB @ 3.2 kHz`), air shelf (`+1.5 dB @ 9.5 kHz`), split-band dynamic de-esser (`5.5–9.5 kHz`), and stereo-linked RMS soft compressor.
- **Thai TTS + Clarity-Protected LTAS Timbre Matching**: Generates Thai speech via `gTTS`, applies `librosa` time-stretching and pitch-shifting, and transfers a reference speaker's chest/formant envelope (`150 Hz – 2.4 kHz`) while protecting Thai consonant intelligibility (`2.8 – 7 kHz`).
- **30+ Procedural Stereo SFX & Music Synthesizers (`sfx_synth.py`)**: Underwater currents & bubbles, whale calls, legato cello melody, cave wind & echoing water drips, sub-drop booms, magic harp/splash transitions, coastal waves & seagulls, footsteps, chemical sizzle, clean water streams, upbeat 116 BPM stage anthem, and New Year fireworks.
- **Smooth Sidechain Auto-Ducking**: Automatically attenuates the SFX/BGM bus whenever dialogue is active (`45 ms` attack / `260 ms` release) and carves a `-3.5 dB @ 2.5 kHz` vocal pocket in music beds.
- **2-Pass EBU R128 Loudness Mastering**: Uses FFmpeg linear `loudnorm` to deliver consistent `-14.0 LUFS` / `-1.0 dBTP` outputs in 320 kbps MP3 and 256 kbps AAC (M4A).

### Tech Stack & Architecture
| Stage | Libraries / Tools | Description |
| :--- | :--- | :--- |
| **Voice Restoration** | `scipy.signal`, `numpy`, `soundfile` | HPF, STFT Wiener NR, biquad EQ, dynamic de-esser, active RMS dialogue rider |
| **Thai TTS & Formants** | `gTTS`, `librosa`, `scipy.ndimage` | Thai speech synthesis, pitch/time shifting, LTAS spectral envelope transfer |
| **Procedural SFX / BGM** | `numpy`, `scipy.signal` | Pure-Python stereo synthesis + convolution cave reverb IR |
| **Mastering & Export** | `ffmpeg` (subprocess) | 2-pass EBU R128 loudness normalization to MP3 & M4A |

```text
Raw Recording (.m4a/.wav) ──► Vocal Cleanup & EDL Cut ──► Dialogue Rider & Compressor ──┐
                                                                                        ├──► Sidechain Auto-Ducking ──► 2-Pass FFmpeg Loudnorm (-14 LUFS) ──► MP3 / M4A
Thai gTTS + LTAS Match ──► Cave Reverb IR ──────────────────────────────────────────────┤
Procedural Stereo SFX (30+) & BGM ──► Vocal Pocket EQ ──────────────────────────────────┘
```

### Project Structure
```text
thai-audio-skit-mixer/
├── process_audio.py     # Main v11 CLI pipeline, EDL timeline, auto-ducking & mastering
├── dsp_utils.py         # EQ, spectral NR, de-esser, compressor, LTAS timbre match, loudnorm
├── sfx_synth.py         # 30+ procedural stereo SFX & music synthesizers
├── requirements.txt     # Python dependencies
├── docs/
│   └── images/
│       └── hero-banner.png
├── .gitignore           # Excludes large media files (*.mp3, *.m4a, *.wav), output/, assets/
├── LICENSE
└── README.md
```

### Setup & Usage
1. **Prerequisites**:
   - Python 3.10+
   - `ffmpeg` installed and available on your system `PATH`
2. **Install Dependencies**:
   ```bash
   git clone https://github.com/nutthawut10/thai-audio-skit-mixer.git
   cd thai-audio-skit-mixer
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1   # Windows PowerShell
   pip install -r requirements.txt
   ```
3. **Run the Pipeline**:
   ```bash
   python process_audio.py \
     --input path/to/raw_recording.m4a \
     --sfx-dir ./assets/sfx \
     --output-dir ./output \
     --output-prefix skit_mastered
   ```
   *(Optional external 48 kHz WAV assets like `funny_bgm.wav` and `nat_laugh2.wav` can be placed in `--sfx-dir`; if omitted, the pipeline gracefully fills those slots with silence and runs completely offline except for `gTTS`.)*
4. **Customize for Your Own Skit**:
   - Edit `SEGMENTS` in `process_audio.py` with your own `(start_s, end_s, gap_before_s, scene, role, tag)` timestamps and cue your preferred synthesizers from `sfx_synth.py`.

### Security & Repo Hygiene Notes
- Large binary media files (`*.mp3`, `*.m4a`, `*.wav`, `assets/`, `output/`) are excluded via `.gitignore` to keep the repository lightweight and copyright-clean.
- All file paths are configurable via CLI flags (`--input`, `--sfx-dir`, `--output-dir`) or environment variables (`INPUT_AUDIO`, `SFX_DIR`, `OUTPUT_DIR`) with zero hardcoded personal paths.

---

## เอกสารภาษาไทย (Thai Documentation)

### ภาพรวมโปรเจกต์
**Thai Audio Skit Mixer** เป็นไปป์ไลน์ตัดต่อ ปรับปรุงคุณภาพเสียง และมิกซ์เสียงละครสั้นภาษาไทยแบบอัตโนมัติด้วย **Python** ออกแบบมาเพื่อลดงานตัดต่อซ้ำซ้อนในโปรแกรม DAW โดยใช้รายการตัดต่อ (**EDL**) เพื่อตัดช่วงพูดผิดและช่วงเงียบออก จากนั้นทำความสะอาดเสียงพูดด้วย DSP, สร้างเสียงร่ายมนต์ภาษาไทยด้วย **gTTS** พร้อมจูนโทนเสียงให้ใกล้เคียงผู้พากย์จริง (LTAS Timbre Matching), สังเคราะห์เอฟเฟกต์เสียงและดนตรีประกอบสเตอริโอกว่า 30 แบบ, ทำ Sidechain Auto-Ducking และมาสเตอริ่งมาตรฐาน **-14.0 LUFS** ผ่าน FFmpeg

### ฟีเจอร์หลัก
- **ปรับแต่งเสียงพูดระดับสตูดิโอ (`dsp_utils.py`)**: กรองเสียงรบกวนความถี่ต่ำ (85 Hz HPF), ลดเสียงซ่าแบบ Spectral Wiener NR, ปรับ EQ เพิ่มความคมชัด, ลดเสียงซิ๊บ (Dynamic De-Esser) และคอมเพรสเซอร์คุมไดนามิกเสียงพูด
- **สร้างเสียงพากย์ไทยและจูนโทนเสียง (`gTTS` + `librosa`)**: ปรับความเร็ว/ระดับเสียง และถ่ายโอนโทนเสียงจากเสียงพากย์ต้นฉบับ (150 Hz – 2.4 kHz) โดยยังคงความชัดเจนของพยัญชนะภาษาไทย
- **สังเคราะห์เอฟเฟกต์เสียงและดนตรีประกอบกว่า 30 แบบ (`sfx_synth.py`)**: เสียงใต้น้ำและฟองอากาศ, เสียงวาฬ, ทำนองเชลโล, เสียงลมถ้ำและหยดน้ำ, เสียงเวทมนตร์แปลงร่าง, คลื่นทะเลและนกนางนวล, เสียงฝีเท้า, เสียงเคมีกัดกร่อน, เสียงน้ำสะอาด, ดนตรีเปิดตัว 116 BPM และเสียงพลุปีใหม่
- **Sidechain Auto-Ducking อัตโนมัติ**: เบาเสียงดนตรีและเอฟเฟกต์ลงอย่างนุ่มนวลทุกครั้งที่มีบทพูด และเจาะย่านความถี่เสียงพูด (`2.5 kHz`) ให้ฟังชัดทุกคำ
- **มาสเตอริ่งมาตรฐานออกอากาศ 2-Pass EBU R128**: ส่งออกไฟล์ `MP3 (320 kbps)` และ `M4A (256 kbps)` ที่ความดังมาตรฐาน `-14.0 LUFS / -1.0 dBTP`

### การติดตั้งและใช้งาน
1. ติดตั้ง **Python 3.10+** และ **FFmpeg** ให้เรียกใช้งานได้จาก Terminal
2. ติดตั้งไลบรารีที่จำเป็น:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. รันสคริปต์ประมวลผล:
   ```bash
   python process_audio.py --input path/to/recording.m4a --output-dir ./output
   ```

### ข้อควรระวังด้านความปลอดภัยและขนาดรีโพ
- ไม่รวมไฟล์เสียงขนาดใหญ่ (`*.mp3`, `*.m4a`, `*.wav`) ไว้ในรีโพเพื่อความเบาและปลอดปัญหาลิขสิทธิ์สื่อ
- รองรับการกำหนดพาธทั้งหมดผ่าน CLI Argument หรือ Environment Variable โดยไม่มีการฝังพาธส่วนตัวของผู้พัฒนา

---

## License / สัญญาอนุญาต
This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
