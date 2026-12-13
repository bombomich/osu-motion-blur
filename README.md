# osu! motion blur

**o!rdr motion blur and more for free** — GPU-accelerated motion blur, smart cursor-follow camera, color grading, and `.osr` / `.osu` replay overlays for **osu!** gameplay videos, running 100% locally with no queues, watermarks, or subscriptions.

Built with **ModernGL (OpenGL 3.3 GLSL)**, **FFmpeg (NVENC / x264)**, **OpenCV**, and **CustomTkinter**.

---

## Features

- **Linear-Light Temporal Motion Blur**
  - Physically accurate gamma-aware blending (`pow(srgb, 1/gamma)` -> weighted temporal accumulation -> `pow(lin, gamma)`).
  - $O(1)$ recursive exponential accumulator on GPU & CPU for backward trails + symmetric centered shutter mode.
- **GPU Zero-Copy PBO Pipeline**
  - Hardware video decoding (`cuda`, `d3d11va`, `vaapi`) -> GLSL shaders -> double-buffered async PBO `NV12` conversion (`BT.709` / `BT.601`) -> `h264_nvenc` / `libx264`.
  - Automatic fallback to Hybrid (`GLSL + x264`) or multi-threaded CPU (`OpenCV LUT + ThreadPoolExecutor`).
- **Smart Cursor-Follow Camera**
  - Tracks cursor automatically from video pixels (DoG detector) **or** locks onto exact `.osr` replay / `.osu` beatmap coordinates.
  - Supports **osu! mods** in `.osr` (`+HR` vertical flip, `+DT` / `+NC` $1.5\times$ speed, `+HT` $0.75\times$ speed).
  - **Auto Sync**: 1-click automatic replay-to-video offset alignment (`ms`).
  - Smooth deadzone, lookahead prediction, and click-synced zoom punch.
- **Post-Processing & Replay Overlays**
  - **Color & FX**: Bloom, chromatic aberration, sharpen, vignette, film grain, VHS scanlines, letterbox, temperature, hue, contrast, saturation, fade in/out.
  - **Replay Overlays**: Custom cursor trail, cursor ring, click ripples, and live `K1 / K2 / M1 / M2` key overlay with click counters.
- **Interactive Preview & Editing**
  - Live animated parameter simulator + timeline scrubbing (`Space` to play/pause).
  - **A/B Split View** (`ORIGINAL` vs `PROCESSED`) and **Trim `[ In` / `Out ]`** range rendering with audio sync.
  - Built-in & custom JSON presets (`Classic osu!`, `High FPS 240+`, `DT Crisp`, `Cursor Follow Lock`, `Neon Trail`, `Streamer`, `VHS Retro`, etc.).

---

## Installation

### Prerequisites
- **Python 3.10+**
- OpenGL 3.3+ capable GPU (optional — CPU mode works everywhere)
- **FFmpeg** (automatically provided via `imageio-ffmpeg` if not installed in system `PATH`; install full system `ffmpeg` for NVIDIA `h264_nvenc` hardware encoding)

### Setup

```bash
git clone https://github.com/bombomich/osu-motion-blur.git
cd osu-motion-blur

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

Run the GUI application:

```bash
python osu_motion_blur.py
```

Optional CLI flags:

```bash
python osu_motion_blur.py --video gameplay.mp4 --osu replay.osr --debug
```

### Quick Workflow
1. Click **`open video`** to load your recorded osu! gameplay (`.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`).
2. *(Optional)* Click **`load .osr/.osu`** to load the replay file for 100% accurate cursor camera tracking, click ripples, and key overlay.
3. Click **`auto sync`** (or adjust **`osu sync (ms)`**) so the HUD cursor circle matches the video cursor.
4. Pick a **preset** or tweak **блюр / камера / цвет / эффекты / реплей / экспорт** tabs.
5. *(Optional)* Use **`[ In`** and **`Out ]`** on the timeline to render a specific highlight, or toggle **`A/B split`** to compare with the raw frame.
6. Click **`render`** to export `.mp4` with audio.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## License

Released under the [MIT License](LICENSE).
