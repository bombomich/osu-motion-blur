import argparse
import ctypes
import json
import lzma
import math
import os
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
import zlib
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import moderngl
import numpy as np
from PIL import Image

if os.name == "nt":
    import winreg


def show_debug_console_on_start(force: bool = False):
    if os.name != "nt":
        return
    if not force and os.environ.get("OSU_MB_DEBUG", "").strip() not in ("1", "true", "yes"):
        return
    try:
        kernel32 = ctypes.windll.kernel32
        hwnd = kernel32.GetConsoleWindow()
        if hwnd == 0:
            kernel32.AllocConsole()
            hwnd = kernel32.GetConsoleWindow()
        if hwnd != 0:
            ctypes.windll.user32.ShowWindow(hwnd, 5)
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)
            sys.stderr = open("CONOUT$", "w", encoding="utf-8", buffering=1)
    except Exception:
        pass

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

MODE_GPU = "GPU (GLSL + NVENC)"
MODE_CPU = "CPU (x264 + Threads)"
MODE_HYBRID = "GPU + CPU (Hybrid)"

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
WEIGHT_THRESHOLD = 0.01
RECURSIVE_SYNC_EVERY = 240
DEFAULT_OSU_OFFSET_MS = 5600.0

OSU_PLAYFIELD_W = 512.0
OSU_PLAYFIELD_H = 384.0

PRESETS = {
    "Classic osu! (60 FPS)": {
        "intensity": 0.78, "samples": 9, "decay": 1.65, "gamma": 1.20,
        "direction": "Backward (Хвост назад)", "crf": 16,
        "cam_pull": 1.0, "cam_smooth": 0.35, "cam_zoom": 1.0,
    },
    "High FPS / 240+ Smooth": {
        "intensity": 0.88, "samples": 18, "decay": 1.45, "gamma": 1.25,
        "direction": "Backward (Хвост назад)", "crf": 15,
        "cam_pull": 1.0, "cam_smooth": 0.35, "cam_zoom": 1.0,
    },
    "DT / High BPM (Crisp)": {
        "intensity": 0.55, "samples": 5, "decay": 2.30, "gamma": 1.15,
        "direction": "Backward (Хвост назад)", "crf": 16,
        "cam_pull": 1.0, "cam_smooth": 0.35, "cam_zoom": 1.0,
    },
    "Heavy Glow Trail": {
        "intensity": 0.90, "samples": 14, "decay": 1.15, "gamma": 1.45,
        "direction": "Backward (Хвост назад)", "crf": 15,
        "cam_pull": 1.0, "cam_smooth": 0.35, "cam_zoom": 1.0,
    },
    "Subtle Cinematic": {
        "intensity": 0.42, "samples": 6, "decay": 2.00, "gamma": 1.05,
        "direction": "Symmetric (По центру)", "crf": 17,
        "cam_pull": 1.0, "cam_smooth": 0.35, "cam_zoom": 1.0,
    },
    "Cursor Follow Lock": {
        "intensity": 0.82, "samples": 11, "decay": 1.55, "gamma": 1.25,
        "direction": "Backward (Хвост назад)", "crf": 15,
        "cam_pull": 0.85, "cam_smooth": 0.25, "cam_zoom": 1.28,
    },
}


def _preset(base, **changes):
    fx = changes.pop("fx", {})
    return {**PRESETS[base], **changes, "fx": fx}


PRESETS.update({
    "Без эффектов (чистый)": _preset("Classic osu! (60 FPS)", intensity=0.0),
    "Neon Trail": _preset("Classic osu! (60 FPS)", fx={
        "trail": 0.9, "trail_ms": 240.0, "trail_width": 12.0, "trail_hue": 300.0, "ripple": 0.8,
        "bloom": 0.7, "bloom_thr": 0.55, "saturation": 1.35, "vignette": 0.35}),
    "Cinematic Warm": _preset("Subtle Cinematic", cam_zoom=1.12, cam_smooth=0.6, fx={
        "temperature": 0.35, "contrast": 1.12, "saturation": 1.08, "vignette": 0.45,
        "letterbox": 0.08, "grain": 0.2, "fade_in": 1.0, "fade_out": 1.5}),
    "Click Punch": _preset("DT / High BPM (Crisp)", cam_zoom=1.15, cam_pull=0.8, fx={
        "punch": 0.07, "ripple": 0.9, "chroma": 0.25, "sharpen": 0.4}),
    "Streamer (клавиши)": _preset("Classic osu! (60 FPS)", fx={
        "keys": 0.9, "ring": 0.6, "trail": 0.5, "sharpen": 0.3}),
    "VHS Retro": _preset("Heavy Glow Trail", intensity=0.6, fx={
        "scanlines": 0.7, "chroma": 0.7, "grain": 0.45, "saturation": 0.8, "contrast": 1.1, "vignette": 0.4}),
    "Black & White": _preset("Classic osu! (60 FPS)", fx={
        "saturation": 0.0, "contrast": 1.3, "vignette": 0.4, "grain": 0.15}),
})
BUILTIN_PRESETS = tuple(PRESETS)
USER_PRESETS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "osu_motion_blur_presets.json")


def load_user_presets():
    try:
        with open(USER_PRESETS_PATH, "r", encoding="utf-8") as f:
            for name, preset in json.load(f).items():
                if name not in BUILTIN_PRESETS and {"intensity", "samples", "decay", "gamma", "direction", "crf"} <= set(preset):
                    PRESETS[name] = preset
    except FileNotFoundError:
        pass
    except Exception as exc:
        print(f"user presets not loaded: {exc}")


def save_user_presets():
    data = {k: v for k, v in PRESETS.items() if k not in BUILTIN_PRESETS}
    with open(USER_PRESETS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

QUAD_VS = """
#version 330
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
uniform int u_flip_y;
void main() {
    v_uv = (u_flip_y != 0) ? vec2(in_uv.x, 1.0 - in_uv.y) : in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

PREPARE_FS = """
#version 330
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_src;
uniform float u_inv_gamma;
uniform vec2 u_texel;
uniform int u_heavy;

vec3 to_lin(vec2 uv) {
    return pow(clamp(texture(u_src, uv).rgb, 0.0, 1.0), vec3(u_inv_gamma));
}

void main() {
    vec3 c = to_lin(v_uv);
    if (u_heavy != 0) {
        vec3 g = to_lin(v_uv + vec2(u_texel.x * 1.5, 0.0))
               + to_lin(v_uv - vec2(u_texel.x * 1.5, 0.0))
               + to_lin(v_uv + vec2(0.0, u_texel.y * 1.5))
               + to_lin(v_uv - vec2(0.0, u_texel.y * 1.5))
               + 0.5 * to_lin(v_uv + u_texel * 3.0)
               + 0.5 * to_lin(v_uv - u_texel * 3.0)
               + 0.5 * to_lin(v_uv + vec2(u_texel.x, -u_texel.y) * 3.0)
               + 0.5 * to_lin(v_uv - vec2(u_texel.x, -u_texel.y) * 3.0);
        g /= 6.0;
        c = mix(c, max(c, g * 1.15), 0.35);
    }
    fragColor = vec4(c, 1.0);
}
"""

ADD_WEIGHTED_FS = """
#version 330
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
uniform float u_scale;
void main() {
    fragColor = vec4(texture(u_tex, v_uv).rgb * u_scale, 1.0);
}
"""

RECURSE_STEP_FS = """
#version 330
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_prev_acc;
uniform sampler2D u_new_tex;
uniform sampler2D u_old_tex;
uniform float u_r;
uniform float u_w_new;
uniform float u_w_old;
uniform int u_has_old;
void main() {
    vec3 s = texture(u_prev_acc, v_uv).rgb * u_r + texture(u_new_tex, v_uv).rgb * u_w_new;
    if (u_has_old != 0) {
        s -= texture(u_old_tex, v_uv).rgb * u_w_old;
    }
    fragColor = vec4(max(s, vec3(0.0)), 1.0);
}
"""

COMPOSE_FS = """
#version 330
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_base_lin;
uniform sampler2D u_acc_lin;
uniform vec4 u_crop_rect;
uniform vec2 u_src_size;
uniform float u_intensity;
uniform float u_gamma;
uniform float u_inv_total;
uniform int u_use_bicubic;
uniform int u_swap_rb;

vec3 sample_bicubic(sampler2D tex, vec2 uv) {
    vec2 coord = uv * u_src_size - 0.5;
    vec2 f = fract(coord);
    vec2 base = (floor(coord) + 0.5) / u_src_size;
    vec2 t = vec2(1.0) / u_src_size;

    vec2 p0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    vec2 p1 = (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0;
    vec2 p2 = (-3.0 * f * f * f + 3.0 * f * f + 3.0 * f + 1.0) / 6.0;
    vec2 p3 = f * f * f / 6.0;

    vec2 s0 = p0 + p1;
    vec2 s1 = p2 + p3;
    vec2 o0 = (base - t) + (p1 / max(s0, vec2(1e-5))) * t;
    vec2 o1 = (base + t) + (p3 / max(s1, vec2(1e-5))) * t;

    vec3 row0 = texture(tex, vec2(o0.x, o0.y)).rgb * s0.x + texture(tex, vec2(o1.x, o0.y)).rgb * s1.x;
    vec3 row1 = texture(tex, vec2(o0.x, o1.y)).rgb * s0.x + texture(tex, vec2(o1.x, o1.y)).rgb * s1.x;
    return (row0 * s0.y + row1 * s1.y) / max((s0.x + s1.x) * (s0.y + s1.y), 1e-5);
}

void main() {
    vec2 uv = u_crop_rect.xy + v_uv * u_crop_rect.zw;
    vec3 base_lin = (u_use_bicubic != 0) ? sample_bicubic(u_base_lin, uv) : texture(u_base_lin, uv).rgb;
    vec3 acc_lin = clamp(texture(u_acc_lin, uv).rgb * u_inv_total, 0.0, 1.0);

    vec3 base_srgb = pow(clamp(base_lin, 0.0, 1.0), vec3(u_gamma));
    vec3 blur_srgb = pow(clamp(acc_lin, 0.0, 1.0), vec3(u_gamma));
    vec3 col = clamp(mix(base_srgb, blur_srgb, clamp(u_intensity, 0.0, 1.0)), 0.0, 1.0);

    vec3 out_c = (u_swap_rb != 0) ? col.bgr : col.rgb;
    fragColor = vec4(out_c, 1.0);
}
"""

NV12_Y_FS = """
#version 330
in vec2 v_uv;
out float fragY;
uniform sampler2D u_rgb;
uniform int u_bt709;
void main() {
    vec3 rgb = texture(u_rgb, v_uv).rgb;
    vec3 coeffs = (u_bt709 != 0) ? vec3(0.2126, 0.7152, 0.0722) : vec3(0.2990, 0.5870, 0.1140);
    float y = dot(rgb, coeffs);
    fragY = (16.0 + 219.0 * clamp(y, 0.0, 1.0)) / 255.0;
}
"""

NV12_UV_FS = """
#version 330
in vec2 v_uv;
out vec2 fragUV;
uniform sampler2D u_rgb;
uniform vec2 u_texel;
uniform int u_bt709;
void main() {
    vec3 c00 = texture(u_rgb, v_uv + vec2(-0.25, -0.25) * u_texel).rgb;
    vec3 c10 = texture(u_rgb, v_uv + vec2( 0.25, -0.25) * u_texel).rgb;
    vec3 c01 = texture(u_rgb, v_uv + vec2(-0.25,  0.25) * u_texel).rgb;
    vec3 c11 = texture(u_rgb, v_uv + vec2( 0.25,  0.25) * u_texel).rgb;
    vec3 rgb = 0.25 * (c00 + c10 + c01 + c11);
    vec3 u_c = (u_bt709 != 0) ? vec3(-0.114572, -0.385428, 0.5) : vec3(-0.168736, -0.331264, 0.5);
    vec3 v_c = (u_bt709 != 0) ? vec3(0.5, -0.454153, -0.045847) : vec3(0.5, -0.418688, -0.081312);
    float u = dot(rgb, u_c) * (224.0 / 255.0) + 128.0 / 255.0;
    float v = dot(rgb, v_c) * (224.0 / 255.0) + 128.0 / 255.0;
    fragUV = clamp(vec2(u, v), 0.0, 1.0);
}
"""


def log_msg(category: str, msg: str):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [{category}] {msg}", flush=True)


@dataclass(frozen=True)
class BlurSpec:
    offsets: tuple
    weights: np.ndarray
    total_w: float
    recursive: bool
    r: float = 0.0
    w_new: float = 0.0
    w_old: float = 0.0
    window_len: int = 1


OSU_MOD_HR = 1 << 4
OSU_MOD_DT = 1 << 6
OSU_MOD_HT = 1 << 8
OSU_MOD_NC = 1 << 9


def format_osu_mods(mods: int) -> str:
    flags = [
        (1 << 0, "NF"), (1 << 1, "EZ"), (1 << 2, "TD"), (1 << 3, "HD"),
        (OSU_MOD_HR, "HR"), (1 << 5, "SD"), (OSU_MOD_DT, "DT"), (1 << 7, "RX"),
        (OSU_MOD_HT, "HT"), (OSU_MOD_NC, "NC"), (1 << 10, "FL"), (1 << 12, "SO"),
        (1 << 13, "AP"), (1 << 14, "PF"),
    ]
    names = [name for bit, name in flags if (mods & bit)]
    if "NC" in names and "DT" in names:
        names.remove("DT")
    if "PF" in names and "SD" in names:
        names.remove("SD")
    return "+" + "".join(names) if names else ""


@dataclass
class OsuReplayData:
    source_path: str
    kind: str
    title: str
    times_ms: np.ndarray
    xs_osu: np.ndarray
    ys_osu: np.ndarray
    keys_pressed: np.ndarray
    hit_objects_ms: np.ndarray
    mods_bitmask: int = 0
    speed_multiplier: float = 1.0

    def pos_at_time_osu(self, t_ms: float):
        if len(self.times_ms) == 0:
            return (OSU_PLAYFIELD_W * 0.5, OSU_PLAYFIELD_H * 0.5)
        if t_ms <= self.times_ms[0]:
            return (float(self.xs_osu[0]), float(self.ys_osu[0]))
        if t_ms >= self.times_ms[-1]:
            return (float(self.xs_osu[-1]), float(self.ys_osu[-1]))
        idx = int(np.searchsorted(self.times_ms, t_ms, side="right")) - 1
        idx = max(0, min(len(self.times_ms) - 2, idx))
        t0, t1 = float(self.times_ms[idx]), float(self.times_ms[idx + 1])
        x0, y0 = float(self.xs_osu[idx]), float(self.ys_osu[idx])
        x1, y1 = float(self.xs_osu[idx + 1]), float(self.ys_osu[idx + 1])
        if t1 <= t0:
            return (x0, y0)
        if (t1 - t0) > 500.0:
            return (x0, y0) if (t_ms - t0) < (t1 - t_ms) else (x1, y1)
        alpha = max(0.0, min(1.0, (t_ms - t0) / (t1 - t0)))
        return (x0 + (x1 - x0) * alpha, y0 + (y1 - y0) * alpha)

    def trail_osu(self, t_ms: float, window_ms: float = 160.0, steps: int = 16, min_move_px: float = 2.0):
        if len(self.times_ms) == 0:
            return []
        raw_pts = []
        n_steps = max(2, steps)
        for i in range(n_steps):
            frac = i / float(n_steps - 1)
            ts = t_ms - window_ms * (1.0 - frac)
            raw_pts.append(self.pos_at_time_osu(ts))

        head_x, head_y = raw_pts[-1]
        active = [(head_x, head_y)]
        for px, py in reversed(raw_pts[:-1]):
            prev_x, prev_y = active[-1]
            if math.hypot(prev_x - px, prev_y - py) < min_move_px and len(active) > 1:
                break
            active.append((px, py))
        active.reverse()
        return active if len(active) >= 2 else []


def osu_to_video_coords(x_osu: float, y_osu: float, width: int, height: int):
    pf_w = width * 0.80
    pf_h = height * 0.80
    scale = min(pf_w / OSU_PLAYFIELD_W, pf_h / OSU_PLAYFIELD_H)
    draw_w = OSU_PLAYFIELD_W * scale
    draw_h = OSU_PLAYFIELD_H * scale
    off_x = (width - draw_w) * 0.5
    off_y = (height - draw_h) * 0.5 + height * 0.02
    return (off_x + x_osu * scale, off_y + y_osu * scale)


def _read_uleb128(buf: bytes, pos: int):
    result = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    return result, pos


def _read_osu_string(buf: bytes, pos: int):
    if pos >= len(buf):
        return "", pos
    marker = buf[pos]
    pos += 1
    if marker == 0x00 or marker != 0x0B:
        return "", pos
    length, pos = _read_uleb128(buf, pos)
    end = min(len(buf), pos + length)
    return buf[pos:end].decode("utf-8", errors="replace"), end


def _decompress_osr_payload(data: bytes, start_pos: int, declared_len: int) -> str:
    candidates = []
    if declared_len > 0 and start_pos + declared_len <= len(data):
        candidates.append(data[start_pos:start_pos + declared_len])
    if start_pos < len(data):
        candidates.append(data[start_pos:])

    scan_from = max(0, start_pos - 64)
    for i in range(scan_from, len(data) - 14):
        if data[i] == 0x5D and data[i + 1] == 0x00 and data[i + 2] == 0x00:
            candidates.append(data[i:])

    for blob in candidates:
        if not blob:
            continue
        for fmt in (lzma.FORMAT_ALONE, lzma.FORMAT_AUTO, lzma.FORMAT_XZ):
            try:
                txt = lzma.decompress(blob, format=fmt).decode("utf-8", errors="replace")
                if "|" in txt and "," in txt:
                    return txt
            except Exception:
                pass
        if len(blob) > 13:
            props = blob[:5]
            for off in (13, 5):
                try:
                    dec = lzma.LZMADecompressor(
                        format=lzma.FORMAT_RAW,
                        filters=[lzma._decode_filter_properties(lzma.FILTER_LZMA1, props)],
                    )
                    out = dec.decompress(blob[off:])
                    if out:
                        txt = out.decode("utf-8", errors="replace")
                        if "|" in txt and "," in txt:
                            return txt
                except Exception:
                    pass
        for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS, zlib.MAX_WBITS | 16):
            try:
                txt = zlib.decompress(blob, wbits=wbits).decode("utf-8", errors="replace")
                if "|" in txt and "," in txt:
                    return txt
            except Exception:
                pass

    raise ValueError("LZMA unpack error (.osr)")


def parse_osu_file(path: str) -> OsuReplayData:
    ext = os.path.splitext(path)[1].lower()
    base_name = os.path.basename(path)

    if ext == ".osr":
        with open(path, "rb") as f:
            data = f.read()

        pos = 0
        if len(data) < 15:
            raise ValueError(".osr header too short")
        pos += 5
        _beatmap_hash, pos = _read_osu_string(data, pos)
        player_name, pos = _read_osu_string(data, pos)
        _replay_hash, pos = _read_osu_string(data, pos)

        stats_fmt = "<hhhhhhih?i"
        stats_sz = struct.calcsize(stats_fmt)
        if pos + stats_sz > len(data):
            raise ValueError(".osr stats truncated")
        stats_vals = struct.unpack_from(stats_fmt, data, pos)
        mods_bitmask = int(stats_vals[-1]) & 0xFFFFFFFF
        pos += stats_sz
        _life_graph, pos = _read_osu_string(data, pos)
        if pos + 8 > len(data):
            raise ValueError(".osr timestamp truncated")
        pos += 8

        if pos + 4 > len(data):
            raise ValueError(".osr payload length missing")
        comp_len = struct.unpack_from("<i", data, pos)[0]
        pos += 4

        raw_str = _decompress_osr_payload(data, pos, comp_len)

        has_hr = bool(mods_bitmask & OSU_MOD_HR)
        if (mods_bitmask & OSU_MOD_DT) or (mods_bitmask & OSU_MOD_NC):
            speed_mul = 1.5
        elif mods_bitmask & OSU_MOD_HT:
            speed_mul = 0.75
        else:
            speed_mul = 1.0

        cur_t = 0.0
        t_list, x_list, y_list, k_list = [], [], [], []
        for entry in raw_str.split(","):
            entry = entry.strip()
            if not entry:
                continue
            parts = entry.split("|")
            if len(parts) < 4:
                continue
            try:
                dt = float(parts[0])
                x = float(parts[1])
                y = float(parts[2])
                keys = int(float(parts[3]))
            except ValueError:
                continue
            if dt == -12345 or (dt < -1000 and not t_list):
                continue
            cur_t += max(0.0, dt)
            if has_hr:
                y = OSU_PLAYFIELD_H - y
            t_list.append(cur_t / speed_mul)
            x_list.append(x)
            y_list.append(y)
            k_list.append(keys)

        if not t_list:
            raise ValueError("No replay frames found")

        mods_str = format_osu_mods(mods_bitmask)
        mod_suffix = f" {mods_str}" if mods_str else ""
        return OsuReplayData(
            source_path=path,
            kind="osr",
            title=f"{player_name or 'Player'}{mod_suffix} ({base_name})",
            times_ms=np.array(t_list, dtype=np.float64),
            xs_osu=np.array(x_list, dtype=np.float64),
            ys_osu=np.array(y_list, dtype=np.float64),
            keys_pressed=np.array(k_list, dtype=np.int32),
            hit_objects_ms=np.zeros(0, dtype=np.float64),
            mods_bitmask=mods_bitmask,
            speed_multiplier=speed_mul,
        )

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    section = ""
    title_meta = base_name
    artist_meta = ""
    objs = []
    for raw_ln in lines:
        ln = raw_ln.strip()
        if not ln or ln.startswith("//"):
            continue
        if ln.startswith("[") and ln.endswith("]"):
            section = ln
            continue
        if section == "[Metadata]":
            if ln.startswith("Title:"):
                title_meta = ln.split(":", 1)[1].strip() or title_meta
            elif ln.startswith("Artist:"):
                artist_meta = ln.split(":", 1)[1].strip()
        elif section == "[HitObjects]":
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 3:
                try:
                    x, y, t = float(parts[0]), float(parts[1]), float(parts[2])
                    objs.append((t, x, y))
                except ValueError:
                    continue

    if not objs:
        raise ValueError("No HitObjects in .osu")

    objs.sort(key=lambda item: item[0])
    times_arr = np.array([o[0] for o in objs], dtype=np.float64)
    label = f"{artist_meta} - {title_meta}" if artist_meta else title_meta

    return OsuReplayData(
        source_path=path,
        kind="osu",
        title=f"{label} ({base_name})",
        times_ms=times_arr,
        xs_osu=np.array([o[1] for o in objs], dtype=np.float64),
        ys_osu=np.array([o[2] for o in objs], dtype=np.float64),
        keys_pressed=np.zeros(len(objs), dtype=np.int32),
        hit_objects_ms=times_arr.copy(),
    )


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def nvenc_available(ffmpeg_bin):
    if not ffmpeg_bin:
        return False, "ffmpeg not found"
    try:
        r = subprocess.run(
            [
                ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=256x256:rate=30:duration=0.2",
                "-c:v", "h264_nvenc",
                "-preset", "fast",
                "-cq", "20",
                "-pix_fmt", "yuv420p",
                "-frames:v", "5",
                "-f", "null", "-",
            ],
            capture_output=True, timeout=20, creationflags=NO_WINDOW,
        )
        return r.returncode == 0, r.stderr.decode(errors="replace").strip()
    except Exception as exc:
        return False, str(exc)


def get_system_ram_gb():
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / (1024 ** 3))
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024 ** 3))
    except Exception:
        pass
    return 0


def get_cpu_info():
    logical = os.cpu_count() or 1
    physical = None
    cpu_name = ""

    if os.name == "nt":
        try:
            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as k:
                val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                cpu_name = " ".join(str(val).split())
        except Exception:
            pass

        try:
            kernel32 = ctypes.windll.kernel32
            buf_len = ctypes.c_ulong(0)
            kernel32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(buf_len))
            if buf_len.value > 0:
                buf = ctypes.create_string_buffer(buf_len.value)
                if kernel32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(buf_len)):
                    offset = 0
                    phys_count = 0
                    while offset < buf_len.value:
                        rel = ctypes.c_uint32.from_buffer(buf, offset).value
                        sz = ctypes.c_uint32.from_buffer(buf, offset + 4).value
                        if rel == 0 and sz > 0:
                            phys_count += 1
                        if sz <= 0:
                            break
                        offset += sz
                    if phys_count > 0:
                        physical = phys_count
        except Exception:
            pass

    if not cpu_name:
        cpu_name = "CPU"

    if physical and physical != logical:
        topo = f"{physical}c/{logical}t"
    elif physical:
        topo = f"{physical}c"
    else:
        topo = f"{logical}t"

    return cpu_name, topo, logical


def build_blur_spec(samples, decay, symmetric) -> BlurSpec:
    samples = max(2, int(samples))
    decay = max(0.01, float(decay))
    if symmetric:
        half = max(1, samples // 2)
        offsets = list(range(-half, half + 1))
        raw_w = [float(np.exp(-decay * (abs(o) / half))) for o in offsets]
    else:
        denom = max(1, samples - 1)
        offsets = list(range(-samples + 1, 1))
        raw_w = [float(np.exp(-decay * (abs(o) / denom))) for o in offsets]

    filtered = [(o, w) for o, w in zip(offsets, raw_w) if w >= WEIGHT_THRESHOLD]
    if len(filtered) < 2:
        filtered = list(zip(offsets[-2:], raw_w[-2:])) if len(offsets) >= 2 else list(zip(offsets, raw_w))

    f_offsets = tuple(item[0] for item in filtered)
    weights = np.array([item[1] for item in filtered], dtype=np.float32)
    total = float(weights.sum())
    if total <= 1e-8 or not np.isfinite(total):
        weights = np.full(len(f_offsets), 1.0 / max(1, len(f_offsets)), dtype=np.float32)
        total = float(weights.sum())

    recursive = False
    r = 0.0
    w_new = 0.0
    w_old = 0.0
    window_len = len(f_offsets)

    if not symmetric and len(f_offsets) >= 2:
        expected_offsets = tuple(range(-len(f_offsets) + 1, 1))
        if f_offsets == expected_offsets:
            denom = max(1, samples - 1)
            r_cand = float(math.exp(-decay / denom))
            ratios_ok = True
            for i in range(1, len(filtered)):
                prev_w = filtered[i - 1][1]
                cur_w = filtered[i][1]
                if cur_w <= 1e-9 or abs((prev_w / cur_w) - r_cand) > 1e-4:
                    ratios_ok = False
                    break
            if ratios_ok:
                recursive = True
                r = r_cand
                w_new = float(filtered[-1][1])
                w_old = float(filtered[0][1]) * r

    return BlurSpec(
        offsets=f_offsets,
        weights=weights,
        total_w=total,
        recursive=recursive,
        r=r,
        w_new=w_new,
        w_old=w_old,
        window_len=window_len,
    )


# ---------------------------------------------------------------------------
# Эффекты картинки и оверлеи реплея (одни и те же параметры для GPU и CPU)
# ---------------------------------------------------------------------------
# (ключ, подпись, мин, макс, по умолчанию, шагов, формат)
FX_TABS = {
    "color": [
        ("brightness", "яркость", -0.4, 0.4, 0.0, 80, "{:+.2f}"),
        ("contrast", "контраст", 0.5, 1.8, 1.0, 130, "{:.2f}"),
        ("saturation", "насыщенность", 0.0, 2.0, 1.0, 100, "{:.2f}"),
        ("temperature", "температура", -1.0, 1.0, 0.0, 100, "{:+.2f}"),
        ("hue", "оттенок", -180.0, 180.0, 0.0, 72, "{:+.0f}°"),
        ("invert", "инверсия", 0.0, 1.0, 0.0, 1, "{:.0f}"),
    ],
    "fx": [
        ("bloom", "свечение (bloom)", 0.0, 1.5, 0.0, 60, "{:.2f}"),
        ("bloom_thr", "порог свечения", 0.2, 0.95, 0.6, 75, "{:.2f}"),
        ("sharpen", "резкость", 0.0, 2.0, 0.0, 40, "{:.2f}"),
        ("chroma", "хром. аберрация", 0.0, 1.0, 0.0, 50, "{:.2f}"),
        ("vignette", "виньетка", 0.0, 1.0, 0.0, 50, "{:.2f}"),
        ("grain", "зерно", 0.0, 1.0, 0.0, 50, "{:.2f}"),
        ("scanlines", "полосы (VHS)", 0.0, 1.0, 0.0, 50, "{:.2f}"),
        ("letterbox", "кино-полосы", 0.0, 0.2, 0.0, 40, "{:.2f}"),
        ("fade_in", "появление, сек", 0.0, 5.0, 0.0, 50, "{:.1f}s"),
        ("fade_out", "затухание, сек", 0.0, 5.0, 0.0, 50, "{:.1f}s"),
    ],
    "replay": [
        ("trail", "след курсора", 0.0, 1.0, 0.0, 50, "{:.2f}"),
        ("trail_ms", "длина следа", 40.0, 600.0, 180.0, 56, "{:.0f}ms"),
        ("trail_width", "толщина следа", 1.0, 30.0, 8.0, 29, "{:.0f}px"),
        ("trail_hue", "цвет следа", 0.0, 360.0, 200.0, 72, "{:.0f}°"),
        ("ring", "кольцо на курсоре", 0.0, 1.0, 0.0, 50, "{:.2f}"),
        ("ring_size", "размер кольца", 6.0, 80.0, 24.0, 74, "{:.0f}px"),
        ("ripple", "волны от кликов", 0.0, 1.0, 0.0, 50, "{:.2f}"),
        ("ripple_size", "размер волны", 20.0, 160.0, 60.0, 70, "{:.0f}px"),
        ("keys", "показ клавиш", 0.0, 1.0, 0.0, 50, "{:.2f}"),
        ("keys_size", "размер клавиш", 0.5, 2.0, 1.0, 30, "{:.2f}x"),
        ("punch", "зум в такт кликам", 0.0, 0.2, 0.0, 40, "{:.2f}"),
    ],
}
FX_DEFAULTS = {row[0]: row[4] for rows in FX_TABS.values() for row in rows}

ENCODER_SPEEDS = {
    # название: (пресет NVENC, пресет x264)
    "быстро": ("p1", "ultrafast"),
    "баланс": ("p3", "superfast"),
    "качество": ("p6", "medium"),
}


class ClickTrack:
    """Нажатия из реплея: для волн, зума в такт и счётчиков клавиш."""

    def __init__(self, data):
        self.times = data.times_ms
        keys = data.keys_pressed.astype(np.int64)
        if data.kind == "osr":
            self.states = [
                (keys & 4) != 0, (keys & 8) != 0,                    # K1, K2
                ((keys & 1) != 0) & ((keys & 4) == 0),               # M1
                ((keys & 2) != 0) & ((keys & 8) == 0),               # M2
            ]
            self.presses = [self.times[s & ~np.r_[False, s[:-1]]] for s in self.states]
            self.clicks = np.sort(np.concatenate(self.presses))
        else:
            self.states = None
            self.presses = None
            self.clicks = data.hit_objects_ms

    def recent(self, t_ms, window_ms):
        a = np.searchsorted(self.clicks, t_ms - window_ms, side="left")
        b = np.searchsorted(self.clicks, t_ms, side="right")
        return self.clicks[a:b]

    def punch(self, t_ms):
        hits = self.recent(t_ms, 400.0)
        return math.exp(-(t_ms - float(hits[-1])) / 90.0) if len(hits) else 0.0

    def key_state(self, t_ms):
        if self.states is None or len(self.times) == 0:
            return None
        i = int(np.searchsorted(self.times, t_ms, side="right")) - 1
        out = []
        for state, presses in zip(self.states, self.presses):
            down = bool(state[i]) if i >= 0 else False
            out.append((down, int(np.searchsorted(presses, t_ms, side="right"))))
        return out


def _hue_bgr(deg):
    px = np.uint8([[[int(deg / 2) % 180, 210, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0])


def _premul(bgr, alpha):
    a = max(0.0, min(1.0, float(alpha)))
    return (int(bgr[0] * a), int(bgr[1] * a), int(bgr[2] * a), int(255 * a))


def draw_replay_layer(w, h, fx, data, clicks, t_ms, crop_box, src_w, src_h):
    """BGRA-слой (с умноженной альфой) в координатах камеры, или None."""
    if data is None or not any(fx[k] > 0.005 for k in ("trail", "ring", "ripple", "keys")):
        return None
    layer = np.zeros((h, w, 4), dtype=np.uint8)
    x0, y0, cw, ch = crop_box
    unit = h / 720.0

    def view(t):
        px, py = osu_to_video_coords(*data.pos_at_time_osu(t), src_w, src_h)
        return (int(round((px - x0) * w / cw)), int(round((py - y0) * h / ch)))

    color = _hue_bgr(fx["trail_hue"])
    if fx["trail"] > 0.005:
        steps = 28
        pts = [view(t_ms - fx["trail_ms"] * (1.0 - i / steps)) for i in range(steps + 1)]
        for i in range(1, len(pts)):
            frac = i / steps
            thick = max(1, int(round(fx["trail_width"] * unit * frac)))
            cv2.line(layer, pts[i - 1], pts[i], _premul(color, fx["trail"] * frac), thick, cv2.LINE_AA)

    if fx["ripple"] > 0.005:
        for hit in clicks.recent(t_ms, 350.0):
            age = (t_ms - float(hit)) / 350.0
            radius = max(2, int(fx["ripple_size"] * unit * (0.25 + 0.75 * age)))
            cv2.circle(layer, view(float(hit)), radius, _premul(color, fx["ripple"] * (1.0 - age)),
                       max(1, int(round(4 * unit * (1.0 - age)))), cv2.LINE_AA)

    if fx["ring"] > 0.005:
        cv2.circle(layer, view(t_ms), max(2, int(fx["ring_size"] * unit)),
                   _premul((255, 255, 255), fx["ring"]), max(1, int(round(2.5 * unit))), cv2.LINE_AA)

    states = clicks.key_state(t_ms) if fx["keys"] > 0.005 else None
    if states:
        size = max(14, int(52 * unit * fx["keys_size"]))
        gap = max(2, size // 8)
        bx = w - size - gap * 2
        by = (h - (size + gap) * 4) // 2
        for i, (name, (down, count)) in enumerate(zip(("K1", "K2", "M1", "M2"), states)):
            top = by + i * (size + gap)
            fill = color if down else (30, 30, 34)
            cv2.rectangle(layer, (bx, top), (bx + size, top + size), _premul(fill, fx["keys"]), -1)
            text = str(count) if count else name
            fs = size / 62.0 * (0.8 if len(text) > 3 else 1.0)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            cv2.putText(layer, text, (bx + (size - tw) // 2, top + (size + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, _premul((255, 255, 255), fx["keys"]),
                        max(1, int(round(1.6 * unit))), cv2.LINE_AA)
    return layer


def color_matrix(fx, fade):
    """Матрица 3x3 и сдвиг в порядке RGB, значения 0..1."""
    luma = np.array([0.299, 0.587, 0.114])
    m = np.eye(3) * fx["saturation"] + (1.0 - fx["saturation"]) * luma[None, :]
    if abs(fx["hue"]) > 0.5:
        a = math.radians(fx["hue"])
        k = np.ones(3) / math.sqrt(3.0)
        cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        rot = math.cos(a) * np.eye(3) + math.sin(a) * cross + (1 - math.cos(a)) * np.outer(k, k)
        m = rot @ m
    t = fx["temperature"]
    m = np.diag([1.0 + 0.22 * t, 1.0, 1.0 - 0.22 * t]) @ m
    c = fx["contrast"]
    m = m * c
    off = np.full(3, 0.5 * (1.0 - c) + fx["brightness"])
    if fx["invert"] >= 0.5:
        m, off = -m, 1.0 - off
    return m * fade, off * fade


def make_post(fx, data, clicks, frame_idx, t_ms, fps, total, crop_box, src_w, src_h, w, h):
    """Всё, что нужно сделать с кадром после блюра и камеры. None, если делать нечего."""
    fade = 1.0
    if fx["fade_in"] > 0.01:
        fade = min(fade, frame_idx / (fx["fade_in"] * fps))
    if fx["fade_out"] > 0.01:
        fade = min(fade, max(0, total - 1 - frame_idx) / (fx["fade_out"] * fps))
    layer = draw_replay_layer(w, h, fx, data, clicks, t_ms, crop_box, src_w, src_h)
    picture = any(
        abs(fx[k] - FX_DEFAULTS[k]) > 0.004
        for k in ("brightness", "contrast", "saturation", "temperature", "hue", "invert",
                  "bloom", "sharpen", "chroma", "vignette", "grain", "scanlines", "letterbox")
    ) or fade < 0.999
    if not picture and layer is None:
        return None
    matrix, offset = color_matrix(fx, max(0.0, fade))
    return {"fx": fx, "matrix": matrix, "offset": offset, "layer": layer, "seed": frame_idx}


_VIGNETTE_CACHE = {}
_NOISE_CACHE = {}


def apply_post_cpu(img, post):
    if post is None:
        return img
    fx = post["fx"]
    h, w = img.shape[:2]
    out = img

    if fx["chroma"] > 0.004:
        k = fx["chroma"] * 0.012
        planes = list(cv2.split(out))
        for ch, scale in ((2, 1.0 + k), (0, 1.0 - k)):
            mat = np.float32([[scale, 0, (w - 1) * 0.5 * (1 - scale)], [0, scale, (h - 1) * 0.5 * (1 - scale)]])
            planes[ch] = cv2.warpAffine(planes[ch], mat, (w, h), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
        out = cv2.merge(planes)

    if fx["sharpen"] > 0.004:
        s = fx["sharpen"]
        kernel = np.float32([[0, -s / 4, 0], [-s / 4, 1 + s, -s / 4], [0, -s / 4, 0]])
        out = cv2.filter2D(out, -1, kernel, borderType=cv2.BORDER_REPLICATE)

    if fx["bloom"] > 0.004:
        thr = fx["bloom_thr"]
        small = cv2.resize(out, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        bright = cv2.convertScaleAbs(cv2.subtract(small, (thr * 255,) * 3 + (0,)), alpha=1.0 / max(0.05, 1 - thr))
        glow = cv2.GaussianBlur(bright, (0, 0), 3.0)
        glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
        out = cv2.addWeighted(out, 1.0, glow, fx["bloom"], 0)

    matrix, offset = post["matrix"], post["offset"]
    if not (np.allclose(matrix, np.eye(3)) and np.allclose(offset, 0)):
        bgr = np.empty((3, 4), dtype=np.float32)
        bgr[:, :3] = matrix[::-1, ::-1]
        bgr[:, 3] = offset[::-1] * 255.0
        out = cv2.transform(out, bgr)

    if fx["vignette"] > 0.004:
        key = (w, h, round(fx["vignette"], 3))
        mask = _VIGNETTE_CACHE.get(key)
        if mask is None:
            xs = (np.arange(w, dtype=np.float32) + 0.5) / w * 2 - 1
            ys = (np.arange(h, dtype=np.float32) + 0.5) / h * 2 - 1
            d = np.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2) / math.sqrt(2.0)
            t = np.clip((d - 0.3) / 0.7, 0, 1)
            gray = np.uint8(255 * (1.0 - fx["vignette"] * t * t * (3 - 2 * t)) + 0.5)
            if len(_VIGNETTE_CACHE) > 4:
                _VIGNETTE_CACHE.clear()
            mask = _VIGNETTE_CACHE[key] = cv2.merge([gray, gray, gray])
        out = cv2.multiply(out, mask, scale=1.0 / 255.0)

    if fx["grain"] > 0.004:
        noise = _NOISE_CACHE.get((w, h))
        if noise is None:
            gray = np.random.default_rng(7).integers(0, 256, (h + 128, w + 128), dtype=np.uint8)
            _NOISE_CACHE.clear()
            noise = _NOISE_CACHE[(w, h)] = cv2.merge([gray, gray, gray])
        ox, oy = (post["seed"] * 37) % 128, (post["seed"] * 91) % 128
        amp = fx["grain"] * 0.24
        out = cv2.addWeighted(out, 1.0, noise[oy:oy + h, ox:ox + w], amp, -127.5 * amp)

    if out is img:
        out = img.copy()

    if fx["scanlines"] > 0.004:
        out[::3] = cv2.convertScaleAbs(out[::3], alpha=1.0 - 0.45 * fx["scanlines"])

    if fx["letterbox"] > 0.004:
        bar = int(round(h * fx["letterbox"]))
        if bar > 0:
            out[:bar] = 0
            out[h - bar:] = 0

    layer = post["layer"]
    if layer is not None:
        bx, by, bw, bh = cv2.boundingRect(layer[:, :, 3])
        if bw and bh:
            roi = layer[by:by + bh, bx:bx + bw]
            inv = cv2.cvtColor(255 - roi[:, :, 3], cv2.COLOR_GRAY2BGR)
            base = cv2.multiply(out[by:by + bh, bx:bx + bw], inv, scale=1.0 / 255.0)
            out[by:by + bh, bx:bx + bw] = cv2.add(base, roi[:, :, :3])
    return out


BLOOM_FS = """
#version 330
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
uniform vec2 u_step;
uniform float u_thr;
uniform int u_bright;
void main() {
    if (u_bright != 0) {
        vec3 c = vec3(0.0);
        for (int x = 0; x < 2; x++)
            for (int y = 0; y < 2; y++)
                c += texture(u_tex, v_uv + (vec2(x, y) * 2.0 - 1.0) * u_step).rgb;
        fragColor = vec4(max(c * 0.25 - u_thr, 0.0) / max(0.05, 1.0 - u_thr), 1.0);
        return;
    }
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int i = -8; i <= 8; i++) {
        float w = exp(-float(i * i) / 18.0);
        sum += texture(u_tex, v_uv + u_step * float(i)).rgb * w;
        total += w;
    }
    fragColor = vec4(sum / total, 1.0);
}
"""

# текстуры хранят BGR, строка v_uv.y = 0 соответствует низу картинки
POST_FS = """
#version 330
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_img;
uniform sampler2D u_glow;
uniform sampler2D u_layer;
uniform vec2 u_texel;
uniform vec2 u_size;
uniform mat3 u_matrix;
uniform vec3 u_offset;
uniform float u_bloom;
uniform float u_sharpen;
uniform float u_chroma;
uniform float u_vignette;
uniform float u_grain;
uniform float u_scan;
uniform float u_letterbox;
uniform float u_seed;
uniform int u_has_layer;
uniform int u_swap_rb;

vec3 fetch(vec2 uv) {
    vec3 c = texture(u_img, uv).rgb;
    if (u_chroma > 0.0) {
        float k = u_chroma * 0.012;
        c.r = texture(u_img, 0.5 + (uv - 0.5) / (1.0 - k)).r;
        c.b = texture(u_img, 0.5 + (uv - 0.5) / (1.0 + k)).b;
    }
    return c;
}

void main() {
    vec3 c = fetch(v_uv);
    if (u_sharpen > 0.0) {
        vec3 n = fetch(v_uv + vec2(u_texel.x, 0.0)) + fetch(v_uv - vec2(u_texel.x, 0.0))
               + fetch(v_uv + vec2(0.0, u_texel.y)) + fetch(v_uv - vec2(0.0, u_texel.y));
        c = clamp(c * (1.0 + u_sharpen) - n * 0.25 * u_sharpen, 0.0, 1.0);
    }
    if (u_bloom > 0.0) c = clamp(c + texture(u_glow, v_uv).rgb * u_bloom, 0.0, 1.0);

    vec3 rgb = clamp(u_matrix * c.bgr + u_offset, 0.0, 1.0);

    float row = floor((1.0 - v_uv.y) * u_size.y);
    if (u_vignette > 0.0) {
        float d = length(v_uv * 2.0 - 1.0) / sqrt(2.0);
        rgb *= 1.0 - u_vignette * smoothstep(0.3, 1.0, d);
    }
    if (u_grain > 0.0) {
        float n = fract(sin(dot(floor(v_uv * u_size) + u_seed * 17.0, vec2(12.9898, 78.233))) * 43758.5453);
        rgb = clamp(rgb + (n - 0.5) * u_grain * 0.24, 0.0, 1.0);
    }
    if (u_scan > 0.0 && mod(row, 3.0) < 0.5) rgb *= 1.0 - 0.45 * u_scan;
    float bar = floor(u_size.y * u_letterbox + 0.5);
    if (row < bar || row >= u_size.y - bar) rgb = vec3(0.0);

    vec3 bgr = rgb.bgr;
    if (u_has_layer != 0) {
        vec4 l = texture(u_layer, vec2(v_uv.x, 1.0 - v_uv.y));
        bgr = bgr * (1.0 - l.a) + l.rgb;
    }
    fragColor = vec4((u_swap_rb != 0) ? bgr.bgr : bgr, 1.0);
}
"""


class GpuPost:
    """GLSL-проход эффектов поверх готового кадра."""

    def __init__(self, ctx, vbo, w, h):
        self.ctx, self.w, self.h = ctx, w, h
        self.bloom = ctx.program(vertex_shader=QUAD_VS, fragment_shader=BLOOM_FS)
        self.post = ctx.program(vertex_shader=QUAD_VS, fragment_shader=POST_FS)
        self.vao_bloom = ctx.vertex_array(self.bloom, [(vbo, "2f 2f", "in_pos", "in_uv")])
        self.vao_post = ctx.vertex_array(self.post, [(vbo, "2f 2f", "in_pos", "in_uv")])

        def target(size, comps=3):
            tex = ctx.texture(size, comps, dtype="f1")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            return tex, ctx.framebuffer(color_attachments=[tex])

        self.small_size = (max(1, w // 4), max(1, h // 4))
        self.tex, self.fbo = target((w, h))
        self.glow_a, self.glow_fa = target(self.small_size)
        self.glow_b, self.glow_fb = target(self.small_size)
        self.layer = ctx.texture((w, h), 4, dtype="f1")
        self.layer.filter = (moderngl.LINEAR, moderngl.LINEAR)

    def _bloom_pass(self, src, dst_fbo, step, bright, thr):
        dst_fbo.use()
        self.ctx.viewport = (0, 0, *self.small_size)
        p = self.bloom
        p["u_flip_y"].value = 0
        p["u_tex"].value = 0
        p["u_step"].value = step
        p["u_bright"].value = bright
        p["u_thr"].value = float(thr)
        src.use(location=0)
        self.vao_bloom.render(moderngl.TRIANGLE_STRIP)

    def render(self, src_tex, post, want_rgb):
        fx = post["fx"]
        if fx["bloom"] > 0.004:
            sw, sh = self.small_size
            self._bloom_pass(src_tex, self.glow_fa, (1.0 / self.w, 1.0 / self.h), 1, fx["bloom_thr"])
            self._bloom_pass(self.glow_a, self.glow_fb, (1.0 / sw, 0.0), 0, 0.0)
            self._bloom_pass(self.glow_b, self.glow_fa, (0.0, 1.0 / sh), 0, 0.0)
        has_layer = post["layer"] is not None
        if has_layer:
            self.layer.write(post["layer"])

        self.fbo.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        p = self.post
        values = {
            "u_flip_y": 0, "u_img": 0, "u_glow": 1, "u_layer": 2,
            "u_texel": (1.0 / self.w, 1.0 / self.h), "u_size": (float(self.w), float(self.h)),
            "u_offset": tuple(float(v) for v in post["offset"]),
            "u_bloom": float(fx["bloom"]) if fx["bloom"] > 0.004 else 0.0,
            "u_sharpen": float(fx["sharpen"]), "u_chroma": float(fx["chroma"]),
            "u_vignette": float(fx["vignette"]), "u_grain": float(fx["grain"]),
            "u_scan": float(fx["scanlines"]), "u_letterbox": float(fx["letterbox"]),
            "u_seed": float(post["seed"] % 997), "u_has_layer": int(has_layer), "u_swap_rb": int(want_rgb),
        }
        for name, value in values.items():
            p[name].value = value
        # mat3 в GLSL хранится по столбцам
        p["u_matrix"].value = tuple(float(v) for v in post["matrix"].T.ravel())
        src_tex.use(location=0)
        self.glow_a.use(location=1)
        self.layer.use(location=2)
        self.vao_post.render(moderngl.TRIANGLE_STRIP)
        return self.tex, self.fbo


class CpuFastBlender:
    def __init__(self, gamma, cache_size=96):
        self.gamma = max(0.05, float(gamma))
        self.inv_gamma = 1.0 / self.gamma
        self.use_gamma = abs(self.gamma - 1.0) > 1e-4

        u8_space = np.arange(256, dtype=np.float32) / 255.0
        self.to_lin_lut = np.power(u8_space, self.inv_gamma).astype(np.float32) if self.use_gamma else u8_space

        self.inv_lut_size = 4096
        inv_space = np.linspace(0.0, 1.0, self.inv_lut_size, dtype=np.float32)
        self.to_srgb_lut = (np.power(inv_space, self.gamma) * 255.0 if self.use_gamma else inv_space * 255.0).astype(np.float32)

        self.cache = OrderedDict()
        self.cache_lock = threading.Lock()
        self.cache_size = max(16, int(cache_size))
        self.rec_acc = None
        self.rec_last_idx = None
        self.rec_steps_since_sync = 0

    def reset_recursion(self):
        self.rec_acc = None
        self.rec_last_idx = None
        self.rec_steps_since_sync = 0

    def get_linear(self, idx, frame_bgr):
        with self.cache_lock:
            cached = self.cache.get(idx)
            if cached is not None:
                self.cache.move_to_end(idx)
                return cached
        lin = cv2.LUT(frame_bgr, self.to_lin_lut)
        with self.cache_lock:
            while len(self.cache) >= self.cache_size:
                self.cache.popitem(last=False)
            self.cache[idx] = lin
        return lin

    def _lin_to_u8(self, lin_arr):
        # значения здесь неотрицательны, насыщение до 255 делает convertScaleAbs
        out = cv2.pow(lin_arr, self.gamma) if self.use_gamma else lin_arr
        return cv2.convertScaleAbs(out, alpha=255.0)

    def _weighted_sum(self, frames_dict, target_idx, max_idx_available, spec, like):
        acc = np.zeros_like(like)
        for off, w in zip(spec.offsets, spec.weights):
            s_idx = min(max(0, target_idx + off), max_idx_available)
            f_img = frames_dict.get(s_idx)
            if f_img is not None:
                cv2.scaleAdd(self.get_linear(s_idx, f_img), float(w), acc, acc)
        return acc

    def render_frame(self, frames_dict, target_idx, max_idx_available, spec: BlurSpec, intensity, allow_recursive=True):
        base_bgr = frames_dict[target_idx]
        if intensity <= 0.005 or len(spec.offsets) <= 1:
            return base_bgr

        base_lin = self.get_linear(target_idx, base_bgr)

        if allow_recursive and spec.recursive and target_idx >= spec.window_len - 1:
            need_full = (
                self.rec_acc is None
                or self.rec_last_idx is None
                or target_idx != self.rec_last_idx + 1
                or self.rec_steps_since_sync >= RECURSIVE_SYNC_EVERY
            )
            if need_full:
                acc = np.zeros_like(base_lin, dtype=np.float32)
                for off, w in zip(spec.offsets, spec.weights):
                    s_idx = min(max(0, target_idx + off), max_idx_available)
                    f_img = frames_dict.get(s_idx)
                    if f_img is not None:
                        acc += self.get_linear(s_idx, f_img) * float(w)
                self.rec_acc = acc
                self.rec_last_idx = target_idx
                self.rec_steps_since_sync = 0
            else:
                new_idx = min(max(0, target_idx + spec.offsets[-1]), max_idx_available)
                old_raw_idx = target_idx + spec.offsets[0] - 1
                new_lin = self.get_linear(new_idx, frames_dict.get(new_idx, base_bgr))
                acc = self.rec_acc * spec.r + new_lin * spec.w_new
                if old_raw_idx >= 0:
                    old_idx = min(old_raw_idx, max_idx_available)
                    old_frame = frames_dict.get(old_idx)
                    if old_frame is not None:
                        acc -= self.get_linear(old_idx, old_frame) * spec.w_old
                self.rec_acc = np.maximum(acc, 0.0)
                self.rec_last_idx = target_idx
                self.rec_steps_since_sync += 1

            blended_lin = self.rec_acc * (1.0 / max(1e-6, spec.total_w))
        else:
            acc = self._weighted_sum(frames_dict, target_idx, max_idx_available, spec, base_lin)
            blended_lin = acc * (1.0 / max(1e-6, spec.total_w))

        out_lin = cv2.addWeighted(base_lin, 1.0 - intensity, blended_lin, float(intensity), 0.0)
        return self._lin_to_u8(out_lin)


class CursorCameraTracker:
    def __init__(self, width, height, lookahead_frames=4):
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.lookahead_frames = max(0, int(lookahead_frames))
        self.last_pos = (self.width * 0.5, self.height * 0.5)
        self.cam_center = (self.width * 0.5, self.height * 0.5)
        self.pos_window = deque(maxlen=self.lookahead_frames)  # прошлые позиции курсора
        self.has_target = False
        self.primed = False
        self._raw_cache = OrderedDict()

    def reset(self):
        self.last_pos = (self.width * 0.5, self.height * 0.5)
        self.cam_center = (self.width * 0.5, self.height * 0.5)
        self.pos_window.clear()
        self.has_target = False
        self.primed = False
        self._raw_cache.clear()

    def locate(self, frame_bgr, override_pos=None, ahead=()):
        """Курсор в координатах исходного видео: текущий кадр + будущие [(кадр, позиция реплея)]."""
        cur, _ = self.detect_cursor(frame_bgr, override_pos=override_pos)
        saved = self.last_pos
        future = [self.detect_cursor(f, override_pos=o)[0] for f, o in ahead]
        self.last_pos = saved
        return cur, future

    def detect_cursor(self, frame_bgr, override_pos=None):
        if override_pos is not None:
            det_x = max(0.0, min(float(self.width), float(override_pos[0])))
            det_y = max(0.0, min(float(self.height), float(override_pos[1])))
            self.last_pos = (det_x, det_y)
            self.has_target = True
            return self.last_pos, True

        if frame_bgr is None or frame_bgr.size == 0:
            return self.last_pos, False

        h, w = frame_bgr.shape[:2]
        found = self._raw_cache.get(id(frame_bgr))
        if found is None or found[0] is not frame_bgr:
            found = (frame_bgr, self._find_cursor(frame_bgr))
            self._raw_cache[id(frame_bgr)] = found
            while len(self._raw_cache) > 12:
                self._raw_cache.popitem(last=False)
        if found[1] is None:
            return self.last_pos, False
        det_x, det_y = found[1]

        if self.has_target:
            max_step = max(w, h) * 0.30
            dx = det_x - self.last_pos[0]
            dy = det_y - self.last_pos[1]
            dist = math.hypot(dx, dy)
            if dist > max_step and dist > 1e-5:
                det_x = self.last_pos[0] + dx * (max_step / dist)
                det_y = self.last_pos[1] + dy * (max_step / dist)

        self.last_pos = (det_x, det_y)
        self.has_target = True
        return self.last_pos, True

    def _find_cursor(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        scale = 0.25 if max(w, h) >= 960 else 0.5
        sw = max(32, int(w * scale))
        sh = max(24, int(h * scale))
        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g_narrow = cv2.GaussianBlur(gray, (5, 5), 1.2)
        g_wide = cv2.GaussianBlur(gray, (21, 21), 6.0)
        dog = np.maximum(0.0, g_narrow - g_wide * 0.85)
        score = dog * 0.75 + np.maximum(0.0, g_narrow - 70.0) * 0.25

        _, max_val, _, max_loc = cv2.minMaxLoc(score)
        if max_val < 22.0:
            return None

        px, py = max_loc
        r = max(4, int(min(sw, sh) * 0.045))
        x0, x1 = max(0, px - r), min(sw, px + r + 1)
        y0, y1 = max(0, py - r), min(sh, py + r + 1)
        patch = score[y0:y1, x0:x1]
        mask = np.maximum(0.0, patch - max_val * 0.55)
        s = float(mask.sum())

        if s > 1e-4:
            ys, xs = np.mgrid[y0:y1, x0:x1]
            cx_s = float((xs * mask).sum() / s)
            cy_s = float((ys * mask).sum() / s)
        else:
            cx_s, cy_s = float(px), float(py)

        return (cx_s / sw) * w, (cy_s / sh) * h

    def effective_pull(self, pull, zoom, has_replay_override=False):
        return max(0.0, min(1.0, float(pull)))

    def _smoothed_cursor_pos(self, cursor_pos, w, h, smooth, ahead_pos=(), zoom=1.0):
        past = list(self.pos_window)
        window = past + [cursor_pos] + list(ahead_pos)
        center_i = len(past)
        span = max(1.0, self.lookahead_frames + 0.5)
        weights = [max(0.25, 1.0 - abs(i - center_i) / span) for i in range(len(window))]
        w_sum = sum(weights)
        avg_x = sum(p[0] * wt for p, wt in zip(window, weights)) / w_sum
        avg_y = sum(p[1] * wt for p, wt in zip(window, weights)) / w_sum
        self.pos_window.append(cursor_pos)

        if not self.primed:
            return avg_x, avg_y

        zoom_clamped = max(1.0, float(zoom))
        view_span = min(w, h) / zoom_clamped
        dead_r = view_span * (0.06 + 0.14 * smooth)

        dx = avg_x - self.cam_center[0]
        dy = avg_y - self.cam_center[1]
        dist = math.hypot(dx, dy)
        if dist <= dead_r:
            return self.cam_center[0], self.cam_center[1]
        if dist > 1e-5:
            scale = (dist - dead_r) / dist
            return self.cam_center[0] + dx * scale, self.cam_center[1] + dy * scale
        return avg_x, avg_y

    def compute_crop_box(self, w, h, cursor_pos, pull, smooth, zoom, has_replay_override=False, ahead_pos=()):
        eff_pull = self.effective_pull(pull, zoom, has_replay_override=has_replay_override)
        smooth = max(0.05, min(0.95, float(smooth)))
        zoom = max(1.0, min(2.0, float(zoom)))

        target_x, target_y = self._smoothed_cursor_pos(
            cursor_pos, w, h, smooth, ahead_pos=ahead_pos, zoom=zoom
        )

        mid_x = w * 0.5
        mid_y = h * 0.5
        desired_x = mid_x * (1.0 - eff_pull) + target_x * eff_pull
        desired_y = mid_y * (1.0 - eff_pull) + target_y * eff_pull

        # первый кадр после сброса: камера сразу на цели, без подлёта из центра
        alpha = max(0.04, min(0.85, 1.0 - smooth * 0.90)) if self.primed else 1.0
        self.primed = True

        nx = self.cam_center[0] + (desired_x - self.cam_center[0]) * alpha
        ny = self.cam_center[1] + (desired_y - self.cam_center[1]) * alpha
        crop_w = max(16, min(w, int(round(w / zoom))))
        crop_h = max(16, min(h, int(round(h / zoom))))
        nx = max(crop_w * 0.5, min(w - crop_w * 0.5, nx))
        ny = max(crop_h * 0.5, min(h - crop_h * 0.5, ny))
        self.cam_center = (nx, ny)

        x0 = max(0, min(w - crop_w, int(round(nx - crop_w * 0.5))))
        y0 = max(0, min(h - crop_h, int(round(ny - crop_h * 0.5))))
        return x0, y0, crop_w, crop_h

    def compute_crop_rect_norm(self, w, h, cursor_pos, pull, smooth, zoom, has_replay_override=False, ahead_pos=()):
        x0, y0, crop_w, crop_h = self.compute_crop_box(
            w, h, cursor_pos, pull, smooth, zoom, has_replay_override=has_replay_override, ahead_pos=ahead_pos
        )
        uv_x0 = x0 / float(w)
        uv_y0 = y0 / float(h)
        uv_w = crop_w / float(w)
        uv_h = crop_h / float(h)
        return (x0, y0, crop_w, crop_h), (uv_x0, uv_y0, uv_w, uv_h)

    @staticmethod
    def crop_frame(frame_bgr, crop_box):
        h, w = frame_bgr.shape[:2]
        x0, y0, crop_w, crop_h = crop_box
        if crop_w >= w and crop_h >= h:
            return frame_bgr
        cropped = frame_bgr[y0:y0 + crop_h, x0:x0 + crop_w]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_CUBIC)


class GpuMotionPipeline:
    def __init__(self, width, height, gamma=1.2, vram_budget_mb=2048, heavy_mode=True, enable_nv12=True):
        self.width = int(width)
        self.height = int(height)
        self.out_w = max(2, self.width - (self.width % 2))
        self.out_h = max(2, self.height - (self.height % 2))
        self.gamma = max(0.05, float(gamma))
        self.inv_gamma = 1.0 / self.gamma
        self.heavy_mode = bool(heavy_mode)
        self.enable_nv12 = bool(enable_nv12)

        self.ctx = moderngl.create_standalone_context(require=330)
        self.renderer = self.ctx.info.get("GL_RENDERER", "?")
        self.version = self.ctx.info.get("GL_VERSION", "?")
        self._nv12_pending = None

        try:
            self.prog_prep = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=PREPARE_FS)
            self.prog_add = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=ADD_WEIGHTED_FS)
            self.prog_rec = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=RECURSE_STEP_FS)
            self.prog_comp = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=COMPOSE_FS)
            self.prog_y = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=NV12_Y_FS)
            self.prog_uv = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=NV12_UV_FS)

            vertices = np.array([
                -1.0, -1.0, 0.0, 0.0,
                 1.0, -1.0, 1.0, 0.0,
                -1.0,  1.0, 0.0, 1.0,
                 1.0,  1.0, 1.0, 1.0,
            ], dtype="f4")
            self.vbo = self.ctx.buffer(vertices.tobytes())
            self.vao_prep = self.ctx.vertex_array(self.prog_prep, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
            self.vao_add = self.ctx.vertex_array(self.prog_add, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
            self.vao_rec = self.ctx.vertex_array(self.prog_rec, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
            self.vao_comp = self.ctx.vertex_array(self.prog_comp, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
            self.vao_y = self.ctx.vertex_array(self.prog_y, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
            self.vao_uv = self.ctx.vertex_array(self.prog_uv, [(self.vbo, "2f 2f", "in_pos", "in_uv")])

            self.upload_tex = self.ctx.texture((self.width, self.height), 3, dtype="f1")
            self.upload_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.upload_tex.repeat_x = False
            self.upload_tex.repeat_y = False

            self.acc_tex_a = self.ctx.texture((self.width, self.height), 4, dtype="f2")
            self.acc_tex_a.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.acc_fbo_a = self.ctx.framebuffer(color_attachments=[self.acc_tex_a])

            self.acc_tex_b = self.ctx.texture((self.width, self.height), 4, dtype="f2")
            self.acc_tex_b.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.acc_fbo_b = self.ctx.framebuffer(color_attachments=[self.acc_tex_b])

            self.comp_tex = self.ctx.texture((self.out_w, self.out_h), 3, dtype="f1")
            self.comp_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.comp_fbo = self.ctx.framebuffer(color_attachments=[self.comp_tex])

            self.y_tex = self.ctx.texture((self.out_w, self.out_h), 1, dtype="f1")
            self.y_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.y_fbo = self.ctx.framebuffer(color_attachments=[self.y_tex])

            self.uv_w = max(1, self.out_w // 2)
            self.uv_h = max(1, self.out_h // 2)
            self.uv_tex = self.ctx.texture((self.uv_w, self.uv_h), 2, dtype="f1")
            self.uv_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.uv_fbo = self.ctx.framebuffer(color_attachments=[self.uv_tex])

            self.nv12_y_bytes = self.out_w * self.out_h
            self.nv12_uv_bytes = self.uv_w * self.uv_h * 2
            self.nv12_total_bytes = self.nv12_y_bytes + self.nv12_uv_bytes
            self.nv12_pbo_a = self.ctx.buffer(reserve=self.nv12_total_bytes)
            self.nv12_pbo_b = self.ctx.buffer(reserve=self.nv12_total_bytes)
            self.post_pass = GpuPost(self.ctx, self.vbo, self.out_w, self.out_h)
        except Exception:
            self.release()
            raise

        bytes_per_cached = max(1, self.width * self.height * 4)
        budget = max(128, int(vram_budget_mb)) * 1024 * 1024
        self.max_pool = max(28, min(96, int(budget * 0.45) // bytes_per_cached))
        self.prep_cache = OrderedDict()
        self._rec_ping = 0
        self._rec_last_idx = None
        self._rec_steps = 0

    def reset_state(self):
        self._rec_ping = 0
        self._rec_last_idx = None
        self._rec_steps = 0
        self._nv12_pending = None

    def _prepare_frame_once(self, idx, frame_bgr):
        cached = self.prep_cache.get(idx)
        if cached is not None:
            self.prep_cache.move_to_end(idx)
            return cached[0]

        if len(self.prep_cache) >= self.max_pool:
            _, (tex, fbo) = self.prep_cache.popitem(last=False)
        else:
            tex = self.ctx.texture((self.width, self.height), 4, dtype="f1")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            fbo = self.ctx.framebuffer(color_attachments=[tex])

        cont = frame_bgr if frame_bgr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(frame_bgr)
        self.upload_tex.write(cont)

        fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.disable(moderngl.BLEND)
        self.prog_prep["u_flip_y"].value = 0
        self.prog_prep["u_src"].value = 0
        self.prog_prep["u_inv_gamma"].value = self.inv_gamma
        self.prog_prep["u_texel"].value = (1.0 / self.width, 1.0 / self.height)
        self.prog_prep["u_heavy"].value = 1 if self.heavy_mode else 0
        self.upload_tex.use(location=0)
        self.vao_prep.render(moderngl.TRIANGLE_STRIP)

        self.prep_cache[idx] = (tex, fbo)
        return tex

    def _build_accumulator(self, frames_dict, target_idx, max_idx_available, spec: BlurSpec, intensity):
        base_bgr = frames_dict[target_idx]
        base_tex = self._prepare_frame_once(target_idx, base_bgr)

        if intensity <= 0.005 or len(spec.offsets) <= 1 or spec.total_w <= 1e-6:
            return base_tex, 1.0

        use_rec = (
            spec.recursive
            and target_idx >= spec.window_len - 1
            and len(frames_dict) >= spec.window_len
            and (max_idx_available - min(frames_dict.keys(), default=target_idx)) >= spec.window_len - 1
        )

        if use_rec:
            need_full = (
                self._rec_last_idx is None
                or target_idx != self._rec_last_idx + 1
                or self._rec_steps >= RECURSIVE_SYNC_EVERY
            )
            dst_fbo = self.acc_fbo_a if self._rec_ping == 0 else self.acc_fbo_b
            dst_tex = self.acc_tex_a if self._rec_ping == 0 else self.acc_tex_b

            if need_full:
                dst_fbo.use()
                self.ctx.viewport = (0, 0, self.width, self.height)
                self.ctx.disable(moderngl.BLEND)
                self.ctx.clear(0.0, 0.0, 0.0, 0.0)
                self.ctx.enable(moderngl.BLEND)
                self.ctx.blend_func = moderngl.ONE, moderngl.ONE
                self.prog_add["u_flip_y"].value = 0
                self.prog_add["u_tex"].value = 0

                for off, w in zip(spec.offsets, spec.weights):
                    s_idx = min(max(0, target_idx + off), max_idx_available)
                    s_img = frames_dict.get(s_idx, base_bgr)
                    s_tex = self._prepare_frame_once(s_idx, s_img)
                    s_tex.use(location=0)
                    self.prog_add["u_scale"].value = float(w)
                    self.vao_add.render(moderngl.TRIANGLE_STRIP)

                self.ctx.disable(moderngl.BLEND)
                self._rec_last_idx = target_idx
                self._rec_steps = 0
                return dst_tex, spec.total_w

            prev_tex = self.acc_tex_a if self._rec_ping == 0 else self.acc_tex_b
            next_ping = 1 - self._rec_ping
            dst_fbo = self.acc_fbo_a if next_ping == 0 else self.acc_fbo_b
            dst_tex = self.acc_tex_a if next_ping == 0 else self.acc_tex_b

            new_idx = min(max(0, target_idx + spec.offsets[-1]), max_idx_available)
            new_tex = self._prepare_frame_once(new_idx, frames_dict.get(new_idx, base_bgr))

            old_raw_idx = target_idx + spec.offsets[0] - 1
            has_old = 0
            old_tex = new_tex
            if old_raw_idx >= 0:
                old_idx = min(old_raw_idx, max_idx_available)
                old_img = frames_dict.get(old_idx)
                if old_img is not None:
                    old_tex = self._prepare_frame_once(old_idx, old_img)
                    has_old = 1

            dst_fbo.use()
            self.ctx.viewport = (0, 0, self.width, self.height)
            self.ctx.disable(moderngl.BLEND)
            p = self.prog_rec
            p["u_flip_y"].value = 0
            p["u_prev_acc"].value = 0
            p["u_new_tex"].value = 1
            p["u_old_tex"].value = 2
            p["u_r"].value = float(spec.r)
            p["u_w_new"].value = float(spec.w_new)
            p["u_w_old"].value = float(spec.w_old)
            p["u_has_old"].value = has_old
            prev_tex.use(location=0)
            new_tex.use(location=1)
            old_tex.use(location=2)
            self.vao_rec.render(moderngl.TRIANGLE_STRIP)

            self._rec_ping = next_ping
            self._rec_last_idx = target_idx
            self._rec_steps += 1
            return dst_tex, spec.total_w

        self.acc_fbo_a.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.clear(0.0, 0.0, 0.0, 0.0)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        self.prog_add["u_flip_y"].value = 0
        self.prog_add["u_tex"].value = 0

        for off, w in zip(spec.offsets, spec.weights):
            s_idx = min(max(0, target_idx + off), max_idx_available)
            s_img = frames_dict.get(s_idx, base_bgr)
            s_tex = self._prepare_frame_once(s_idx, s_img)
            s_tex.use(location=0)
            self.prog_add["u_scale"].value = float(w)
            self.vao_add.render(moderngl.TRIANGLE_STRIP)

        self.ctx.disable(moderngl.BLEND)
        return self.acc_tex_a, spec.total_w

    def _compose_to_fbo(self, frames_dict, target_idx, max_idx_available, spec: BlurSpec, intensity, crop_rect_norm, want_rgb, post=None):
        base_bgr = frames_dict[target_idx]
        base_tex = self._prepare_frame_once(target_idx, base_bgr)
        acc_tex, inv_denom = self._build_accumulator(frames_dict, target_idx, max_idx_available, spec, intensity)

        self.comp_fbo.use()
        self.ctx.viewport = (0, 0, self.out_w, self.out_h)
        self.ctx.disable(moderngl.BLEND)

        cw, ch = crop_rect_norm[2], crop_rect_norm[3]
        use_bicubic = 1 if (cw < 0.995 or ch < 0.995) else 0
        swap_rb = 1 if (want_rgb and post is None) else 0

        c = self.prog_comp
        c["u_flip_y"].value = 1
        c["u_base_lin"].value = 0
        c["u_acc_lin"].value = 1
        c["u_crop_rect"].value = tuple(float(v) for v in crop_rect_norm)
        c["u_src_size"].value = (float(self.width), float(self.height))
        c["u_intensity"].value = float(intensity)
        c["u_gamma"].value = float(self.gamma)
        c["u_inv_total"].value = float(1.0 / max(1e-6, inv_denom))
        c["u_use_bicubic"].value = use_bicubic
        c["u_swap_rb"].value = swap_rb

        base_tex.use(location=0)
        acc_tex.use(location=1)
        self.vao_comp.render(moderngl.TRIANGLE_STRIP)

        if post is None:
            return self.comp_tex, self.comp_fbo
        return self.post_pass.render(self.comp_tex, post, want_rgb)

    def render_bgr(self, frames_dict, target_idx, max_idx_available, spec: BlurSpec, intensity, crop_rect_norm, post=None):
        _, fbo = self._compose_to_fbo(
            frames_dict, target_idx, max_idx_available, spec, intensity, crop_rect_norm, want_rgb=False, post=post
        )
        raw = fbo.read(components=3, alignment=1)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((self.out_h, self.out_w, 3))
        return np.ascontiguousarray(arr[::-1, :, :])

    def _render_nv12_to_pbo(self, frames_dict, target_idx, max_idx_available, spec: BlurSpec, intensity, crop_rect_norm, pbo, post=None):
        result_tex, _ = self._compose_to_fbo(
            frames_dict, target_idx, max_idx_available, spec, intensity, crop_rect_norm, want_rgb=True, post=post
        )

        use_bt709 = 1 if (self.out_w >= 1280 or self.out_h >= 720) else 0
        self.y_fbo.use()
        self.ctx.viewport = (0, 0, self.out_w, self.out_h)
        self.prog_y["u_flip_y"].value = 1
        self.prog_y["u_rgb"].value = 0
        self.prog_y["u_bt709"].value = use_bt709
        result_tex.use(location=0)
        self.vao_y.render(moderngl.TRIANGLE_STRIP)
        self.y_fbo.read_into(pbo, components=1, write_offset=0, alignment=1)

        self.uv_fbo.use()
        self.ctx.viewport = (0, 0, self.uv_w, self.uv_h)
        self.prog_uv["u_flip_y"].value = 1
        self.prog_uv["u_rgb"].value = 0
        self.prog_uv["u_texel"].value = (1.0 / max(1, self.out_w), 1.0 / max(1, self.out_h))
        self.prog_uv["u_bt709"].value = use_bt709
        result_tex.use(location=0)
        self.vao_uv.render(moderngl.TRIANGLE_STRIP)
        self.uv_fbo.read_into(pbo, components=2, write_offset=self.nv12_y_bytes, alignment=1)

    def submit_nv12_async(self, frames_dict, target_idx, max_idx_available, spec: BlurSpec, intensity, crop_rect_norm, post=None):
        cur_pbo = self.nv12_pbo_a if self._nv12_pending is None or self._nv12_pending[1] is self.nv12_pbo_b else self.nv12_pbo_b
        self._render_nv12_to_pbo(
            frames_dict, target_idx, max_idx_available, spec, intensity, crop_rect_norm, cur_pbo, post=post
        )

        prev = self._nv12_pending
        self._nv12_pending = (target_idx, cur_pbo)
        if prev is None:
            return None
        prev_idx, prev_pbo = prev
        return prev_idx, prev_pbo.read()

    def flush_nv12_async(self):
        if self._nv12_pending is None:
            return None
        prev_idx, prev_pbo = self._nv12_pending
        self._nv12_pending = None
        return prev_idx, prev_pbo.read()

    def release(self):
        try:
            self.ctx.release()
        except Exception:
            pass


class OsuMotionBlurApp(ctk.CTk):
    FONT_MONO = "Consolas" if os.name == "nt" else "DejaVu Sans Mono"

    def __init__(self):
        super().__init__()
        log_msg("APP", "init started")

        self.title("osu! motion blur")
        self.geometry("1380x900")
        self.minsize(1120, 760)
        self.configure(fg_color="#111214")

        self.video_path = None
        self.cap = None
        self.total_frames = 0
        self.fps = 60.0
        self.width = 0
        self.height = 0
        self.out_w = 0
        self.out_h = 0
        self.osu_data: OsuReplayData | None = None
        self.is_rendering = False
        self.is_playing = False
        self._playback_job = None
        self._scrub_job = None
        self._resize_job = None
        self._last_ui_frame = None
        self._last_ui_frame_idx = None
        self.stop_flag = False
        self._syncing_preset = False
        self._updating_slider = False
        self._preview_busy = False
        self._last_live_preview_ts = 0.0
        self._preview_cache = {}
        self._preview_cache_order = deque(maxlen=96)
        self._preview_tracker = None
        self._preview_gpu = None
        self._preview_gpu_key = None
        self.last_named_preset = "Classic osu! (60 FPS)"
        self.ffmpeg_exe = find_ffmpeg()
        self.gpu_name = "..."
        self.gpu_error = ""
        self.gpu_name = self._detect_gpu_name()
        self.cpu_name, self.cpu_topo, logical_cpus = get_cpu_info()
        self.ram_gb = get_system_ram_gb()
        self.cpu_threads = max(2, min(32, logical_cpus))
        log_msg("HW", f"GPU={self.gpu_name} | CPU={self.cpu_name} ({self.cpu_topo}) | RAM={self.ram_gb}GB | ffmpeg={self.ffmpeg_exe}")

        self.ui_q = queue.Queue()
        self._offset_ms = DEFAULT_OSU_OFFSET_MS   # копии значений окна для рендер-потока
        self._overlay_on = True
        self._split_compare = False
        self._trim_in = 0
        self._trim_out = None
        self._clicks = None
        self._preview_job = None
        load_user_presets()

        self.sim_w = 320
        self.sim_h = 136
        self.sim_tick = 0
        self.sim_history = deque(maxlen=64)
        self.sim_cam_center = (self.sim_w * 0.5, self.sim_h * 0.5)
        self._init_sim_history()

        self._build_ui()
        self.apply_preset(self.last_named_preset, refresh_preview=False)
        self._poll_ui_queue()
        self._animate_sim_loop()
        self.bind_all("<space>", self._on_space_key)
        self.bind("<Configure>", self._on_window_configure)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        log_msg("APP", "ready")

    def _on_close(self):
        self.stop_flag = True
        self.stop_playback()
        self._release_preview_gpu()
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.destroy()

    def _on_window_configure(self, event):
        if event.widget is not self:
            return
        if self._last_ui_frame is None:
            return
        if self._resize_job is not None:
            try:
                self.after_cancel(self._resize_job)
            except Exception:
                pass
        self._resize_job = self.after(90, self._redraw_cached_ui_frame)

    def _redraw_cached_ui_frame(self):
        self._resize_job = None
        if self._last_ui_frame is not None:
            self._show_bgr_on_canvas(self._last_ui_frame, frame_idx=self._last_ui_frame_idx, sync_slider=False)

    def _on_space_key(self, event):
        w = event.widget
        if isinstance(w, (ctk.CTkEntry, ctk.CTkTextbox)):
            return
        try:
            cls_name = w.winfo_class()
            if cls_name in ("Entry", "TEntry", "Text"):
                return
        except Exception:
            pass
        if self.is_rendering or not self.cap or self.total_frames <= 1:
            return
        self.toggle_playback()
        return "break"

    def toggle_playback(self):
        if self.is_playing:
            self.stop_playback()
        else:
            self.start_playback()

    def start_playback(self):
        if self.is_rendering or not self.cap or self.total_frames <= 1:
            return
        cur = int(self.frame_slider.get())
        if cur >= self.total_frames - 1:
            self.frame_slider.set(0)
        self.is_playing = True
        log_msg("PLAYBACK", f"started at frame {cur}")
        self.status_lbl.configure(text="playing [space to pause]")
        self._schedule_next_playback_frame()

    def stop_playback(self):
        self.is_playing = False
        if self._playback_job is not None:
            try:
                self.after_cancel(self._playback_job)
            except Exception:
                pass
            self._playback_job = None
        if not self.is_rendering:
            self.status_lbl.configure(text="paused [space to play]")

    def _schedule_next_playback_frame(self):
        if self._playback_job is not None:
            try:
                self.after_cancel(self._playback_job)
            except Exception:
                pass
            self._playback_job = None

        if not self.is_playing or self.is_rendering or not self.cap or self.total_frames <= 1:
            return

        delay_ms = max(8, int(round(1000.0 / max(1.0, min(120.0, self.fps)))))
        self._playback_job = self.after(delay_ms, self._step_playback_frame)

    def _step_playback_frame(self):
        self._playback_job = None
        if not self.is_playing or self.is_rendering or not self.cap or self.total_frames <= 1:
            self.is_playing = False
            return

        step = 2 if self.fps > 90.0 else 1
        cur = int(self.frame_slider.get())
        nxt = cur + step
        if nxt >= self.total_frames:
            nxt = 0

        self._updating_slider = True
        try:
            self.frame_slider.set(nxt)
            self.frame_num_lbl.configure(text=f"{nxt} / {max(0, self.total_frames - 1)}")
        finally:
            self._updating_slider = False

        self.update_preview()
        if self.is_playing and not self.is_rendering:
            self._schedule_next_playback_frame()

    def _ui(self, fn, *args, **kwargs):
        self.ui_q.put((fn, args, kwargs))

    def _poll_ui_queue(self):
        try:
            for _ in range(128):
                fn, args, kwargs = self.ui_q.get_nowait()
                try:
                    fn(*args, **kwargs)
                except Exception:
                    traceback.print_exc()
        except queue.Empty:
            pass
        self.after(30, self._poll_ui_queue)

    def _sim_pos_at(self, t):
        cx = self.sim_w * 0.5
        cy = self.sim_h * 0.5
        rx = self.sim_w * 0.34
        ry = self.sim_h * 0.30
        x = cx + rx * math.sin(t * 2.35) * math.cos(t * 0.85) + 16.0 * math.sin(t * 6.4)
        y = cy + ry * math.sin(t * 3.10 + 0.6) + 12.0 * math.cos(t * 5.7)
        return x, y

    def _init_sim_history(self):
        self.sim_history.clear()
        for step in range(-48, 16):
            self.sim_history.append(self._sim_pos_at(step * 0.055))
        self.sim_tick = 16
        self.sim_cam_center = (self.sim_w * 0.5, self.sim_h * 0.5)

    def _detect_gpu_name(self):
        try:
            c = moderngl.create_standalone_context(require=330)
            renderer = c.info.get("GL_RENDERER", "OpenGL GPU")
            c.release()
            return renderer
        except Exception as exc:
            traceback.print_exc()
            self.gpu_error = f"{type(exc).__name__}: {exc}"
            log_msg("GPU", f"detect failed: {self.gpu_error}")
            return "GLSL N/A"

    def gpu_test(self):
        log_msg("GPU_TEST", "started")
        lines = []
        pipe = None
        try:
            pipe = GpuMotionPipeline(64, 64, gamma=1.2, vram_budget_mb=128, heavy_mode=True, enable_nv12=True)
            lines.append(f"renderer: {pipe.renderer}")
            lines.append(f"version:  {pipe.version}")
            frames = {i: np.full((64, 64, 3), i * 30, dtype=np.uint8) for i in range(5)}
            spec = build_blur_spec(4, 1.5, False)
            out_bgr = pipe.render_bgr(frames, 4, 4, spec, 0.8, (0.0, 0.0, 1.0, 1.0))
            _ = pipe.submit_nv12_async(frames, 4, 4, spec, 0.8, (0.0, 0.0, 1.0, 1.0))
            flushed = pipe.flush_nv12_async()
            lines.append(f"test render: OK {out_bgr.shape}, nv12_bytes={len(flushed[1]) if flushed else 0}")
            ok = True
        except Exception as exc:
            traceback.print_exc()
            lines.append(f"FAILED: {type(exc).__name__}: {exc}")
            ok = False
        finally:
            if pipe is not None:
                pipe.release()

        if self.ffmpeg_exe:
            nv_ok, nv_msg = nvenc_available(self.ffmpeg_exe)
            lines.append(f"ffmpeg: {self.ffmpeg_exe}")
            lines.append(f"h264_nvenc: {'OK' if nv_ok else 'NOT AVAILABLE'}")
            if not nv_ok and nv_msg:
                lines.append(nv_msg[-400:])
        else:
            lines.append("ffmpeg: NOT FOUND")

        log_msg("GPU_TEST", " | ".join(lines))
        (messagebox.showinfo if ok else messagebox.showerror)("gpu test", "\n".join(lines))

    def _set_offset_slider_range(self, min_val: float, max_val: float):
        steps = max(200, int(round((max_val - min_val) / 50.0)))
        if hasattr(self, "osu_offset_slider"):
            self.osu_offset_slider.configure(from_=min_val, to=max_val, number_of_steps=steps)

    def prompt_exact_osu_offset(self):
        dialog = ctk.CTkInputDialog(
            text="Offset (ms, e.g. 5600 or -4500):",
            title="osu sync (ms)",
        )
        raw = dialog.get_input()
        if raw is None:
            return
        try:
            val = float(raw.strip().replace(",", "."))
        except ValueError:
            messagebox.showwarning("warn", "invalid number")
            return

        cur_min = float(self.osu_offset_slider.cget("from_")) if hasattr(self, "osu_offset_slider") else -30000.0
        cur_max = float(self.osu_offset_slider.cget("to")) if hasattr(self, "osu_offset_slider") else 30000.0
        new_min = min(cur_min, val - 5000.0)
        new_max = max(cur_max, val + 5000.0)
        if new_min != cur_min or new_max != cur_max:
            self._set_offset_slider_range(new_min, new_max)

        self.osu_offset_var.set(val)
        log_msg("OSU", f"sync offset set to {int(round(val)):+d}ms")
        self.status_lbl.configure(text=f"sync set: {int(round(val)):+d}ms")
        self.update_preview()

    def auto_sync_osu_offset(self):
        if not self.cap or not self.video_path or self.total_frames < 20:
            messagebox.showinfo("auto sync", "load a video first")
            return
        if self.osu_data is None or len(self.osu_data.times_ms) < 5:
            messagebox.showinfo("auto sync", "load an .osr / .osu file first")
            return
        if self.is_rendering:
            return

        self.stop_playback()
        self.status_lbl.configure(text="auto sync: scanning cursor motion...")
        self.update_idletasks()

        fps_eff = self.fps if self.fps > 1.0 else 60.0
        cur_frame = int(self.frame_slider.get())
        start_f = max(0, min(self.total_frames - 1, cur_frame - int(fps_eff * 3.0)))
        end_f = min(self.total_frames - 1, start_f + int(fps_eff * 8.0))
        if end_f - start_f < 25:
            start_f = 0
            end_f = min(self.total_frames - 1, int(fps_eff * 8.0))

        step = max(1, int(round(fps_eff / 30.0)))
        tracker = CursorCameraTracker(self.width, self.height)
        samples = []

        cap_tmp = cv2.VideoCapture(self.video_path)
        try:
            cap_tmp.set(cv2.CAP_PROP_POS_FRAMES, start_f)
            f_idx = start_f
            while f_idx <= end_f:
                ret, frame = cap_tmp.read()
                if not ret or frame is None:
                    break
                if (f_idx - start_f) % step == 0:
                    pos = tracker._find_cursor(frame)
                    if pos is not None:
                        t_vid_ms = (f_idx / fps_eff) * 1000.0
                        samples.append((t_vid_ms, pos[0], pos[1]))
                f_idx += 1
        finally:
            cap_tmp.release()

        if len(samples) < 12:
            self.status_lbl.configure(text="auto sync: not enough cursor detections")
            messagebox.showwarning("auto sync", "Could not detect cursor reliably on current video segment.\nTry scrubbing to active gameplay and retry.")
            return

        vid_t = np.array([s[0] for s in samples], dtype=np.float64)
        vid_x = np.array([s[1] for s in samples], dtype=np.float64)
        vid_y = np.array([s[2] for s in samples], dtype=np.float64)

        rep_t = self.osu_data.times_ms
        rep_vx = np.empty(len(rep_t), dtype=np.float64)
        rep_vy = np.empty(len(rep_t), dtype=np.float64)
        for i in range(len(rep_t)):
            vx, vy = osu_to_video_coords(float(self.osu_data.xs_osu[i]), float(self.osu_data.ys_osu[i]), self.width, self.height)
            rep_vx[i] = vx
            rep_vy[i] = vy

        min_off = float(rep_t[0] - vid_t[-1])
        max_off = float(rep_t[-1] - vid_t[0])
        min_off = max(-120000.0, min_off)
        max_off = min(120000.0, max_off)
        if max_off <= min_off:
            min_off, max_off = -30000.0, 30000.0

        def eval_offset(off_ms: float) -> float:
            q_t = vid_t + off_ms
            ix = np.interp(q_t, rep_t, rep_vx)
            iy = np.interp(q_t, rep_t, rep_vy)
            dist = np.hypot(ix - vid_x, iy - vid_y)
            return float(np.median(dist) * 0.65 + np.mean(np.minimum(dist, self.width * 0.35)) * 0.35)

        coarse_grid = np.arange(min_off, max_off + 25.0, 40.0)
        best_off = float(self._offset_ms)
        best_err = float("inf")
        for cand in coarse_grid:
            err = eval_offset(float(cand))
            if err < best_err:
                best_err = err
                best_off = float(cand)

        fine_grid = np.arange(best_off - 60.0, best_off + 61.0, 2.0)
        for cand in fine_grid:
            err = eval_offset(float(cand))
            if err < best_err:
                best_err = err
                best_off = float(cand)

        cur_min = float(self.osu_offset_slider.cget("from_"))
        cur_max = float(self.osu_offset_slider.cget("to"))
        new_min = min(cur_min, best_off - 5000.0)
        new_max = max(cur_max, best_off + 5000.0)
        if new_min != cur_min or new_max != cur_max:
            self._set_offset_slider_range(new_min, new_max)

        rounded_off = round(best_off)
        self.osu_offset_var.set(rounded_off)
        log_msg("OSU", f"auto sync -> {int(rounded_off):+d}ms (avg err={best_err:.1f}px, pts={len(samples)})")
        self.status_lbl.configure(text=f"auto sync: {int(rounded_off):+d}ms (err ~{best_err:.0f}px)")
        self.update_preview()

    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        mono = self.FONT_MONO
        border_col = "#2a2d32"
        panel_bg = "#16181b"

        left = ctk.CTkFrame(self, corner_radius=0, fg_color=panel_bg)
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)

        self.sidebar = ctk.CTkScrollableFrame(
            left, width=500, corner_radius=0, fg_color=panel_bg,
            border_width=1, border_color=border_col,
        )
        self.sidebar.grid(row=0, column=0, sticky="nsew")

        # кнопки рендера всегда на виду, под прокручиваемыми настройками
        bottom = ctk.CTkFrame(left, corner_radius=0, fg_color=panel_bg, border_width=1, border_color=border_col)
        bottom.grid(row=1, column=0, sticky="ew")

        title_lbl = ctk.CTkLabel(
            self.sidebar, text="osu! motion blur",
            font=ctk.CTkFont(family=mono, size=18, weight="bold"),
            text_color="#e6e8eb", anchor="w",
        )
        title_lbl.pack(pady=(6, 2), padx=10, fill="x")

        ram_str = f"{self.ram_gb}GB RAM" if self.ram_gb > 0 else "RAM N/A"
        ff_str = "ffmpeg" if self.ffmpeg_exe else "no-ffmpeg"
        gpu_line = f"gpu: {self.gpu_name}"
        if self.gpu_error:
            gpu_line += f" ({self.gpu_error[:80]})"
        hw_lbl = ctk.CTkLabel(
            self.sidebar,
            text=f"{gpu_line}\ncpu: {self.cpu_name} ({self.cpu_topo})\nmem: {ram_str} | {ff_str}",
            font=ctk.CTkFont(family=mono, size=11), text_color="#8e95a0",
            wraplength=450, justify="left", anchor="w",
        )
        hw_lbl.pack(pady=(0, 6), padx=10, fill="x")

        open_row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        open_row.pack(fill="x", padx=10, pady=2)
        open_row.grid_columnconfigure(0, weight=1)
        open_row.grid_columnconfigure(1, weight=1)

        self.btn_open = ctk.CTkButton(
            open_row, text="open video", height=28, corner_radius=2,
            fg_color="#22252a", hover_color="#2e3239",
            border_width=1, border_color="#3b4048",
            font=ctk.CTkFont(family=mono, size=11), command=self.open_video,
        )
        self.btn_open.grid(row=0, column=0, sticky="ew", padx=(0, 3))

        self.btn_open_osu = ctk.CTkButton(
            open_row, text="load .osr/.osu", height=28, corner_radius=2,
            fg_color="#22252a", hover_color="#2e3239",
            border_width=1, border_color="#3b4048",
            font=ctk.CTkFont(family=mono, size=11), command=self.open_osu_file,
        )
        self.btn_open_osu.grid(row=0, column=1, sticky="ew", padx=(0, 3))

        self.btn_gpu_test = ctk.CTkButton(
            open_row, text="gpu test", width=72, height=28, corner_radius=2,
            fg_color="#22252a", hover_color="#2e3239",
            border_width=1, border_color="#3b4048",
            font=ctk.CTkFont(family=mono, size=11), command=self.gpu_test,
        )
        self.btn_gpu_test.grid(row=0, column=2)

        self.file_info_lbl = ctk.CTkLabel(
            self.sidebar, text="video: none",
            font=ctk.CTkFont(family=mono, size=11), text_color="#7a818c",
            wraplength=450, justify="left", anchor="w",
        )
        self.file_info_lbl.pack(fill="x", padx=10, pady=(2, 1))

        self.osu_info_lbl = ctk.CTkLabel(
            self.sidebar, text="osu!: none (optional .osr/.osu)",
            font=ctk.CTkFont(family=mono, size=11), text_color="#7a818c",
            wraplength=450, justify="left", anchor="w",
        )
        self.osu_info_lbl.pack(fill="x", padx=10, pady=(0, 4))

        self.osu_offset_var = ctk.DoubleVar(value=DEFAULT_OSU_OFFSET_MS)
        self.osu_offset_var.trace_add(
            "write", lambda *_: setattr(self, "_offset_ms", float(self.osu_offset_var.get())))
        self.osu_offset_slider = self._create_slider(
            "osu sync (ms)", self.osu_offset_var, -30000.0, 30000.0, 1200,
            lambda v: f"{int(round(float(v))):+d}ms",
        )

        sync_btn_row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        sync_btn_row.pack(fill="x", padx=10, pady=(2, 4))
        sync_btn_row.grid_columnconfigure(0, weight=1)
        sync_btn_row.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(
            sync_btn_row, text="set exact ms", height=24, corner_radius=2,
            fg_color="#22252a", hover_color="#2e3239",
            border_width=1, border_color="#3b4048",
            font=ctk.CTkFont(family=mono, size=10),
            command=self.prompt_exact_osu_offset,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 3))

        self.btn_auto_sync = ctk.CTkButton(
            sync_btn_row, text="auto sync", height=24, corner_radius=2,
            fg_color="#22252a", hover_color="#2e3239",
            border_width=1, border_color="#3b4048",
            font=ctk.CTkFont(family=mono, size=10),
            command=self.auto_sync_osu_offset,
        )
        self.btn_auto_sync.grid(row=0, column=1, sticky="ew")

        self.ui_overlay_var = ctk.BooleanVar(value=True)
        self.ui_overlay_var.trace_add(
            "write", lambda *_: setattr(self, "_overlay_on", bool(self.ui_overlay_var.get())))
        self.ui_overlay_chk = ctk.CTkCheckBox(
            self.sidebar, text="UI overlay (preview/render, not in video)",
            variable=self.ui_overlay_var,
            font=ctk.CTkFont(family=mono, size=11), text_color="#b8c0cc",
            checkbox_width=16, checkbox_height=16, corner_radius=2,
            border_color="#4b525d", fg_color="#2d3748", hover_color="#3b4659",
            command=self.update_preview,
        )
        self.ui_overlay_chk.pack(fill="x", padx=10, pady=(3, 4))

        preset_top = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        preset_top.pack(fill="x", padx=10, pady=(0, 2))

        ctk.CTkLabel(
            preset_top, text="preset",
            font=ctk.CTkFont(family=mono, size=11), text_color="#9ba2ae",
        ).pack(side="left")

        self.btn_reset = ctk.CTkButton(
            preset_top, text="reset", width=56, height=20, corner_radius=2,
            fg_color="#22252a", hover_color="#2e3239",
            border_width=1, border_color="#3b4048",
            font=ctk.CTkFont(family=mono, size=10), command=self.reset_to_last_preset,
        )
        self.btn_reset.pack(side="right")

        for text, cmd in (("удалить", self.delete_preset), ("сохранить свой", self.save_preset)):
            ctk.CTkButton(
                preset_top, text=text, width=60, height=20, corner_radius=2,
                fg_color="#22252a", hover_color="#2e3239", border_width=1, border_color="#3b4048",
                font=ctk.CTkFont(family=mono, size=10), command=cmd,
            ).pack(side="right", padx=(0, 4))

        preset_values = self._preset_values()
        self.preset_var = ctk.StringVar(value=self.last_named_preset)
        self.preset_menu = ctk.CTkOptionMenu(
            self.sidebar, values=preset_values, variable=self.preset_var,
            height=26, corner_radius=2,
            fg_color="#1d2024", button_color="#282c32", button_hover_color="#343940",
            font=ctk.CTkFont(family=mono, size=11),
            dropdown_font=ctk.CTkFont(family=mono, size=11),
            command=self._on_preset_selected,
        )
        self.preset_menu.pack(fill="x", padx=10, pady=(0, 4))

        tabs = ctk.CTkTabview(
            self.sidebar, corner_radius=2, fg_color="#1a1c20", segmented_button_fg_color="#22252a",
            segmented_button_selected_color="#3b4659", segmented_button_selected_hover_color="#46536b",
            segmented_button_unselected_color="#22252a",
        )
        tabs.pack(fill="x", padx=6, pady=(0, 4))
        tab = {key: tabs.add(title) for key, title in (
            ("blur", "блюр"), ("cam", "камера"), ("color", "цвет"), ("fx", "эффекты"),
            ("replay", "реплей"), ("export", "экспорт"))}

        self.fx_vars = {}
        for key, rows in FX_TABS.items():
            if key == "replay":
                ctk.CTkLabel(
                    tab[key], text="попадает в видео; нужен загруженный .osr (или .osu)",
                    font=ctk.CTkFont(family=mono, size=10), text_color="#7a818c",
                ).pack(fill="x", padx=10)
            for name, label, lo, hi, default, steps, fmt in rows:
                var = self.fx_vars[name] = ctk.DoubleVar(value=default)
                self._create_slider(label, var, lo, hi, steps,
                                    lambda v, f=fmt: f.format(float(v)), parent=tab[key])

        self.intensity_var = ctk.DoubleVar(value=0.78)
        self._create_slider("сила блюра", self.intensity_var, 0.0, 1.0, 100, lambda v: f"{float(v):.2f}", parent=tab["blur"])

        self.samples_var = ctk.IntVar(value=9)
        self._create_slider("кадров в блюре", self.samples_var, 2, 24, 22, lambda v: f"{int(float(v))}f", parent=tab["blur"])

        self.decay_var = ctk.DoubleVar(value=1.65)
        self._create_slider("спад", self.decay_var, 0.2, 4.0, 38, lambda v: f"{float(v):.2f}", parent=tab["blur"])

        self.gamma_var = ctk.DoubleVar(value=1.20)
        self._create_slider("гамма", self.gamma_var, 0.8, 2.0, 24, lambda v: f"{float(v):.2f}", parent=tab["blur"])

        self.cam_pull_var = ctk.DoubleVar(value=1.0)
        self._create_slider("cam pull", self.cam_pull_var, 0.0, 1.0, 100, lambda v: f"{float(v):.2f}", parent=tab["cam"])

        self.cam_smooth_var = ctk.DoubleVar(value=0.35)
        self._create_slider("cam smooth", self.cam_smooth_var, 0.05, 0.95, 90, lambda v: f"{float(v):.2f}", parent=tab["cam"])

        self.cam_zoom_var = ctk.DoubleVar(value=1.0)
        self._create_slider("cam zoom", self.cam_zoom_var, 1.0, 2.0, 100, lambda v: f"{float(v):.2f}x", parent=tab["cam"])

        ctk.CTkLabel(
            tab["blur"], text="направление",
            font=ctk.CTkFont(family=mono, size=11), text_color="#9ba2ae", anchor="w",
        ).pack(fill="x", padx=10, pady=(3, 1))
        self.direction_var = ctk.StringVar(value="Backward (Хвост назад)")
        self.dir_menu = ctk.CTkOptionMenu(
            tab["blur"],
            values=["Backward (Хвост назад)", "Symmetric (По центру)"],
            variable=self.direction_var, height=26, corner_radius=2,
            fg_color="#1d2024", button_color="#282c32", button_hover_color="#343940",
            font=ctk.CTkFont(family=mono, size=11),
            dropdown_font=ctk.CTkFont(family=mono, size=11),
            command=self._on_manual_option_change,
        )
        self.dir_menu.pack(fill="x", padx=10, pady=(0, 3))

        self.crf_var = ctk.IntVar(value=16)
        self._create_slider("crf (меньше = лучше)", self.crf_var, 10, 28, 18, lambda v: f"q{int(float(v))}", parent=tab["export"])

        self.vram_var = ctk.IntVar(value=3072)
        self._create_slider(
            "vram", self.vram_var, 512, 6144, 22,
            lambda v: f"{int(float(v))}mb", triggers_preview=False, parent=tab["export"],
        )

        ctk.CTkLabel(
            tab["export"], text="скорость кодирования",
            font=ctk.CTkFont(family=mono, size=11), text_color="#9ba2ae", anchor="w",
        ).pack(fill="x", padx=10, pady=(3, 1))
        self.speed_var = ctk.StringVar(value="баланс")
        ctk.CTkSegmentedButton(
            tab["export"], values=list(ENCODER_SPEEDS), variable=self.speed_var,
            font=ctk.CTkFont(family=mono, size=11),
        ).pack(fill="x", padx=10, pady=(0, 4))

        ctk.CTkLabel(
            tab["export"], text="режим",
            font=ctk.CTkFont(family=mono, size=11), text_color="#9ba2ae", anchor="w",
        ).pack(fill="x", padx=10, pady=(3, 1))
        self.accel_var = ctk.StringVar(value=MODE_GPU)
        self.accel_menu = ctk.CTkOptionMenu(
            tab["export"], values=[MODE_GPU, MODE_CPU, MODE_HYBRID],
            variable=self.accel_var, height=26, corner_radius=2,
            fg_color="#1d2024", button_color="#282c32", button_hover_color="#343940",
            font=ctk.CTkFont(family=mono, size=11),
            dropdown_font=ctk.CTkFont(family=mono, size=11),
            command=self._on_mode_changed,
        )
        self.accel_menu.pack(fill="x", padx=10, pady=(0, 6))

        btn_row = ctk.CTkFrame(bottom, fg_color="transparent")
        btn_row.pack(fill="x", padx=10, pady=(8, 4))
        btn_row.grid_columnconfigure(0, weight=1)
        btn_row.grid_columnconfigure(1, weight=0)

        self.btn_render = ctk.CTkButton(
            btn_row, text="render", height=32, corner_radius=2,
            fg_color="#243829", hover_color="#2e4a35",
            border_width=1, border_color="#3f6348",
            font=ctk.CTkFont(family=mono, size=12, weight="bold"),
            command=self.start_render,
        )
        self.btn_render.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.btn_stop = ctk.CTkButton(
            btn_row, text="stop", width=66, height=32, corner_radius=2,
            fg_color="#382426", hover_color="#4d2f32",
            border_width=1, border_color="#693e42",
            font=ctk.CTkFont(family=mono, size=12),
            state="disabled", command=self.cancel_render,
        )
        self.btn_stop.grid(row=0, column=1)

        self.progress_bar = ctk.CTkProgressBar(
            bottom, height=6, corner_radius=1,
            fg_color="#22252a", progress_color="#b8c0cc",
        )
        self.progress_bar.pack(fill="x", padx=10, pady=(6, 4))
        self.progress_bar.set(0)

        self.status_lbl = ctk.CTkLabel(
            bottom, text="idle",
            font=ctk.CTkFont(family=mono, size=11), text_color="#8e95a0",
            wraplength=450, justify="left", anchor="w",
        )
        self.status_lbl.pack(fill="x", padx=10, pady=(0, 4))

        self.preview_frame = ctk.CTkFrame(
            self, corner_radius=0, fg_color="#121417",
            border_width=1, border_color=border_col,
        )
        self.preview_frame.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.preview_frame.grid_rowconfigure(1, weight=1)
        self.preview_frame.grid_columnconfigure(0, weight=1)

        sim_bar = ctk.CTkFrame(
            self.preview_frame, corner_radius=2, fg_color=panel_bg,
            border_width=1, border_color=border_col,
        )
        sim_bar.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        sim_bar.grid_columnconfigure(1, weight=1)

        self.sim_img_lbl = ctk.CTkLabel(sim_bar, text="")
        self.sim_img_lbl.grid(row=0, column=0, padx=8, pady=8)

        sim_info = ctk.CTkFrame(sim_bar, fg_color="transparent")
        sim_info.grid(row=0, column=1, sticky="nsew", padx=(4, 10), pady=8)

        self.sim_stats_lbl = ctk.CTkLabel(
            sim_info, text="", font=ctk.CTkFont(family=mono, size=12),
            text_color="#d0d5dd", anchor="w", justify="left",
        )
        self.sim_stats_lbl.pack(fill="x", pady=(6, 0))

        self.canvas_lbl = ctk.CTkLabel(
            self.preview_frame, text="no frame loaded",
            font=ctk.CTkFont(family=mono, size=13),
            text_color="#6f7682", fg_color="#0e1012",
        )
        self.canvas_lbl.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 6))

        timeline_box = ctk.CTkFrame(self.preview_frame, fg_color="transparent")
        timeline_box.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 10))
        timeline_box.grid_columnconfigure(0, weight=1)

        self.frame_slider = ctk.CTkSlider(
            timeline_box, from_=0, to=100, height=16, corner_radius=1,
            fg_color="#22252a", progress_color="#8e95a0",
            button_color="#d0d5dd", button_hover_color="#ffffff",
            command=self.on_timeline_scrub,
        )
        self.frame_slider.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.frame_slider.set(0)

        self.frame_num_lbl = ctk.CTkLabel(
            timeline_box, text="0 / 0",
            font=ctk.CTkFont(family=mono, size=11), text_color="#9ba2ae",
        )
        self.frame_num_lbl.grid(row=0, column=1, padx=(0, 8))

        trim_bar = ctk.CTkFrame(timeline_box, fg_color="transparent")
        trim_bar.grid(row=0, column=2)

        for txt, cmd, w_btn in (
            ("[ In", self.set_trim_in, 44),
            ("Out ]", self.set_trim_out, 48),
            ("Reset", self.reset_trim, 50),
        ):
            ctk.CTkButton(
                trim_bar, text=txt, width=w_btn, height=22, corner_radius=2,
                fg_color="#22252a", hover_color="#2e3239",
                border_width=1, border_color="#3b4048",
                font=ctk.CTkFont(family=mono, size=10), command=cmd,
            ).pack(side="left", padx=(0, 3))

        self.trim_lbl = ctk.CTkLabel(
            trim_bar, text="trim: full",
            font=ctk.CTkFont(family=mono, size=10), text_color="#7a818c",
        )
        self.trim_lbl.pack(side="left", padx=(4, 8))

        self.split_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            trim_bar, text="A/B split", variable=self.split_var,
            font=ctk.CTkFont(family=mono, size=10), text_color="#b8c0cc",
            checkbox_width=14, checkbox_height=14, width=72, corner_radius=2,
            border_color="#4b525d", fg_color="#2d3748", hover_color="#3b4659",
            command=self._on_split_toggled,
        ).pack(side="left")

    def _on_mode_changed(self, new_mode):
        log_msg("UI", f"mode changed -> {new_mode}")
        self.update_preview()

    def _on_split_toggled(self):
        self._split_compare = bool(self.split_var.get())
        self.update_preview()

    def _update_trim_label(self):
        if self.total_frames <= 0:
            self.trim_lbl.configure(text="trim: full", text_color="#7a818c")
            return
        t_in = max(0, self._trim_in)
        t_out = (self.total_frames - 1) if self._trim_out is None else min(self.total_frames - 1, self._trim_out)
        if t_in == 0 and t_out >= self.total_frames - 1:
            self.trim_lbl.configure(text="trim: full", text_color="#7a818c")
        else:
            self.trim_lbl.configure(text=f"trim: {t_in}..{t_out}", text_color="#8be9a8")

    def set_trim_in(self):
        if not self.cap or self.total_frames <= 0:
            return
        cur = min(max(0, int(self.frame_slider.get())), self.total_frames - 1)
        self._trim_in = cur
        if self._trim_out is not None and self._trim_out < self._trim_in:
            self._trim_out = self.total_frames - 1
        self._update_trim_label()
        self.update_preview()

    def set_trim_out(self):
        if not self.cap or self.total_frames <= 0:
            return
        cur = min(max(0, int(self.frame_slider.get())), self.total_frames - 1)
        self._trim_out = max(self._trim_in, cur)
        self._update_trim_label()
        self.update_preview()

    def reset_trim(self):
        self._trim_in = 0
        self._trim_out = None
        self._update_trim_label()
        self.update_preview()

    def _render_sim_frame(self):
        w, h = self.sim_w, self.sim_h
        intensity = float(self.intensity_var.get())
        samples = int(self.samples_var.get())
        decay = float(self.decay_var.get())
        gamma = float(self.gamma_var.get())
        cam_pull = max(0.0, min(1.0, float(self.cam_pull_var.get())))
        cam_smooth = max(0.05, min(0.95, float(self.cam_smooth_var.get())))
        cam_zoom = max(1.0, min(2.0, float(self.cam_zoom_var.get())))
        symmetric = "Symmetric" in self.direction_var.get()

        spec = build_blur_spec(samples, decay, symmetric)
        inv_gamma = 1.0 / max(0.01, gamma)

        hist_list = list(self.sim_history)
        cur_idx = len(hist_list) - 13
        cur_pos = hist_list[cur_idx]

        bg = np.full((h, w, 3), (16, 18, 21), dtype=np.float32)
        bg[::24, :, :] = (23, 26, 30)
        bg[:, ::24, :] = (23, 26, 30)

        def draw_cursor(canvas_bgr, pos):
            px, py = int(round(pos[0])), int(round(pos[1]))
            cv2.circle(canvas_bgr, (px, py), 14, (32, 32, 155), -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas_bgr, (px, py), 10, (46, 50, 238), -1, lineType=cv2.LINE_AA)
            cv2.circle(canvas_bgr, (px, py), 10, (235, 240, 248), 2, lineType=cv2.LINE_AA)
            cv2.circle(canvas_bgr, (px, py), 2, (255, 255, 255), -1, lineType=cv2.LINE_AA)

        base_canvas = bg.copy()
        draw_cursor(base_canvas, cur_pos)

        if intensity > 0.01 and len(spec.offsets) > 1:
            acc = np.zeros_like(bg, dtype=np.float32)
            for off, weight in zip(spec.offsets, spec.weights):
                s_idx = min(max(0, cur_idx + off), len(hist_list) - 1)
                layer = bg.copy()
                draw_cursor(layer, hist_list[s_idx])
                layer_norm = np.clip(layer / 255.0, 0.0, 1.0)
                if abs(gamma - 1.0) > 1e-4:
                    layer_norm = np.power(layer_norm, inv_gamma)
                acc += layer_norm * float(weight)

            blended = acc / max(1e-5, spec.total_w)
            if abs(gamma - 1.0) > 1e-4:
                blended = np.power(np.clip(blended, 0.0, 1.0), gamma)
            blended *= 255.0
            out_bgr = base_canvas * (1.0 - intensity) + blended * intensity
        else:
            out_bgr = base_canvas

        out_u8 = np.clip(out_bgr, 0, 255).astype(np.uint8)

        view_span = min(w, h) / cam_zoom
        dead_r = view_span * (0.06 + 0.14 * cam_smooth)
        dx = cur_pos[0] - self.sim_cam_center[0]
        dy = cur_pos[1] - self.sim_cam_center[1]
        dist = math.hypot(dx, dy)
        if dist <= dead_r:
            target_x, target_y = self.sim_cam_center
        elif dist > 1e-5:
            scale = (dist - dead_r) / dist
            target_x = self.sim_cam_center[0] + dx * scale
            target_y = self.sim_cam_center[1] + dy * scale
        else:
            target_x, target_y = cur_pos

        desired_x = (w * 0.5) * (1.0 - cam_pull) + target_x * cam_pull
        desired_y = (h * 0.5) * (1.0 - cam_pull) + target_y * cam_pull
        alpha = max(0.04, min(0.85, 1.0 - cam_smooth * 0.90))
        nx = self.sim_cam_center[0] + (desired_x - self.sim_cam_center[0]) * alpha
        ny = self.sim_cam_center[1] + (desired_y - self.sim_cam_center[1]) * alpha
        self.sim_cam_center = (nx, ny)

        crop_w = max(24, min(w, int(round(w / cam_zoom))))
        crop_h = max(24, min(h, int(round(h / cam_zoom))))
        x0 = max(0, min(w - crop_w, int(round(nx - crop_w * 0.5))))
        y0 = max(0, min(h - crop_h, int(round(ny - crop_h * 0.5))))

        if cam_pull > 0.005 or abs(cam_zoom - 1.0) > 0.005:
            cv2.rectangle(out_u8, (x0, y0), (x0 + crop_w - 1, y0 + crop_h - 1), (80, 220, 120), 1)
            cropped = out_u8[y0:y0 + crop_h, x0:x0 + crop_w]
            out_u8 = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_CUBIC if cam_zoom > 1.0 else cv2.INTER_AREA)

        cv2.rectangle(out_u8, (0, 0), (w - 1, h - 1), (42, 45, 50), 1)

        rgb = cv2.cvtColor(out_u8, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(w, h))
        self.sim_img_lbl.configure(image=ctk_img)
        self.sim_img_lbl.image = ctk_img

        dir_short = "sym" if symmetric else "bwd"
        self.sim_stats_lbl.configure(
            text=(
                f"int={intensity:.2f}  smp={samples}  dec={decay:.2f}  gam={gamma:.2f}  dir={dir_short}\n"
                f"pull={cam_pull:.2f}  smooth={cam_smooth:.2f}  zoom={cam_zoom:.2f}x"
            )
        )

    def _animate_sim_loop(self):
        if not self.is_rendering:
            self.sim_history.append(self._sim_pos_at(self.sim_tick * 0.055))
            self.sim_tick += 1
            try:
                self._render_sim_frame()
            except Exception:
                traceback.print_exc()
        self.after(55, self._animate_sim_loop)

    def _request_preview(self):
        """Склеивает частые движения ползунка в одну перерисовку."""
        if self._preview_job is None:
            self._preview_job = self.after(30, self._run_requested_preview)

    def _run_requested_preview(self):
        self._preview_job = None
        self.update_preview()

    def _fx_snapshot(self):
        return {name: float(var.get()) for name, var in self.fx_vars.items()}

    def _read_settings(self):
        t_in = max(0, self._trim_in)
        t_out = (self.total_frames - 1) if self._trim_out is None else min(max(t_in, self._trim_out), max(0, self.total_frames - 1))
        return {
            "intensity": float(self.intensity_var.get()), "samples": int(self.samples_var.get()),
            "decay": float(self.decay_var.get()), "gamma": float(self.gamma_var.get()),
            "direction": self.direction_var.get(), "crf": int(self.crf_var.get()),
            "cam_pull": float(self.cam_pull_var.get()), "cam_smooth": float(self.cam_smooth_var.get()),
            "cam_zoom": float(self.cam_zoom_var.get()), "vram": int(self.vram_var.get()),
            "mode": self.accel_var.get(), "speed": self.speed_var.get(), "fx": self._fx_snapshot(),
            "trim_in": t_in, "trim_out": t_out,
        }

    def _preset_values(self):
        return ["Custom (Ручной)"] + list(PRESETS.keys())

    def save_preset(self):
        name = ctk.CTkInputDialog(text="Название пресета:", title="сохранить пресет").get_input()
        name = (name or "").strip()
        if not name:
            return
        if name in BUILTIN_PRESETS or name == "Custom (Ручной)":
            messagebox.showwarning("warn", "это имя занято встроенным пресетом")
            return
        PRESETS[name] = {
            "intensity": float(self.intensity_var.get()), "samples": int(self.samples_var.get()),
            "decay": float(self.decay_var.get()), "gamma": float(self.gamma_var.get()),
            "direction": self.direction_var.get(), "crf": int(self.crf_var.get()),
            "cam_pull": float(self.cam_pull_var.get()), "cam_smooth": float(self.cam_smooth_var.get()),
            "cam_zoom": float(self.cam_zoom_var.get()), "fx": self._fx_snapshot(),
        }
        try:
            save_user_presets()
        except OSError as exc:
            messagebox.showerror("error", f"не удалось сохранить: {exc}")
        self.preset_menu.configure(values=self._preset_values())
        self.preset_var.set(name)
        self.last_named_preset = name
        log_msg("PRESET", f"saved -> {name}")

    def delete_preset(self):
        name = self.preset_var.get()
        if name not in PRESETS or name in BUILTIN_PRESETS:
            messagebox.showinfo("preset", "выберите свой пресет: встроенные не удаляются")
            return
        del PRESETS[name]
        try:
            save_user_presets()
        except OSError as exc:
            messagebox.showerror("error", f"не удалось сохранить: {exc}")
        self.preset_menu.configure(values=self._preset_values())
        self.preset_var.set("Custom (Ручной)")
        self.last_named_preset = "Classic osu! (60 FPS)"

    def _create_slider(self, title, variable, from_, to, steps, format_fn, triggers_preview=True, parent=None):
        mono = self.FONT_MONO
        frame = ctk.CTkFrame(parent or self.sidebar, fg_color="transparent")
        frame.pack(fill="x", padx=10, pady=1)

        top = ctk.CTkFrame(frame, fg_color="transparent")
        top.pack(fill="x")

        ctk.CTkLabel(
            top, text=title,
            font=ctk.CTkFont(family=mono, size=11), text_color="#9ba2ae",
        ).pack(side="left")

        val_lbl = ctk.CTkLabel(
            top, text=format_fn(variable.get()),
            font=ctk.CTkFont(family=mono, size=11, weight="bold"), text_color="#d8dde6",
        )
        val_lbl.pack(side="right")

        def on_change(val):
            val_lbl.configure(text=format_fn(val))
            if triggers_preview:
                if not self._syncing_preset:
                    self.preset_var.set("Custom (Ручной)")
                self._request_preview()

        slider = ctk.CTkSlider(
            frame, from_=from_, to=to, number_of_steps=steps, variable=variable,
            height=14, corner_radius=1,
            fg_color="#22252a", progress_color="#8e95a0",
            button_color="#d0d5dd", button_hover_color="#ffffff",
            command=on_change,
        )
        slider.pack(fill="x", pady=(1, 0))
        variable.trace_add("write", lambda *_: val_lbl.configure(text=format_fn(variable.get())))
        return slider

    def _on_preset_selected(self, choice):
        if choice in PRESETS:
            self.last_named_preset = choice
            log_msg("PRESET", f"selected -> {choice}")
            self.apply_preset(choice, refresh_preview=True)

    def reset_to_last_preset(self):
        target = self.last_named_preset if self.last_named_preset in PRESETS else "Classic osu! (60 FPS)"
        self.preset_var.set(target)
        log_msg("PRESET", f"reset -> {target}")
        self.apply_preset(target, refresh_preview=True)

    def _on_manual_option_change(self, _):
        if not self._syncing_preset:
            self.preset_var.set("Custom (Ручной)")
        self.update_preview()

    def apply_preset(self, name, refresh_preview=True):
        preset = PRESETS.get(name)
        if not preset:
            return
        self._syncing_preset = True
        try:
            self.intensity_var.set(preset["intensity"])
            self.samples_var.set(preset["samples"])
            self.decay_var.set(preset["decay"])
            self.gamma_var.set(preset["gamma"])
            self.direction_var.set(preset["direction"])
            self.crf_var.set(preset["crf"])
            self.cam_pull_var.set(preset.get("cam_pull", 1.0))
            self.cam_smooth_var.set(preset.get("cam_smooth", 0.35))
            self.cam_zoom_var.set(preset.get("cam_zoom", 1.0))
            fx = preset.get("fx", {})
            for key, var in self.fx_vars.items():
                var.set(fx.get(key, FX_DEFAULTS[key]))
        finally:
            self._syncing_preset = False

        if refresh_preview:
            self.update_preview()

    def _release_preview_gpu(self):
        if self._preview_gpu is not None:
            try:
                self._preview_gpu.release()
            except Exception:
                pass
            self._preview_gpu = None
            self._preview_gpu_key = None

    def open_osu_file(self, path=None):
        if not path:
            path = filedialog.askopenfilename(
                title="load osu! replay or beatmap",
                filetypes=[
                    ("osu! files", "*.osr *.osu"),
                    ("osu! replay", "*.osr"),
                    ("osu! beatmap", "*.osu"),
                    ("All files", "*.*"),
                ],
            )
        if not path:
            return
        log_msg("OSU", f"loading file: {path}")
        try:
            parsed = parse_osu_file(path)
        except Exception as exc:
            traceback.print_exc()
            log_msg("OSU", f"error: {exc}")
            messagebox.showerror("osu! load error", f"{exc}")
            return

        self.osu_data = parsed
        self._clicks = ClickTrack(parsed)
        log_msg("OSU", f"loaded [{parsed.kind}] {parsed.title}, points={len(parsed.times_ms)}")
        self.osu_info_lbl.configure(
            text=f"osu! [{parsed.kind}]: {parsed.title} ({len(parsed.times_ms)} pts)",
            text_color="#8be9a8",
        )
        if self._preview_tracker is not None:
            self._preview_tracker.reset()
        self.update_preview()

    def _get_osu_video_pos_at_frame(self, frame_idx: int):
        if self.osu_data is None or self.width <= 0 or self.height <= 0:
            return None
        fps_eff = self.fps if self.fps > 1.0 else 60.0
        t_ms = (frame_idx / fps_eff) * 1000.0 + self._offset_ms
        x_osu, y_osu = self.osu_data.pos_at_time_osu(t_ms)
        return osu_to_video_coords(x_osu, y_osu, self.width, self.height)

    def _time_ms(self, frame_idx):
        return (frame_idx / (self.fps if self.fps > 1.0 else 60.0)) * 1000.0 + self._offset_ms

    def _punched_zoom(self, frame_idx, zoom, fx):
        if fx["punch"] <= 0.001 or self._clicks is None:
            return zoom
        return zoom * (1.0 + fx["punch"] * self._clicks.punch(self._time_ms(frame_idx)))

    def _make_post(self, fx, frame_idx, crop_box, w, h, trim_start=0, trim_total=None):
        rel_idx = max(0, frame_idx - trim_start)
        rel_total = trim_total if trim_total is not None else self.total_frames
        return make_post(
            fx, self.osu_data, self._clicks, rel_idx, self._time_ms(frame_idx),
            self.fps if self.fps > 1.0 else 60.0, max(1, rel_total), crop_box,
            self.width, self.height, w, h,
        )

    def _get_osu_trail_video_pts(self, frame_idx: int, window_ms: float = 160.0, steps: int = 16):
        if self.osu_data is None or self.width <= 0 or self.height <= 0:
            return []
        fps_eff = self.fps if self.fps > 1.0 else 60.0
        t_ms = (frame_idx / fps_eff) * 1000.0 + self._offset_ms
        osu_pts = self.osu_data.trail_osu(t_ms, window_ms=window_ms, steps=steps)
        return [osu_to_video_coords(px, py, self.width, self.height) for px, py in osu_pts]

    def open_video(self, path=None):
        self.stop_playback()
        if not path:
            path = filedialog.askopenfilename(
                title="open video",
                filetypes=[
                    ("Video", "*.mp4 *.mkv *.avi *.mov *.webm"),
                    ("All files", "*.*"),
                ],
            )
        if not path:
            return

        log_msg("VIDEO", f"opening: {path}")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) <= 0:
            cap.release()
            log_msg("VIDEO", "cannot open stream")
            messagebox.showerror("error", "cannot open video stream")
            return

        if self.cap:
            self.cap.release()
        self._release_preview_gpu()

        self._preview_cache.clear()
        self._preview_cache_order.clear()
        self.video_path = path
        self.cap = cap
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_val = cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps_val) if fps_val and fps_val > 1.0 else 60.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.out_w = max(2, self.width - (self.width % 2))
        self.out_h = max(2, self.height - (self.height % 2))
        self._preview_tracker = CursorCameraTracker(self.width, self.height, lookahead_frames=4)

        log_msg("VIDEO", f"loaded {self.width}x{self.height} (out {self.out_w}x{self.out_h}) @ {self.fps:.2f}fps, frames={self.total_frames}")
        filename = os.path.basename(path)
        self.file_info_lbl.configure(
            text=f"{filename}\n{self.width}x{self.height} @ {self.fps:.2f}fps | {self.total_frames}f"
        )

        self.frame_slider.configure(from_=0, to=max(1, self.total_frames - 1))
        self.frame_slider.set(self.total_frames // 3)
        self._trim_in = 0
        self._trim_out = None
        self._update_trim_label()
        self.update_preview()

    def _cache_preview_frame(self, idx, frame):
        if idx not in self._preview_cache:
            if len(self._preview_cache_order) >= self._preview_cache_order.maxlen:
                oldest = self._preview_cache_order.popleft()
                self._preview_cache.pop(oldest, None)
            self._preview_cache[idx] = frame
            self._preview_cache_order.append(idx)

    def _fetch_preview_window(self, min_idx, max_idx):
        if not self.cap:
            return {}
        max_idx = min(max_idx, min_idx + self._preview_cache_order.maxlen - 1)
        missing = [i for i in range(min_idx, max_idx + 1) if i not in self._preview_cache]
        if missing:
            cur_pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            if cur_pos != missing[0]:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, missing[0])
            for i in range(missing[0], missing[-1] + 1):
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    break
                self._cache_preview_frame(i, frame)

        return {i: self._preview_cache[i] for i in range(min_idx, max_idx + 1) if i in self._preview_cache}

    def _prep_output_bytes(self, frame):
        if frame.shape[1] != self.out_w or frame.shape[0] != self.out_h:
            frame = cv2.resize(frame, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)
        return frame.tobytes()

    def on_timeline_scrub(self, val):
        if self._updating_slider:
            return
        idx = min(max(0, int(float(val))), max(0, self.total_frames - 1))
        self.frame_num_lbl.configure(text=f"{idx} / {max(0, self.total_frames - 1)}")
        if self._scrub_job is not None:
            try:
                self.after_cancel(self._scrub_job)
            except Exception:
                pass
        self._scrub_job = self.after(12, self.update_preview)

    def _compose_ui_overlay(
        self,
        clean_bgr,
        crop_box=None,
        cursor_pos=None,
        trail_pts=None,
        cam_pull=0.0,
        cam_zoom=1.0,
        tracker=None,
        is_rendering=False,
        frame_idx=None,
        encoder_name="",
        progress_pct=None,
        has_replay_override=False,
    ):
        if not self._overlay_on:
            return clean_bgr

        vis = clean_bgr.copy()
        vh, vw = vis.shape[:2]
        # точки реплея заданы в исходном разрешении; переводим их в вид камеры
        x0, y0, cw, ch = crop_box if crop_box is not None else (0, 0, self.width, self.height)
        sx = vw / float(max(1, cw))
        sy = vh / float(max(1, ch))

        def to_view(p):
            return (int(round((p[0] - x0) * sx)), int(round((p[1] - y0) * sy)))

        if trail_pts and len(trail_pts) >= 2:
            view_pts = [to_view(p) for p in trail_pts]
            for i in range(1, len(view_pts)):
                frac = i / float(len(view_pts) - 1)
                col = (int(60 + 180 * frac), int(130 + 110 * frac), int(255 * frac))
                thickness = max(1, int(round(1 + frac * 3)))
                cv2.line(vis, view_pts[i - 1], view_pts[i], col, thickness, lineType=cv2.LINE_AA)

        if cursor_pos is not None and (tracker is not None or has_replay_override):
            cpt = to_view(cursor_pos)
            cv2.circle(vis, cpt, 9, (60, 180, 255), 2, lineType=cv2.LINE_AA)
            cv2.circle(vis, cpt, 2, (255, 255, 255), -1, lineType=cv2.LINE_AA)

        tag_parts = ["PREVIEW" if not is_rendering else "RENDER UI"]
        if frame_idx is not None:
            tag_parts.append(f"#{frame_idx}")
        if progress_pct is not None:
            tag_parts.append(f"{progress_pct}%")
        if self.osu_data is not None:
            tag_parts.append(f"osu:{self.osu_data.kind.upper()}")
        if encoder_name:
            tag_parts.append(encoder_name)
        hud_text = " | ".join(tag_parts)

        box_w = min(vw - 16, max(120, len(hud_text) * 9 + 16))
        cv2.rectangle(vis, (8, 8), (8 + box_w, 30), (18, 20, 24), -1)
        cv2.putText(vis, hud_text, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 222, 232), 1, cv2.LINE_AA)
        return vis

    def _show_bgr_on_canvas(self, bgr_frame, frame_idx=None, sync_slider=True):
        if bgr_frame is None or self.width <= 0 or self.height <= 0:
            return
        self._last_ui_frame = bgr_frame
        self._last_ui_frame_idx = frame_idx

        box_w = max(400, self.canvas_lbl.winfo_width() - 16)
        box_h = max(240, self.canvas_lbl.winfo_height() - 16)
        scale = min(box_w / self.width, box_h / self.height)
        new_w, new_h = max(1, int(self.width * scale)), max(1, int(self.height * scale))

        resized_bgr = cv2.resize(bgr_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(new_w, new_h))

        self.canvas_lbl.configure(image=ctk_img, text="")
        self.canvas_lbl.image = ctk_img

        if sync_slider and frame_idx is not None:
            self._updating_slider = True
            try:
                self.frame_slider.set(frame_idx)
                total_disp = max(1, self.total_frames - 1)
                self.frame_num_lbl.configure(text=f"{frame_idx} / {total_disp}")
            finally:
                self._updating_slider = False

    def _schedule_live_preview(
        self, frame_idx, clean_bgr, encoder_name="", cursor_pos=None, crop_box=None,
        trail_pts=None, tracker=None, cam_pull=0.0, cam_zoom=1.0, progress_pct=None, has_replay_override=False,
    ):
        if self._preview_busy or self.stop_flag:
            return
        self._preview_busy = True
        ui_frame = self._compose_ui_overlay(
            clean_bgr,
            crop_box=crop_box,
            cursor_pos=cursor_pos,
            trail_pts=trail_pts,
            cam_pull=cam_pull,
            cam_zoom=cam_zoom,
            tracker=tracker,
            is_rendering=True,
            frame_idx=frame_idx,
            encoder_name=encoder_name,
            progress_pct=progress_pct,
            has_replay_override=has_replay_override,
        )

        def _apply():
            try:
                if not self.stop_flag:
                    self._show_bgr_on_canvas(ui_frame, frame_idx=frame_idx)
            finally:
                self._preview_busy = False

        self._ui(_apply)

    def update_preview(self):
        self._scrub_job = None
        if not self.cap or self.is_rendering or self.total_frames <= 0:
            return

        target_idx = min(max(0, int(self.frame_slider.get())), self.total_frames - 1)
        self.frame_num_lbl.configure(text=f"{target_idx} / {max(0, self.total_frames - 1)}")

        intensity = float(self.intensity_var.get())
        samples = int(self.samples_var.get())
        decay = float(self.decay_var.get())
        gamma = float(self.gamma_var.get())
        cam_pull = float(self.cam_pull_var.get())
        cam_smooth = float(self.cam_smooth_var.get())
        cam_zoom = float(self.cam_zoom_var.get())
        symmetric = "Symmetric" in self.direction_var.get()
        spec = build_blur_spec(samples, decay, symmetric)
        fx = self._fx_snapshot()

        min_idx = max(0, target_idx + min(spec.offsets))
        max_idx = min(self.total_frames - 1, target_idx + max(spec.offsets) + 4)
        frames_dict = self._fetch_preview_window(min_idx, max_idx)

        if target_idx not in frames_dict:
            return

        if self._preview_tracker is None:
            self._preview_tracker = CursorCameraTracker(self.width, self.height, lookahead_frames=4)

        osu_pos = self._get_osu_video_pos_at_frame(target_idx)
        trail_pts = self._get_osu_trail_video_pts(target_idx)
        has_rep = osu_pos is not None

        tracker = self._preview_tracker
        # подряд (воспроизведение) камера продолжает движение, при перемотке считается заново
        cam_key = (self.video_path, cam_pull, cam_smooth, cam_zoom,
                   self.osu_data.source_path if self.osu_data else None, self._offset_ms, fx["punch"])
        if getattr(self, "_preview_cam_key", None) != (cam_key, target_idx - 1):
            tracker.reset()
            if has_rep:
                for k in range(max(0, target_idx - 30), target_idx):
                    ahead_pos = [self._get_osu_video_pos_at_frame(k + n) for n in range(1, 5)]
                    tracker.compute_crop_box(
                        self.width, self.height, self._get_osu_video_pos_at_frame(k),
                        cam_pull, cam_smooth, self._punched_zoom(k, cam_zoom, fx), ahead_pos=ahead_pos,
                    )
        self._preview_cam_key = (cam_key, target_idx)

        ahead = [
            (frames_dict[k], self._get_osu_video_pos_at_frame(k))
            for k in range(target_idx + 1, min(max_idx, target_idx + 4) + 1) if k in frames_dict
        ]
        cursor_pos, future = tracker.locate(frames_dict[target_idx], osu_pos, ahead)
        crop_box, crop_uv = tracker.compute_crop_rect_norm(
            self.width, self.height, cursor_pos, cam_pull, cam_smooth,
            self._punched_zoom(target_idx, cam_zoom, fx), has_replay_override=has_rep, ahead_pos=future,
        )
        t_in_prev = max(0, self._trim_in)
        t_out_prev = (self.total_frames - 1) if self._trim_out is None else min(self.total_frames - 1, self._trim_out)
        t_total_prev = max(1, t_out_prev - t_in_prev + 1)
        post = self._make_post(fx, target_idx, crop_box, self.out_w, self.out_h, trim_start=t_in_prev, trim_total=t_total_prev)

        use_gpu = self.accel_var.get() in (MODE_GPU, MODE_HYBRID)
        heavy = self.accel_var.get() == MODE_GPU
        max_avail = max(frames_dict.keys(), default=target_idx)
        clean_frame = None

        if use_gpu:
            gpu_key = (self.width, self.height, round(gamma, 4), heavy)
            if self._preview_gpu is None or self._preview_gpu_key != gpu_key:
                self._release_preview_gpu()
                try:
                    self._preview_gpu = GpuMotionPipeline(
                        self.width, self.height, gamma=gamma,
                        vram_budget_mb=int(self.vram_var.get()),
                        heavy_mode=heavy, enable_nv12=False,
                    )
                    self._preview_gpu_key = gpu_key
                except Exception as exc:
                    log_msg("PREVIEW_GPU", f"init error: {exc}")
                    self._release_preview_gpu()

            if self._preview_gpu is not None:
                try:
                    clean_frame = self._preview_gpu.render_bgr(
                        frames_dict, target_idx, max_avail, spec, intensity, crop_uv, post=post
                    )
                except Exception as exc:
                    log_msg("PREVIEW_GPU", f"render error: {exc}")
                    self._release_preview_gpu()

        if clean_frame is None:
            cpu_b = CpuFastBlender(gamma=gamma, cache_size=64)
            blurred = cpu_b.render_frame(frames_dict, target_idx, max_avail, spec, intensity, allow_recursive=False)
            clean_frame = self._preview_tracker.crop_frame(blurred, crop_box)
            if (clean_frame.shape[1], clean_frame.shape[0]) != (self.out_w, self.out_h):
                clean_frame = cv2.resize(clean_frame, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
            clean_frame = apply_post_cpu(
                clean_frame, self._make_post(fx, target_idx, crop_box, self.out_w, self.out_h, trim_start=t_in_prev, trim_total=t_total_prev))

        if self._split_compare and target_idx in frames_dict:
            orig_raw = frames_dict[target_idx]
            if (orig_raw.shape[1], orig_raw.shape[0]) != (clean_frame.shape[1], clean_frame.shape[0]):
                orig_raw = cv2.resize(orig_raw, (clean_frame.shape[1], clean_frame.shape[0]), interpolation=cv2.INTER_AREA)
            mid_x = clean_frame.shape[1] // 2
            comp = clean_frame.copy()
            comp[:, :mid_x] = orig_raw[:, :mid_x]
            cv2.line(comp, (mid_x, 0), (mid_x, comp.shape[0] - 1), (220, 230, 240), 2)
            cv2.putText(comp, "ORIGINAL", (max(10, mid_x - 96), comp.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 210, 220), 1, cv2.LINE_AA)
            cv2.putText(comp, "PROCESSED", (min(comp.shape[1] - 10, mid_x + 12), comp.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 235, 170), 1, cv2.LINE_AA)
            clean_frame = comp

        ui_frame = self._compose_ui_overlay(
            clean_frame,
            crop_box=crop_box,
            cursor_pos=cursor_pos,
            trail_pts=trail_pts,
            cam_pull=cam_pull,
            cam_zoom=cam_zoom,
            tracker=self._preview_tracker,
            is_rendering=False,
            frame_idx=target_idx,
            has_replay_override=has_rep,
        )
        self._show_bgr_on_canvas(ui_frame, frame_idx=target_idx)

    def start_render(self):
        if not self.video_path or self.is_rendering:
            if not self.video_path:
                log_msg("RENDER", "no video loaded")
                messagebox.showwarning("warn", "select source video first")
            return

        self.stop_playback()
        self._release_preview_gpu()
        default_name = os.path.splitext(os.path.basename(self.video_path))[0] + "_blur.mp4"
        out_path = filedialog.asksaveasfilename(
            title="save output",
            initialfile=default_name,
            defaultextension=".mp4",
            filetypes=[("MP4 Video", "*.mp4")],
        )
        if not out_path:
            log_msg("RENDER", "save dialog cancelled")
            return

        log_msg("RENDER", f"start -> {out_path} | mode={self.accel_var.get()} | zoom={float(self.cam_zoom_var.get()):.2f}x")
        self.is_rendering = True
        self.stop_flag = False
        # значения окна читаются только здесь, в главном потоке
        self._render_cfg = self._read_settings()
        self._last_live_preview_ts = 0.0
        self.btn_render.configure(state="disabled")
        self.btn_open.configure(state="disabled")
        self.btn_open_osu.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.status_lbl.configure(text="starting render...")

        threading.Thread(target=self._render_worker, args=(out_path,), daemon=True).start()

    def cancel_render(self):
        log_msg("RENDER", "stop requested")
        self.stop_flag = True
        self.status_lbl.configure(text="stopping...")

    def _build_ffmpeg_encode_cmd(self, ffmpeg_bin, out_path, q_val, use_nvenc, pix_fmt="nv12", preset_nvenc="fast", audio_ss=0.0):
        if use_nvenc:
            v_args = [
                "-c:v", "h264_nvenc",
                "-preset", preset_nvenc,
                "-rc", "vbr",
                "-cq", str(q_val),
                "-pix_fmt", "yuv420p",
            ]
        else:
            v_args = [
                "-c:v", "libx264",
                "-preset", getattr(self, "_x264_preset", "superfast"),
                "-crf", str(q_val),
                "-pix_fmt", "yuv420p",
            ]

        color_args = (
            ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
            if (self.out_w >= 1280 or self.out_h >= 720)
            else []
        )
        audio_seek = ["-ss", f"{audio_ss:.6f}"] if audio_ss > 0.0005 else []
        return [
            ffmpeg_bin, "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{self.out_w}x{self.out_h}",
            "-pix_fmt", pix_fmt,
            "-r", f"{self.fps:.6f}",
            "-i", "-",
            *audio_seek,
            "-i", self.video_path,
            *v_args,
            *color_args,
            "-map", "0:v:0",
            "-map", "1:a?",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            out_path,
        ]

    def _start_ffmpeg_encode_proc(self, ffmpeg_bin, out_path, q_val, use_nvenc, pix_fmt="nv12", preset_nvenc="p3", audio_ss=0.0):
        cmd = self._build_ffmpeg_encode_cmd(
            ffmpeg_bin, out_path, q_val, use_nvenc=use_nvenc, pix_fmt=pix_fmt, preset_nvenc=preset_nvenc, audio_ss=audio_ss
        )
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=16 * 1024 * 1024,
            creationflags=NO_WINDOW,
        )
        proc._err_buf = []

        def _drain():
            try:
                while True:
                    chunk = proc.stderr.read(4096)
                    if not chunk:
                        break
                    proc._err_buf.append(chunk)
                    if len(proc._err_buf) > 64:
                        proc._err_buf.pop(0)
            except Exception:
                pass

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        proc._err_thread = t
        return proc

    def _close_ffmpeg_proc(self, proc):
        if not proc:
            return ""
        if proc.stdin:
            try:
                proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.stdin.close()
            except Exception:
                pass

        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass

        t = getattr(proc, "_err_thread", None)
        if t is not None:
            t.join(timeout=3)
        chunks = getattr(proc, "_err_buf", [])
        if proc.stderr:
            try:
                proc.stderr.close()
            except Exception:
                pass
        return b"".join(chunks).decode("utf-8", errors="replace").strip()

    def _hw_decode_stream(self, path, hwaccel, out_q, stop_evt, start_frame=0, end_frame=None):
        if not self.ffmpeg_exe or self.width <= 0 or self.height <= 0:
            return 0
        fps_eff = self.fps if self.fps > 1.0 else 60.0
        seek_args = ["-ss", f"{start_frame / fps_eff:.6f}"] if start_frame > 0 else []
        cmd = [
            self.ffmpeg_exe,
            "-hide_banner", "-loglevel", "error",
            "-hwaccel", hwaccel,
            *seek_args,
            "-i", path,
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=16 * 1024 * 1024,
            creationflags=NO_WINDOW,
        )
        frame_bytes = self.width * self.height * 3
        idx = start_frame
        decoded = 0
        try:
            while not stop_evt.is_set() and not self.stop_flag:
                if end_frame is not None and idx > end_frame:
                    break
                arr = np.empty((self.height, self.width, 3), dtype=np.uint8)
                if proc.stdout.readinto(memoryview(arr).cast("B")) != frame_bytes:
                    break
                while not stop_evt.is_set() and not self.stop_flag:
                    try:
                        out_q.put((idx, arr), timeout=0.05)
                        break
                    except queue.Full:
                        continue
                idx += 1
                decoded += 1
        finally:
            if proc.stdout:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        return decoded

    def _reader_thread(self, path, out_q, stop_evt, prefer_hw=True, start_frame=0, end_frame=None):
        idx = start_frame
        try:
            if prefer_hw and self.ffmpeg_exe and start_frame == 0:
                hw_candidates = ["cuda", "d3d11va"] if os.name == "nt" else ["cuda", "vaapi"]
                for hw in hw_candidates:
                    if stop_evt.is_set() or self.stop_flag:
                        return
                    try:
                        decoded = self._hw_decode_stream(path, hw, out_q, stop_evt, start_frame=start_frame, end_frame=end_frame)
                        if decoded > 0:
                            log_msg("DECODER", f"hwaccel={hw} decoded {decoded} frames")
                            return
                    except Exception as exc:
                        log_msg("DECODER", f"hwaccel={hw} failed: {exc}")

            log_msg("DECODER", f"using OpenCV VideoCapture (frames {start_frame}..{end_frame if end_frame is not None else 'end'})")
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                cap.release()
                return
            try:
                if start_frame > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                while not stop_evt.is_set() and not self.stop_flag:
                    if end_frame is not None and idx > end_frame:
                        break
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    while not stop_evt.is_set() and not self.stop_flag:
                        try:
                            out_q.put((idx, frame), timeout=0.05)
                            break
                        except queue.Full:
                            continue
                    idx += 1
            finally:
                cap.release()
        finally:
            while True:
                try:
                    out_q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if stop_evt.is_set() or self.stop_flag:
                        break

    def _render_worker(self, out_path):
        self.ffmpeg_exe = find_ffmpeg()
        cfg = self._render_cfg
        intensity = cfg["intensity"]
        samples = cfg["samples"]
        decay = cfg["decay"]
        gamma = cfg["gamma"]
        cam_pull = cfg["cam_pull"]
        cam_smooth = cfg["cam_smooth"]
        cam_zoom = cfg["cam_zoom"]
        symmetric = "Symmetric" in cfg["direction"]
        spec = build_blur_spec(samples, decay, symmetric)

        max_lookahead = max(0, max(spec.offsets)) if spec.offsets else 0
        max_lookback = max(0, abs(min(spec.offsets))) if spec.offsets else 0
        fx = cfg["fx"]
        nvenc_speed, x264_speed = ENCODER_SPEEDS.get(cfg["speed"], ENCODER_SPEEDS["баланс"])
        self._x264_preset = x264_speed
        punching = fx["punch"] > 0.001 and self._clicks is not None
        cam_on = self._effective_cam_active(cam_pull, cam_zoom) or punching
        cam_ahead = 4 if cam_on else 0
        total_lookahead = max_lookahead + cam_ahead

        trim_in = max(0, int(cfg.get("trim_in", 0)))
        trim_out = min(max(trim_in, int(cfg.get("trim_out", max(0, self.total_frames - 1)))), max(0, self.total_frames - 1))
        trim_total = max(1, trim_out - trim_in + 1)
        read_start = max(0, trim_in - max_lookback)
        read_end = min(max(0, self.total_frames - 1), trim_out + total_lookahead)
        audio_ss = trim_in / (self.fps if self.fps > 1.0 else 60.0)

        q_val = cfg["crf"]
        vram_mb = cfg["vram"]
        mode = cfg["mode"]

        use_shader = mode in (MODE_GPU, MODE_HYBRID)
        heavy_shader = mode == MODE_GPU
        allow_nvenc_mode = mode == MODE_GPU
        nvenc_preset = nvenc_speed
        cpu_workers = self.cpu_threads

        nvenc_ok = False
        if allow_nvenc_mode and self.ffmpeg_exe:
            self._ui(self.status_lbl.configure, text="checking NVENC...")
            nvenc_ok, nv_msg = nvenc_available(self.ffmpeg_exe)
            log_msg("ENCODER", f"h264_nvenc available={nvenc_ok} ({nv_msg})")

        pipe_gpu = None
        used_encoder = "OpenCV mp4v"
        total_written = 0
        last_ff_err = ""
        gpu_fail_msg = ""

        def _make_writer_state(prefer_nvenc, pix_fmt):
            proc_local = None
            cv_local = None
            enc_name = "OpenCV mp4v"
            err_local = ""
            tag = "GPU+ " if mode == MODE_HYBRID else ("GPU " if pipe_gpu is not None else "CPU ")

            if self.ffmpeg_exe and prefer_nvenc:
                try:
                    p = self._start_ffmpeg_encode_proc(
                        self.ffmpeg_exe, out_path, q_val, use_nvenc=True, pix_fmt=pix_fmt, preset_nvenc=nvenc_preset, audio_ss=audio_ss
                    )
                    time.sleep(0.15)
                    if p.poll() is None and p.stdin is not None:
                        log_msg("ENCODER", f"started {tag}NVENC ({pix_fmt})")
                        return p, None, f"{tag}NVENC", ""
                    err_local = self._close_ffmpeg_proc(p)
                    log_msg("ENCODER", f"NVENC start failed: {err_local}")
                except Exception as exc:
                    err_local = str(exc)
                    log_msg("ENCODER", f"NVENC exception: {err_local}")

            if self.ffmpeg_exe:
                try:
                    p = self._start_ffmpeg_encode_proc(
                        self.ffmpeg_exe, out_path, q_val, use_nvenc=False, pix_fmt=pix_fmt, audio_ss=audio_ss
                    )
                    time.sleep(0.1)
                    if p.poll() is None and p.stdin is not None:
                        log_msg("ENCODER", f"started {tag}x264 ({pix_fmt})")
                        return p, None, f"{tag}x264", ""
                    err_local = self._close_ffmpeg_proc(p)
                    log_msg("ENCODER", f"x264 start failed: {err_local}")
                except Exception as exc:
                    err_local = str(exc)
                    log_msg("ENCODER", f"x264 exception: {err_local}")

            if pix_fmt == "bgr24":
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                w_cv = cv2.VideoWriter(out_path, fourcc, self.fps, (self.out_w, self.out_h))
                if w_cv.isOpened():
                    log_msg("ENCODER", f"started {tag}mp4v")
                    return None, w_cv, f"{tag}mp4v", ""
                w_cv.release()

            return proc_local, cv_local, enc_name, err_local

        def camera_for(tracker, snap, b_idx, max_avail):
            osu_pos = self._get_osu_video_pos_at_frame(b_idx)
            if not cam_on:  # без зума кроп = весь кадр, искать курсор незачем
                return osu_pos, (0, 0, self.width, self.height), osu_pos is not None
            ahead = [
                (snap[k], self._get_osu_video_pos_at_frame(k))
                for k in range(b_idx + 1, min(max_avail, b_idx + cam_ahead) + 1) if k in snap
            ]
            c_pos, future = tracker.locate(snap[b_idx], osu_pos, ahead)
            c_box = tracker.compute_crop_box(
                self.width, self.height, c_pos, cam_pull, cam_smooth,
                self._punched_zoom(b_idx, cam_zoom, fx),
                has_replay_override=osu_pos is not None, ahead_pos=future,
            )
            return c_pos, c_box, osu_pos is not None

        def run_pass(allow_nvenc, use_nv12):
            nonlocal pipe_gpu, used_encoder, total_written, last_ff_err, gpu_fail_msg
            total_written = 0
            last_ff_err = ""
            cam_tracker = CursorCameraTracker(self.width, self.height, lookahead_frames=cam_ahead)
            cpu_blender = CpuFastBlender(gamma=gamma, cache_size=max(64, max_lookback + total_lookahead + 32))

            want_nv12 = bool(use_nv12 and self.ffmpeg_exe)
            if use_shader and pipe_gpu is None:
                try:
                    pipe_gpu = GpuMotionPipeline(
                        self.width, self.height, gamma=gamma,
                        vram_budget_mb=vram_mb, heavy_mode=heavy_shader, enable_nv12=want_nv12,
                    )
                    log_msg("GPU", f"pipeline initialized: {pipe_gpu.renderer}")
                    self._ui(self.status_lbl.configure, text=f"GPU ok: {pipe_gpu.renderer}")
                except Exception as exc:
                    traceback.print_exc()
                    pipe_gpu = None
                    gpu_fail_msg = f"GPU init failed -> CPU fallback: {type(exc).__name__}: {exc}"
                    log_msg("GPU", gpu_fail_msg)
                    self._ui(self.status_lbl.configure, text=gpu_fail_msg)

            active_nv12 = want_nv12 and (pipe_gpu is not None)
            pix_fmt = "nv12" if active_nv12 else "bgr24"
            proc, cv_writer, used_encoder, open_err = _make_writer_state(allow_nvenc and allow_nvenc_mode, pix_fmt)
            if open_err:
                last_ff_err = open_err
            if proc is None and cv_writer is None:
                return False, False

            if pipe_gpu is not None:
                pipe_gpu.reset_state()

            write_q = queue.Queue(maxsize=8)
            write_stop = threading.Event()
            write_err = {"msg": "", "failed": False}

            def _writer_loop():
                nonlocal total_written
                try:
                    while True:
                        try:
                            item = write_q.get(timeout=0.05)
                        except queue.Empty:
                            continue  # кадр ещё считается, поток записи не завершаем
                        if item is None:
                            break
                        f_idx, payload, preview_meta = item
                        if proc is not None and proc.stdin is not None:
                            if proc.poll() is not None:
                                write_err["msg"] = self._close_ffmpeg_proc(proc) or "ffmpeg exited early"
                                write_err["failed"] = True
                                log_msg("WRITER", f"ffmpeg exited early: {write_err['msg']}")
                                break
                            try:
                                proc.stdin.write(payload)
                            except (OSError, ValueError) as exc:
                                write_err["msg"] = self._close_ffmpeg_proc(proc) or str(exc)
                                write_err["failed"] = True
                                log_msg("WRITER", f"stdin write error: {write_err['msg']}")
                                break
                        elif cv_writer is not None:
                            cv_writer.write(payload)
                        else:
                            write_err["failed"] = True
                            break

                        total_written += 1
                        now = time.monotonic()
                        if preview_meta is not None and (total_written % 12 == 0 or (now - self._last_live_preview_ts) >= 0.16):
                            self._last_live_preview_ts = now
                            denom = max(1, trim_total)
                            pct = min(99, int((total_written / denom) * 100))
                            p_bgr, p_cpos, p_cbox, p_trail, p_rep = preview_meta
                            self._schedule_live_preview(
                                f_idx,
                                p_bgr,
                                encoder_name=used_encoder,
                                cursor_pos=p_cpos,
                                crop_box=p_cbox,
                                trail_pts=p_trail,
                                tracker=cam_tracker,
                                cam_pull=cam_pull,
                                cam_zoom=cam_zoom,
                                progress_pct=pct,
                                has_replay_override=p_rep,
                            )
                except Exception as exc:
                    write_err["msg"] = str(exc)
                    write_err["failed"] = True
                    log_msg("WRITER", f"exception: {exc}")
                finally:
                    write_stop.set()

            writer_t = threading.Thread(target=_writer_loop, daemon=True)
            writer_t.start()

            def enqueue_frame(f_idx, clean_out_bgr, nv12_bytes=None, meta=None):
                if write_err["failed"] or self.stop_flag:
                    return False
                if active_nv12 and nv12_bytes is not None:
                    payload = nv12_bytes
                    prev_meta = None
                    if total_written % 12 == 0 and meta is not None:
                        planes = np.frombuffer(nv12_bytes, np.uint8).reshape((self.out_h * 3 // 2, self.out_w))
                        prev_meta = (cv2.cvtColor(planes, cv2.COLOR_YUV2BGR_NV12), *meta)
                else:
                    payload = self._prep_output_bytes(clean_out_bgr) if proc is not None else (
                        cv2.resize(clean_out_bgr, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
                        if (clean_out_bgr.shape[1], clean_out_bgr.shape[0]) != (self.out_w, self.out_h)
                        else clean_out_bgr
                    )
                    prev_meta = (clean_out_bgr, *(meta or (None, None, [], False)))

                t_put = time.perf_counter()
                while not self.stop_flag and not write_err["failed"]:
                    try:
                        write_q.put((f_idx, payload, prev_meta), timeout=0.05)
                        waits["encode"] += time.perf_counter() - t_put
                        return True
                    except queue.Full:
                        continue
                return False

            workers = 1 if pipe_gpu is not None else cpu_workers
            frame_q = queue.Queue(maxsize=max(32, total_lookahead + workers * 4))
            stop_reader = threading.Event()
            reader = threading.Thread(
                target=self._reader_thread,
                args=(self.video_path, frame_q, stop_reader, pipe_gpu is not None, read_start, read_end),
                daemon=True,
            )
            reader.start()

            buffer = {}
            metas = {}
            t_start = time.perf_counter()
            waits = {"decode": 0.0, "encode": 0.0, "gpu": 0.0}
            eof = False
            next_idx = trim_in
            write_ok = True
            max_buf = max_lookback + total_lookahead + workers * 2 + 16

            if trim_in > 0 and cam_on and self.osu_data is not None:
                for warm_k in range(max(0, trim_in - 30), trim_in):
                    ahead_pos = [self._get_osu_video_pos_at_frame(warm_k + n) for n in range(1, cam_ahead + 1)]
                    cam_tracker.compute_crop_box(
                        self.width, self.height, self._get_osu_video_pos_at_frame(warm_k),
                        cam_pull, cam_smooth, self._punched_zoom(warm_k, cam_zoom, fx),
                        has_replay_override=True, ahead_pos=ahead_pos,
                    )

            def after_write(b_idx):
                nonlocal next_idx
                next_idx = max(next_idx, b_idx + 1)
                oldest_keep = next_idx - max_lookback - 2
                for k in [k for k in buffer if k < oldest_keep]:
                    del buffer[k]
                if total_written % 8 == 0:
                    denom = max(1, trim_total if not eof else max(trim_total, total_written))
                    p_val = min(0.99, total_written / denom)
                    dt_sec = max(1e-3, time.perf_counter() - t_start)
                    cur_fps = total_written / dt_sec
                    rem_frames = max(0, denom - total_written)
                    eta_sec = rem_frames / max(0.1, cur_fps)
                    self._ui(self._update_progress, p_val, total_written, used_encoder, b_idx, cur_fps, eta_sec, trim_total)

            try:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    while not self.stop_flag and write_ok and not write_err["failed"]:
                        while not eof and len(buffer) < max_buf:
                            try:
                                item = frame_q.get(timeout=0.02)
                            except queue.Empty:
                                break
                            if item is None:
                                eof = True
                                break
                            f_idx, f_img = item
                            buffer[f_idx] = f_img

                        max_buf_idx = max(buffer.keys(), default=-1)
                        if next_idx > trim_out or (eof and next_idx > max_buf_idx):
                            break

                        batch_indices = []
                        probe = next_idx
                        while len(batch_indices) < workers and probe <= min(max_buf_idx, trim_out):
                            if probe in buffer and (eof or (probe + total_lookahead) in buffer or total_lookahead <= 0 or probe + total_lookahead > read_end):
                                batch_indices.append(probe)
                                probe += 1
                            else:
                                break

                        if not batch_indices:
                            if eof and next_idx <= trim_out and next_idx in buffer:
                                batch_indices.append(next_idx)
                            elif eof:
                                rem = sorted(k for k in buffer.keys() if trim_in <= k <= trim_out and k >= next_idx)
                                if not rem:
                                    break
                                batch_indices.append(rem[0])
                            else:
                                t_wait = time.perf_counter()
                                time.sleep(0.002)
                                waits["decode"] += time.perf_counter() - t_wait
                                continue

                        if pipe_gpu is not None:
                            for b_idx in batch_indices:
                                if self.stop_flag or write_err["failed"]:
                                    break
                                c_pos, c_box, has_rep = camera_for(cam_tracker, buffer, b_idx, max_buf_idx)
                                crop_uv = (c_box[0] / self.width, c_box[1] / self.height,
                                           c_box[2] / self.width, c_box[3] / self.height)
                                post = self._make_post(fx, b_idx, c_box, self.out_w, self.out_h, trim_start=trim_in, trim_total=trim_total)
                                meta = (c_pos, c_box, self._get_osu_trail_video_pts(b_idx), has_rep)
                                metas[b_idx] = meta

                                t_gpu = time.perf_counter()
                                if active_nv12:
                                    ready = pipe_gpu.submit_nv12_async(
                                        buffer, b_idx, max_buf_idx, spec, intensity, crop_uv, post=post
                                    )
                                    waits["gpu"] += time.perf_counter() - t_gpu
                                    if ready is not None:
                                        r_idx, r_bytes = ready
                                        # NV12 отдаётся с задержкой в кадр, берём камеру того же кадра
                                        if not enqueue_frame(r_idx, None, nv12_bytes=r_bytes, meta=metas.pop(r_idx, None)):
                                            write_ok = False
                                            break
                                else:
                                    out_bgr = pipe_gpu.render_bgr(
                                        buffer, b_idx, max_buf_idx, spec, intensity, crop_uv, post=post
                                    )
                                    waits["gpu"] += time.perf_counter() - t_gpu
                                    if not enqueue_frame(b_idx, out_bgr, meta=meta):
                                        write_ok = False
                                        break

                                after_write(b_idx)
                        else:
                            snap = dict(buffer)
                            max_avail = max_buf_idx

                            # камера считается по порядку, а тяжёлая работа с пикселями идёт параллельно
                            def cpu_frame(b_idx, c_box, snap=snap, max_avail=max_avail):
                                blurred = cpu_blender.render_frame(snap, b_idx, max_avail, spec, intensity, False)
                                out = cam_tracker.crop_frame(blurred, c_box)
                                if (out.shape[1], out.shape[0]) != (self.out_w, self.out_h):
                                    out = cv2.resize(out, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
                                return apply_post_cpu(out, self._make_post(fx, b_idx, c_box, self.out_w, self.out_h, trim_start=trim_in, trim_total=trim_total))

                            jobs = []
                            for b_idx in batch_indices:
                                c_pos, c_box, has_rep = camera_for(cam_tracker, snap, b_idx, max_avail)
                                meta = (c_pos, c_box, self._get_osu_trail_video_pts(b_idx), has_rep)
                                jobs.append((b_idx, meta, pool.submit(cpu_frame, b_idx, c_box)))
                            for b_idx, meta, fut in jobs:
                                if self.stop_flag or write_err["failed"]:
                                    break
                                if not enqueue_frame(b_idx, fut.result(), meta=meta):
                                    write_ok = False
                                    break
                                after_write(b_idx)

                    if active_nv12 and pipe_gpu is not None and not self.stop_flag and write_ok and not write_err["failed"]:
                        flushed = pipe_gpu.flush_nv12_async()
                        if flushed is not None:
                            f_idx, f_bytes = flushed
                            if not enqueue_frame(f_idx, None, nv12_bytes=f_bytes, meta=metas.pop(f_idx, None)):
                                write_ok = False

                if not self.stop_flag and write_ok and not write_err["failed"]:
                    log_msg("RENDER", f"muxing [{used_encoder}], frames={total_written}")
                    self._ui(self.status_lbl.configure, text=f"muxing [{used_encoder}]...")
            finally:
                stop_reader.set()
                reader.join(timeout=2)
                while True:
                    try:
                        write_q.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        if write_stop.is_set():
                            break
                writer_t.join(timeout=15)
                if proc:
                    err_txt = self._close_ffmpeg_proc(proc)
                    if err_txt and not last_ff_err:
                        last_ff_err = err_txt
                    proc = None
                if cv_writer:
                    cv_writer.release()
                    cv_writer = None

            elapsed = max(1e-6, time.perf_counter() - t_start)
            log_msg("SPEED", f"{total_written / elapsed:.1f} fps | ждали декодер {waits['decode'] / elapsed:.0%}, "
                             f"кодировщик {waits['encode'] / elapsed:.0%}, видеокарту {waits['gpu'] / elapsed:.0%} времени")

            if write_err["msg"] and not last_ff_err:
                last_ff_err = write_err["msg"]

            ok_final = write_ok and (not write_err["failed"]) and total_written > 0
            should_retry_bgr = (not ok_final) and active_nv12 and (not self.stop_flag)
            log_msg("RENDER", f"pass finished: ok={ok_final}, written={total_written}, retry_bgr={should_retry_bgr}, err={last_ff_err}")
            return ok_final, should_retry_bgr

        try:
            ok, retry_bgr = run_pass(allow_nvenc=nvenc_ok, use_nv12=True)
            if retry_bgr:
                log_msg("RENDER", "retrying pass in bgr24")
                if os.path.exists(out_path):
                    try:
                        os.remove(out_path)
                    except OSError:
                        pass
                ok, _ = run_pass(allow_nvenc=nvenc_ok, use_nv12=False)

            if not ok and not self.stop_flag and nvenc_ok:
                log_msg("RENDER", "retrying pass with x264")
                if os.path.exists(out_path):
                    try:
                        os.remove(out_path)
                    except OSError:
                        pass
                ok, _ = run_pass(allow_nvenc=False, use_nv12=False)

            if not ok and not self.stop_flag:
                detail = f":\n{last_ff_err}" if last_ff_err else " (no frames written or encoder failed)"
                raise RuntimeError(f"encoder failed{detail}")
        except Exception as exc:
            traceback.print_exc()
            log_msg("RENDER", f"FAILED: {exc}")
            self._ui(self._finish_render, False, f"error:\n{exc}")
            return
        finally:
            if pipe_gpu is not None:
                pipe_gpu.release()

        if self.stop_flag:
            if os.path.exists(out_path):
                try:
                    os.remove(out_path)
                except OSError:
                    pass
            log_msg("RENDER", "aborted")
            self._ui(self._finish_render, False, "aborted")
            return

        note = f"\n\n{gpu_fail_msg}" if gpu_fail_msg else ""
        log_msg("RENDER", f"DONE ({used_encoder}) -> {out_path}")
        self._ui(self._update_progress, 1.0, total_written, used_encoder, total_override=trim_total)
        self._ui(self._finish_render, True, f"done ({used_encoder})\n{out_path}{note}")

    def _effective_cam_active(self, pull, zoom):
        return float(zoom) > 1.005

    def _update_progress(self, progress, current, encoder_name="", frame_idx=None, render_fps=None, eta_sec=None, total_override=None):
        self.progress_bar.set(progress)
        suffix = f" [{encoder_name}]" if encoder_name else ""
        frame_part = f" #{frame_idx}" if frame_idx is not None else ""
        perf_part = ""
        if render_fps is not None and render_fps > 0:
            perf_part += f" | {render_fps:.1f}fps"
        if eta_sec is not None and eta_sec >= 0:
            m, s = divmod(int(round(eta_sec)), 60)
            perf_part += f" | ETA {m}:{s:02d}"
        base_total = total_override if total_override is not None else self.total_frames
        total_disp = max(base_total, current)
        self.status_lbl.configure(
            text=f"{current}/{total_disp} ({int(progress * 100)}%){frame_part}{suffix}{perf_part}"
        )

    def _finish_render(self, success, message):
        self.is_rendering = False
        self.btn_render.configure(state="normal")
        self.btn_open.configure(state="normal")
        self.btn_open_osu.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.status_lbl.configure(text="idle" if success else "stopped")
        if success:
            messagebox.showinfo("done", message)
        elif message.startswith("error"):
            messagebox.showerror("error", message)


def main(argv=None):
    parser = argparse.ArgumentParser(description="osu! motion blur & cursor follow renderer")
    parser.add_argument("--video", "-v", help="Path to input video file to open on startup")
    parser.add_argument("--osu", "-r", help="Path to .osr replay or .osu beatmap file to load on startup")
    parser.add_argument("--debug", action="store_true", help="Open Windows debug console window")
    args = parser.parse_args(argv)

    if args.debug:
        show_debug_console_on_start(force=True)
    else:
        show_debug_console_on_start(force=False)

    app = OsuMotionBlurApp()
    if args.video and os.path.isfile(args.video):
        app.after(100, lambda p=args.video: app.open_video(p))
    if args.osu and os.path.isfile(args.osu):
        app.after(180, lambda p=args.osu: app.open_osu_file(p))
    app.mainloop()


if __name__ == "__main__":
    main()