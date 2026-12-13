import lzma
import os
import struct
import tempfile
import unittest

import numpy as np

import osu_motion_blur as omb


def _encode_uleb128(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _osu_str(s: str) -> bytes:
    if not s:
        return b"\x00"
    raw = s.encode("utf-8")
    return b"\x0b" + _encode_uleb128(len(raw)) + raw


def _make_synthetic_osr(mods: int = 0) -> bytes:
    header = struct.pack("<Bi", 0, 20240101)
    strings = _osu_str("d41d8cd98f00b204e9800998ecf8427e") + _osu_str("Cookiezi") + _osu_str("abcd")
    stats = struct.pack("<hhhhhhih?i", 300, 0, 0, 50, 0, 0, 1000000, 500, True, mods)
    replay_str = "0|256|100|0,150|300|100|5,150|120|300|0,-12345|0|0|32768"
    comp = lzma.compress(replay_str.encode("utf-8"), format=lzma.FORMAT_ALONE)
    return (
        header
        + strings
        + stats
        + _osu_str("")
        + struct.pack("<q", 638000000000000000)
        + struct.pack("<i", len(comp))
        + comp
        + struct.pack("<q", 123456789)
    )


class TestOsuMotionBlurCore(unittest.TestCase):
    def test_build_blur_spec_backward_recursive(self):
        spec = omb.build_blur_spec(samples=9, decay=1.65, symmetric=False)
        self.assertTrue(spec.recursive)
        self.assertGreater(spec.total_w, 0.0)
        self.assertEqual(spec.offsets[-1], 0)
        self.assertAlmostEqual(float(spec.weights.sum()), spec.total_w, places=5)

    def test_recursive_matches_non_recursive_cpu(self):
        frames = {i: np.full((32, 32, 3), (i * 23) % 256, dtype=np.uint8) for i in range(12)}
        spec = omb.build_blur_spec(samples=5, decay=1.5, symmetric=False)
        self.assertTrue(spec.recursive)
        b_rec = omb.CpuFastBlender(gamma=1.2)
        b_ref = omb.CpuFastBlender(gamma=1.2)
        for idx in range(12):
            out_rec = b_rec.render_frame(frames, idx, 11, spec, intensity=0.85, allow_recursive=True)
            out_ref = b_ref.render_frame(frames, idx, 11, spec, intensity=0.85, allow_recursive=False)
            max_diff = int(np.max(np.abs(out_rec.astype(np.int16) - out_ref.astype(np.int16))))
            self.assertLessEqual(max_diff, 1, f"frame {idx} diverged by {max_diff}")

    def test_build_blur_spec_symmetric(self):
        spec = omb.build_blur_spec(samples=6, decay=2.0, symmetric=True)
        self.assertFalse(spec.recursive)
        self.assertEqual(spec.offsets[0], -spec.offsets[-1])

    def test_parse_osr_with_hr_and_dt_mods(self):
        mods = omb.OSU_MOD_HR | omb.OSU_MOD_DT
        blob = _make_synthetic_osr(mods=mods)
        with tempfile.NamedTemporaryFile(suffix=".osr", delete=False) as tf:
            tf.write(blob)
            path = tf.name
        try:
            parsed = omb.parse_osu_file(path)
            self.assertEqual(parsed.kind, "osr")
            self.assertIn("+HRDT", parsed.title)
            self.assertAlmostEqual(parsed.speed_multiplier, 1.5)
            # Original y=100 -> HR flips to 384 - 100 = 284
            self.assertAlmostEqual(float(parsed.ys_osu[0]), 284.0)
            # Original dt=150 -> DT divides by 1.5 -> 100ms
            self.assertAlmostEqual(float(parsed.times_ms[1]), 100.0)
        finally:
            os.remove(path)

    def test_cpu_fast_blender_and_post_odd_dimensions(self):
        h, w = 121, 161
        frames = {
            0: np.full((h, w, 3), 40, dtype=np.uint8),
            1: np.full((h, w, 3), 120, dtype=np.uint8),
            2: np.full((h, w, 3), 220, dtype=np.uint8),
        }
        spec = omb.build_blur_spec(samples=3, decay=1.5, symmetric=False)
        blender = omb.CpuFastBlender(gamma=1.2, cache_size=16)
        blurred = blender.render_frame(frames, 2, 2, spec, intensity=0.8, allow_recursive=True)
        self.assertEqual(blurred.shape, (h, w, 3))
        self.assertTrue(40 < int(blurred.mean()) < 220)

        out_w, out_h = w - (w % 2), h - (h % 2)
        resized = blurred[:out_h, :out_w].copy()
        fx = dict(omb.FX_DEFAULTS, vignette=0.4, grain=0.2, bloom=0.5)
        post = omb.make_post(fx, None, None, 1, 16.6, 60.0, 10, (0, 0, w, h), w, h, out_w, out_h)
        final = omb.apply_post_cpu(resized, post)
        self.assertEqual(final.shape, (out_h, out_w, 3))

    def test_cursor_camera_tracker(self):
        tracker = omb.CursorCameraTracker(640, 360, lookahead_frames=2)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        frame[176:184, 416:424] = 255
        pos, ok = tracker.detect_cursor(frame)
        self.assertTrue(ok)
        self.assertLess(abs(pos[0] - 420), 12.0)
        self.assertLess(abs(pos[1] - 180), 12.0)
        box = tracker.compute_crop_box(640, 360, pos, pull=0.8, smooth=0.3, zoom=1.25)
        self.assertEqual(len(box), 4)
        self.assertLess(box[2], 640)


if __name__ == "__main__":
    unittest.main()
