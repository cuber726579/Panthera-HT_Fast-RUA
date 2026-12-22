"""Pure-Python deterministic vector text-to-strokes planner (ASCII + Chinese centerline strokes).

Coordinate convention inside each normalized character cell:
- ``sr`` in ``[-0.5, +0.5]``: left -> right along the reading direction ``u_right``
- ``sd`` in ``[-0.5, +0.5]``: top -> bottom along the line-down direction ``u_down``

Default tabletop writing axes facing an operator standing in front of Panthera (+X forward, +Y left):
- ``u_right = (0.0, -1.0)`` (left-to-right from robot's +Y toward -Y, or customizable)
- ``u_down  = (1.0,  0.0)`` (top-to-bottom along +X, or customizable)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Iterable, Sequence

import numpy as np

# Normalized single-line strokes: list of polylines, each polyline is [(sr, sd), ...]
# sr in [-0.5, 0.5] (left->right), sd in [-0.5, 0.5] (top->bottom)
ASCII_STROKES: dict[str, list[list[tuple[float, float]]]] = {
    "0": [[(-0.32, -0.48), (0.32, -0.48), (0.32, 0.48), (-0.32, 0.48), (-0.32, -0.48)]],
    "1": [[(-0.12, -0.32), (0.0, -0.48), (0.0, 0.48)], [(-0.22, 0.48), (0.22, 0.48)]],
    "2": [[(-0.32, -0.32), (-0.18, -0.48), (0.22, -0.48), (0.34, -0.30), (0.34, -0.12), (-0.34, 0.48), (0.36, 0.48)]],
    "3": [[(-0.32, -0.48), (0.32, -0.48), (0.32, -0.04), (-0.12, -0.04)], [(0.32, -0.04), (0.32, 0.48), (-0.32, 0.48)]],
    "4": [[(0.18, 0.48), (0.18, -0.48), (-0.36, 0.16), (0.38, 0.16)]],
    "5": [[(0.32, -0.48), (-0.32, -0.48), (-0.32, -0.04), (0.26, -0.04), (0.34, 0.12), (0.34, 0.36), (0.20, 0.48), (-0.32, 0.48)]],
    "6": [[(0.28, -0.48), (-0.26, -0.48), (-0.34, -0.20), (-0.34, 0.36), (-0.20, 0.48), (0.24, 0.48), (0.34, 0.34), (0.34, 0.04), (-0.34, 0.04)]],
    "7": [[(-0.36, -0.48), (0.36, -0.48), (-0.12, 0.48)]],
    "8": [[(-0.30, -0.48), (0.30, -0.48), (0.30, 0.48), (-0.30, 0.48), (-0.30, -0.48)], [(-0.30, 0.0), (0.30, 0.0)]],
    "9": [[(0.32, 0.0), (-0.28, 0.0), (-0.32, -0.48), (0.32, -0.48), (0.32, 0.48), (-0.24, 0.48)]],
    "A": [[(-0.36, 0.48), (0.0, -0.48), (0.36, 0.48)], [(-0.20, 0.12), (0.20, 0.12)]],
    "B": [[(-0.32, -0.48), (-0.32, 0.48)], [(-0.32, -0.48), (0.22, -0.48), (0.32, -0.32), (0.32, -0.12), (0.20, 0.0), (-0.32, 0.0)], [(0.20, 0.0), (0.34, 0.14), (0.34, 0.36), (0.22, 0.48), (-0.32, 0.48)]],
    "C": [[(0.34, -0.32), (0.20, -0.48), (-0.20, -0.48), (-0.34, -0.30), (-0.34, 0.30), (-0.20, 0.48), (0.20, 0.48), (0.34, 0.32)]],
    "D": [[(-0.32, -0.48), (-0.32, 0.48)], [(-0.32, -0.48), (0.14, -0.48), (0.34, -0.26), (0.34, 0.26), (0.14, 0.48), (-0.32, 0.48)]],
    "E": [[(0.32, -0.48), (-0.32, -0.48), (-0.32, 0.48), (0.32, 0.48)], [(-0.32, 0.0), (0.20, 0.0)]],
    "F": [[(0.32, -0.48), (-0.32, -0.48), (-0.32, 0.48)], [(-0.32, 0.0), (0.20, 0.0)]],
    "G": [[(0.34, -0.32), (0.20, -0.48), (-0.20, -0.48), (-0.34, -0.30), (-0.34, 0.30), (-0.20, 0.48), (0.24, 0.48), (0.34, 0.32), (0.34, 0.04), (0.06, 0.04)]],
    "H": [[(-0.32, -0.48), (-0.32, 0.48)], [(0.32, -0.48), (0.32, 0.48)], [(-0.32, 0.0), (0.32, 0.0)]],
    "I": [[(-0.24, -0.48), (0.24, -0.48)], [(0.0, -0.48), (0.0, 0.48)], [(-0.24, 0.48), (0.24, 0.48)]],
    "J": [[(-0.10, -0.48), (0.28, -0.48)], [(0.16, -0.48), (0.16, 0.32), (0.02, 0.48), (-0.22, 0.48), (-0.32, 0.32)]],
    "K": [[(-0.32, -0.48), (-0.32, 0.48)], [(0.32, -0.48), (-0.32, 0.06)], [(-0.14, -0.08), (0.34, 0.48)]],
    "L": [[(-0.32, -0.48), (-0.32, 0.48), (0.32, 0.48)]],
    "M": [[(-0.36, 0.48), (-0.36, -0.48), (0.0, 0.14), (0.36, -0.48), (0.36, 0.48)]],
    "N": [[(-0.34, 0.48), (-0.34, -0.48), (0.34, 0.48), (0.34, -0.48)]],
    "O": [[(-0.22, -0.48), (0.22, -0.48), (0.34, -0.28), (0.34, 0.28), (0.22, 0.48), (-0.22, 0.48), (-0.34, 0.28), (-0.34, -0.28), (-0.22, -0.48)]],
    "P": [[(-0.32, 0.48), (-0.32, -0.48), (0.22, -0.48), (0.34, -0.32), (0.34, -0.10), (0.22, 0.04), (-0.32, 0.04)]],
    "Q": [[(-0.22, -0.48), (0.22, -0.48), (0.34, -0.28), (0.34, 0.28), (0.22, 0.48), (-0.22, 0.48), (-0.34, 0.28), (-0.34, -0.28), (-0.22, -0.48)], [(0.08, 0.20), (0.38, 0.52)]],
    "R": [[(-0.32, 0.48), (-0.32, -0.48), (0.22, -0.48), (0.34, -0.32), (0.34, -0.10), (0.22, 0.04), (-0.32, 0.04)], [(0.04, 0.04), (0.34, 0.48)]],
    "S": [[(0.32, -0.34), (0.18, -0.48), (-0.20, -0.48), (-0.34, -0.32), (-0.34, -0.14), (-0.20, -0.02), (0.20, 0.04), (0.34, 0.18), (0.34, 0.34), (0.18, 0.48), (-0.20, 0.48), (-0.34, 0.34)]],
    "T": [[(-0.36, -0.48), (0.36, -0.48)], [(0.0, -0.48), (0.0, 0.48)]],
    "U": [[(-0.34, -0.48), (-0.34, 0.30), (-0.20, 0.48), (0.20, 0.48), (0.34, 0.30), (0.34, -0.48)]],
    "V": [[(-0.36, -0.48), (0.0, 0.48), (0.36, -0.48)]],
    "W": [[(-0.40, -0.48), (-0.20, 0.48), (0.0, -0.10), (0.20, 0.48), (0.40, -0.48)]],
    "X": [[(-0.34, -0.48), (0.34, 0.48)], [(0.34, -0.48), (-0.34, 0.48)]],
    "Y": [[(-0.34, -0.48), (0.0, 0.02), (0.34, -0.48)], [(0.0, 0.02), (0.0, 0.48)]],
    "Z": [[(-0.34, -0.48), (0.34, -0.48), (-0.34, 0.48), (0.34, 0.48)]],
    "+": [[(-0.30, 0.0), (0.30, 0.0)], [(0.0, -0.30), (0.0, 0.30)]],
    "-": [[(-0.30, 0.0), (0.30, 0.0)]],
    "=": [[(-0.30, -0.14), (0.30, -0.14)], [(-0.30, 0.14), (0.30, 0.14)]],
    "*": [[(-0.26, -0.26), (0.26, 0.26)], [(0.26, -0.26), (-0.26, 0.26)], [(-0.32, 0.0), (0.32, 0.0)]],
    "/": [[(0.30, -0.48), (-0.30, 0.48)]],
    ".": [[(-0.04, 0.42), (0.04, 0.42), (0.04, 0.48), (-0.04, 0.48), (-0.04, 0.42)]],
    ",": [[(0.04, 0.38), (-0.06, 0.54)]],
    ":": [[(0.0, -0.20), (0.0, -0.14)], [(0.0, 0.24), (0.0, 0.30)]],
    "!": [[(0.0, -0.48), (0.0, 0.22)], [(0.0, 0.40), (0.0, 0.48)]],
    "?": [[(-0.26, -0.32), (-0.12, -0.48), (0.18, -0.48), (0.30, -0.32), (0.30, -0.14), (0.0, 0.06), (0.0, 0.22)], [(0.0, 0.40), (0.0, 0.48)]],
    "(": [[(0.16, -0.50), (-0.12, -0.22), (-0.12, 0.22), (0.16, 0.50)]],
    ")": [[(-0.16, -0.50), (0.12, -0.22), (0.12, 0.22), (-0.16, 0.50)]],
    "_": [[(-0.36, 0.48), (0.36, 0.48)]],
}

# Built-in Chinese character single-line centerline medians (sr in [-0.5, 0.5], sd in [-0.5, 0.5])
HANZI_STROKES: dict[str, list[list[tuple[float, float]]]] = {
    "一": [[(-0.42, 0.0), (0.42, 0.0)]],
    "二": [[(-0.34, -0.22), (0.34, -0.22)], [(-0.44, 0.24), (0.44, 0.24)]],
    "三": [[(-0.34, -0.32), (0.34, -0.32)], [(-0.28, 0.0), (0.28, 0.0)], [(-0.44, 0.34), (0.44, 0.34)]],
    "十": [[(-0.42, -0.04), (0.42, -0.04)], [(0.0, -0.46), (0.0, 0.46)]],
    "口": [[(-0.32, -0.30), (-0.32, 0.32)], [(-0.32, -0.30), (0.32, -0.30), (0.32, 0.32)], [(-0.32, 0.32), (0.32, 0.32)]],
    "日": [[(-0.30, -0.40), (-0.30, 0.42)], [(-0.30, -0.40), (0.30, -0.40), (0.30, 0.42)], [(-0.30, 0.0), (0.28, 0.0)], [(-0.30, 0.42), (0.30, 0.42)]],
    "中": [[(-0.34, -0.20), (-0.34, 0.14)], [(-0.34, -0.20), (0.34, -0.20), (0.34, 0.14)], [(-0.34, 0.14), (0.34, 0.14)], [(0.0, -0.48), (0.0, 0.48)]],
    "人": [[(0.04, -0.42), (-0.14, 0.04), (-0.42, 0.42)], [(-0.04, -0.08), (0.20, 0.22), (0.44, 0.42)]],
    "大": [[(-0.40, -0.10), (0.40, -0.10)], [(0.0, -0.46), (-0.06, 0.06), (-0.42, 0.44)], [(0.0, -0.04), (0.22, 0.24), (0.42, 0.44)]],
    "天": [[(-0.34, -0.34), (0.34, -0.34)], [(-0.42, -0.04), (0.42, -0.04)], [(0.0, -0.34), (-0.08, 0.10), (-0.42, 0.44)], [(0.0, -0.04), (0.22, 0.24), (0.42, 0.44)]],
    "王": [[(-0.34, -0.36), (0.34, -0.36)], [(-0.28, 0.0), (0.28, 0.0)], [(0.0, -0.36), (0.0, 0.38)], [(-0.44, 0.38), (0.44, 0.38)]],
    "工": [[(-0.36, -0.34), (0.36, -0.34)], [(0.0, -0.34), (0.0, 0.36)], [(-0.44, 0.36), (0.44, 0.36)]],
    "土": [[(-0.34, -0.06), (0.34, -0.06)], [(0.0, -0.44), (0.0, 0.38)], [(-0.44, 0.38), (0.44, 0.38)]],
    "上": [[(0.0, -0.44), (0.0, 0.38)], [(0.0, -0.08), (0.30, -0.08)], [(-0.44, 0.38), (0.44, 0.38)]],
    "下": [[(-0.44, -0.38), (0.44, -0.38)], [(0.0, -0.38), (0.0, 0.44)], [(0.06, -0.06), (0.28, 0.12)]],
    "你": [
        [(-0.22, -0.44), (-0.44, 0.02)],
        [(-0.32, -0.18), (-0.32, 0.46)],
        [(0.02, -0.44), (-0.12, -0.12)],
        [(-0.06, -0.26), (0.38, -0.26), (0.28, -0.08)],
        [(0.14, -0.24), (0.14, 0.42), (0.04, 0.32)],
        [(0.0, 0.04), (-0.14, 0.30)],
        [(0.28, 0.04), (0.42, 0.30)],
    ],
    "好": [
        [(-0.26, -0.44), (-0.38, 0.04), (-0.14, 0.28)],
        [(-0.14, -0.14), (-0.24, 0.24), (-0.42, 0.42)],
        [(-0.46, -0.10), (-0.08, -0.14)],
        [(0.04, -0.36), (0.38, -0.36), (0.20, -0.12)],
        [(0.20, -0.12), (0.24, 0.42), (0.10, 0.32)],
        [(-0.02, 0.04), (0.44, 0.04)],
    ],
    "高": [
        [(-0.04, -0.48), (0.04, -0.38)],
        [(-0.42, -0.36), (0.42, -0.36)],
        [(-0.22, -0.24), (-0.22, -0.08)],
        [(-0.22, -0.24), (0.22, -0.24), (0.22, -0.08)],
        [(-0.22, -0.08), (0.22, -0.08)],
        [(-0.38, 0.04), (-0.38, 0.46)],
        [(-0.38, 0.04), (0.38, 0.04), (0.38, 0.44), (0.26, 0.34)],
        [(-0.16, 0.16), (-0.16, 0.34)],
        [(-0.16, 0.16), (0.16, 0.16), (0.16, 0.34)],
        [(-0.16, 0.34), (0.16, 0.34)],
    ],
    "机": [
        [(-0.44, -0.14), (-0.08, -0.14)],
        [(-0.26, -0.46), (-0.26, 0.46)],
        [(-0.26, -0.12), (-0.44, 0.24)],
        [(-0.26, -0.06), (-0.10, 0.14)],
        [(0.04, -0.34), (0.04, 0.16), (-0.08, 0.44)],
        [(0.04, -0.34), (0.28, -0.34), (0.28, 0.38), (0.42, 0.38), (0.42, 0.24)],
    ],
    "器": [
        [(-0.36, -0.42), (-0.36, -0.20)],
        [(-0.36, -0.42), (-0.10, -0.42), (-0.10, -0.20)],
        [(-0.36, -0.20), (-0.10, -0.20)],
        [(0.10, -0.42), (0.10, -0.20)],
        [(0.10, -0.42), (0.36, -0.42), (0.36, -0.20)],
        [(0.10, -0.20), (0.36, -0.20)],
        [(-0.40, -0.02), (0.40, -0.02)],
        [(0.0, -0.16), (-0.14, 0.08), (-0.44, 0.22)],
        [(0.0, -0.02), (0.22, 0.12), (0.44, 0.22)],
        [(-0.36, 0.22), (-0.36, 0.44)],
        [(-0.36, 0.22), (-0.10, 0.22), (-0.10, 0.44)],
        [(-0.36, 0.44), (-0.10, 0.44)],
        [(0.10, 0.22), (0.10, 0.44)],
        [(0.10, 0.22), (0.36, 0.22), (0.36, 0.44)],
        [(0.10, 0.44), (0.36, 0.44)],
    ],
}

_SVG_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def parse_makemeahanzi_medians(
    medians: Sequence[Sequence[Sequence[float]]],
) -> list[list[tuple[float, float]]]:
    """Convert Make-Me-a-Hanzi ``medians`` (1024x1024 box, y-up with baseline offset 900) to ``(sr, sd)``."""
    strokes: list[list[tuple[float, float]]] = []
    for raw_stroke in medians:
        poly: list[tuple[float, float]] = []
        for pt in raw_stroke:
            mx, my = float(pt[0]), float(pt[1])
            sr = (mx / 1024.0) - 0.5
            # Make-Me-a-Hanzi SVG transform: scale(1, -1) translate(0, -900) => y_top_down = 900 - my
            sd = ((900.0 - my) / 1024.0) - 0.5
            poly.append((float(np.clip(sr, -0.5, 0.5)), float(np.clip(sd, -0.5, 0.5))))
        if len(poly) >= 2:
            strokes.append(poly)
    return strokes


def parse_svg_centerline_path(svg_d: str, viewbox_size: float = 1024.0) -> list[list[tuple[float, float]]]:
    """Parse simple single-line SVG ``M x y L x y ...`` centerline path strings into ``(sr, sd)``."""
    tokens = re.findall(r"[MmLl]|[-+]?(?:\d+\.?\d*|\.\d+)", svg_d)
    strokes: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    cmd = "M"
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in ("M", "m", "L", "l"):
            if tok in ("M", "m") and len(cur) >= 2:
                strokes.append(cur)
                cur = []
            cmd = tok
            idx += 1
            continue
        x = float(tokens[idx])
        y = float(tokens[idx + 1])
        idx += 2
        if cmd in ("m", "l") and cur:
            prev_x = (cur[-1][0] + 0.5) * viewbox_size
            prev_y = (cur[-1][1] + 0.5) * viewbox_size
            x += prev_x
            y += prev_y
        sr = (x / viewbox_size) - 0.5
        sd = (y / viewbox_size) - 0.5
        cur.append((sr, sd))
        if cmd == "M":
            cmd = "L"
        elif cmd == "m":
            cmd = "l"
    if len(cur) >= 2:
        strokes.append(cur)
    return strokes


def load_makemeahanzi_graphics(jsonl_path: str | Path) -> dict[str, list[list[tuple[float, float]]]]:
    """Optionally load external Make-Me-a-Hanzi ``graphics.txt`` JSONL dictionary."""
    out: dict[str, list[list[tuple[float, float]]]] = {}
    p = Path(jsonl_path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        ch = row.get("character")
        med = row.get("medians")
        if ch and med:
            out[str(ch)] = parse_makemeahanzi_medians(med)
    return out


def glyph_strokes(
    ch: str,
    *,
    extra_hanzi: dict[str, list[list[tuple[float, float]]]] | None = None,
) -> tuple[list[list[tuple[float, float]]], float]:
    """Return ``(strokes, width_ratio_of_height)`` for a single character."""
    if ch == " ":
        return [], 0.55
    if extra_hanzi and ch in extra_hanzi:
        return extra_hanzi[ch], 0.95
    if ch in HANZI_STROKES:
        return HANZI_STROKES[ch], 0.95
    upper = ch.upper()
    if upper in ASCII_STROKES:
        # Lowercase letters rendered slightly smaller inside the lower/middle band
        if ch.islower():
            scaled = [[(sr * 0.82, sd * 0.72 + 0.12) for sr, sd in poly] for poly in ASCII_STROKES[upper]]
            return scaled, 0.58
        return ASCII_STROKES[upper], 0.65
    # Deterministic fallback placeholder box with diagonal for any unmapped character
    fallback = [
        [(-0.32, -0.36), (0.32, -0.36), (0.32, 0.36), (-0.32, 0.36), (-0.32, -0.36)],
        [(-0.20, 0.0), (0.20, 0.0)],
    ]
    return fallback, 0.80


def plan_text_strokes(
    text: str,
    origin_xyz: Sequence[float],
    char_height_m: float = 0.035,
    plane_abc: tuple[float, float, float] | None = None,
    z_lift_m: float = 0.015,
    z_press_m: float = -0.0015,
    *,
    u_right: Sequence[float] = (0.0, -1.0),
    u_down: Sequence[float] | None = None,
    char_spacing_ratio: float = 0.22,
    line_spacing_ratio: float = 1.35,
    extra_hanzi: dict[str, list[list[tuple[float, float]]]] | None = None,
) -> list[tuple[list[float], bool]]:
    """Plan deterministic 3D pen-up / pen-down Cartesian waypoints for ``text``.

    Args:
        text: String to write (supports ASCII letters/digits/math, built-in Chinese characters,
            spaces, and ``\\n`` multi-line breaks).
        origin_xyz: ``[x0, y0, z0]`` center of the first character on the writing surface (meters).
        char_height_m: Character height in meters (default ``0.035`` = 3.5 cm).
        plane_abc: Optional ``(a, b, c)`` tilted surface ``z(x, y) = a*x + b*y + c``; when ``None``,
            uses flat ``z = origin_xyz[2]``.
        z_lift_m: Clearance height above surface when traveling pen-up (default ``+15 mm``).
        z_press_m: Contact offset relative to surface when writing pen-down (default ``-1.5 mm``).
        u_right: 2D ``(dx, dy)`` reading direction vector on the tabletop plane.
        u_down: Optional 2D ``(dx, dy)`` top-to-bottom direction; defaults to 90 deg clockwise from
            ``u_right`` in the right-handed ``(+X forward, +Y left)`` base frame.

    Returns:
        List of ``([x, y, z], is_pen_down)`` waypoints starting and ending in a safe pen-up hover.
    """
    origin = np.asarray(origin_xyz, dtype=float).reshape(3)
    h = float(char_height_m)
    if h <= 0.0 or not math.isfinite(h):
        raise ValueError("char_height_m must be finite and positive")

    ur = np.asarray(u_right[:2], dtype=float)
    ur_norm = float(np.linalg.norm(ur))
    if ur_norm < 1e-9:
        raise ValueError("u_right must be a non-zero 2D vector")
    ur = ur / ur_norm

    if u_down is None:
        # In (+X forward, +Y left) top view, if u_right = (0, -1) (toward right -Y),
        # u_down = (-1, 0) (toward closer -X) so writing faces the front/base upright;
        # Wait: cross(u_right_3d, u_down_3d) along -Z (into table): (ur_x, ur_y, 0) x (ud_x, ud_y, 0) = (0, 0, -1)
        # => ur_x * ud_y - ur_y * ud_x = -1 => ud = (ur_y, -ur_x)
        ud = np.array([ur[1], -ur[0]], dtype=float)
    else:
        ud = np.asarray(u_down[:2], dtype=float)
        ud_norm = float(np.linalg.norm(ud))
        if ud_norm < 1e-9:
            raise ValueError("u_down must be a non-zero 2D vector")
        ud = ud / ud_norm

    def _surface_z(x_val: float, y_val: float) -> float:
        if plane_abc is None:
            return float(origin[2])
        a, b, c = plane_abc
        return float(a * x_val + b * y_val + c)

    waypoints: list[tuple[list[float], bool]] = []
    lines = str(text).splitlines() or [str(text)]

    for line_idx, line in enumerate(lines):
        cursor_right = 0.0
        line_offset_xy = line_idx * (h * float(line_spacing_ratio)) * ud

        for ch in line:
            strokes, width_ratio = glyph_strokes(ch, extra_hanzi=extra_hanzi)
            w = h * width_ratio
            center_xy = origin[:2] + line_offset_xy + (cursor_right + 0.5 * w) * ur
            cursor_right += w + h * float(char_spacing_ratio)

            for poly in strokes:
                if len(poly) < 2:
                    continue
                pts_xy = [
                    center_xy + (float(sr) * w) * ur + (float(sd) * h) * ud
                    for sr, sd in poly
                ]
                # 1) Pen-up move above stroke start
                x0, y0 = float(pts_xy[0][0]), float(pts_xy[0][1])
                z0 = _surface_z(x0, y0)
                waypoints.append(([round(x0, 5), round(y0, 5), round(z0 + float(z_lift_m), 5)], False))
                # 2) Pen-down touch & trace all vertices of the stroke
                for p_xy in pts_xy:
                    px, py = float(p_xy[0]), float(p_xy[1])
                    pz = _surface_z(px, py) + float(z_press_m)
                    waypoints.append(([round(px, 5), round(py, 5), round(pz, 5)], True))
                # 3) Pen-up lift vertically at stroke end
                xe, ye = float(pts_xy[-1][0]), float(pts_xy[-1][1])
                ze = _surface_z(xe, ye)
                waypoints.append(([round(xe, 5), round(ye, 5), round(ze + float(z_lift_m), 5)], False))

    return waypoints


def plan_box_strokes(
    origin_xyz: Sequence[float],
    side_m: float = 0.08,
    plane_abc: tuple[float, float, float] | None = None,
    z_lift_m: float = 0.015,
    z_press_m: float = -0.0015,
) -> list[tuple[list[float], bool]]:
    """Plan a closed calibration square of side ``side_m`` centered at ``origin_xyz``."""
    o = np.asarray(origin_xyz, dtype=float).reshape(3)
    half = 0.5 * float(side_m)
    corners_xy = [
        (float(o[0] + half), float(o[1] + half)),
        (float(o[0] + half), float(o[1] - half)),
        (float(o[0] - half), float(o[1] - half)),
        (float(o[0] - half), float(o[1] + half)),
        (float(o[0] + half), float(o[1] + half)),
    ]

    def _z(x_val: float, y_val: float) -> float:
        if plane_abc is None:
            return float(o[2])
        return float(plane_abc[0] * x_val + plane_abc[1] * y_val + plane_abc[2])

    x0, y0 = corners_xy[0]
    wps: list[tuple[list[float], bool]] = [([x0, y0, _z(x0, y0) + float(z_lift_m)], False)]
    for cx, cy in corners_xy:
        wps.append(([cx, cy, _z(cx, cy) + float(z_press_m)], True))
    xe, ye = corners_xy[-1]
    wps.append(([xe, ye, _z(xe, ye) + float(z_lift_m)], False))
    return wps


def resample_stroke_2d(
    points_uv: Sequence[Sequence[float]],
    *,
    step_m: float = 0.002,
) -> list[tuple[float, float]]:
    """Resample a 2D polyline ``[(u, v), ...]`` to uniform arc-length spacing ``<= step_m``."""
    pts = [(float(pt[0]), float(pt[1])) for pt in points_uv]
    if len(pts) <= 1:
        return pts
    ds = max(1e-4, float(step_m))
    out: list[tuple[float, float]] = [pts[0]]
    for (u0, v0), (u1, v1) in zip(pts[:-1], pts[1:]):
        du = u1 - u0
        dv = v1 - v0
        dist = math.hypot(du, dv)
        n = max(1, int(math.ceil(dist / ds)))
        for i in range(1, n + 1):
            t = i / float(n)
            out.append((u0 + t * du, v0 + t * dv))
    return out


def text_to_strokes_2d(
    text: str,
    *,
    origin_uv: tuple[float, float] = (0.0, 0.0),
    char_height_m: float = 0.04,
    char_spacing_ratio: float = 0.22,
    line_spacing_ratio: float = 1.35,
    extra_hanzi: dict[str, list[list[tuple[float, float]]]] | None = None,
) -> list[list[tuple[float, float]]]:
    """Convert ASCII/digits/math/Chinese ``text`` into 2D ``(u, v)`` plane strokes (+u right, +v up)."""
    h = float(char_height_m)
    if h <= 0.0:
        raise ValueError("char_height_m must be positive")
    u_orig, v_orig = float(origin_uv[0]), float(origin_uv[1])
    strokes_out: list[list[tuple[float, float]]] = []
    lines = str(text).splitlines() or [str(text)]

    for line_idx, line in enumerate(lines):
        cursor_u = 0.0
        v_line = v_orig - line_idx * (h * float(line_spacing_ratio))
        for ch in line:
            glyph, width_ratio = glyph_strokes(ch, extra_hanzi=extra_hanzi)
            w = h * width_ratio
            cu = u_orig + cursor_u + 0.5 * w
            cursor_u += w + h * float(char_spacing_ratio)
            for poly in glyph:
                if len(poly) < 2:
                    continue
                # glyph_strokes uses (sr right, sd down); invert sd for +v up in WritingPlaneConfig
                strokes_out.append(
                    [(round(cu + float(sr) * w, 5), round(v_line - float(sd) * h, 5)) for sr, sd in poly]
                )
    return strokes_out


def stage3_sponge_test_strokes(size_m: float = 0.05) -> list[list[tuple[float, float]]]:
    """Canonical Stage 3 sponge/marker calibration pattern: 4 strokes (cross H, cross V, square, '4')."""
    s = max(0.015, float(size_m))
    half = 0.5 * s
    # 1) Horizontal cross stroke (left-shifted)
    cx = -0.8 * s
    cross_h = [(cx - 0.35 * s, 0.0), (cx + 0.35 * s, 0.0)]
    # 2) Vertical cross stroke
    cross_v = [(cx, 0.35 * s), (cx, -0.35 * s)]
    # 3) Closed square centered at (0, 0)
    sq_h = 0.4 * s
    square = [
        (-sq_h, -sq_h),
        (sq_h, -sq_h),
        (sq_h, sq_h),
        (-sq_h, sq_h),
        (-sq_h, -sq_h),
    ]
    # 4) Single-stroke '4' (right-shifted)
    fx = 0.9 * s
    four = [
        (fx + 0.15 * s, half),
        (fx - 0.25 * s, -0.05 * s),
        (fx + 0.30 * s, -0.05 * s),
        (fx + 0.15 * s, -0.05 * s),
        (fx + 0.15 * s, -half),
    ]
    return [cross_h, cross_v, square, four]
