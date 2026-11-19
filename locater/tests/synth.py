"""Synthetic 1080p desktop scenes with ground-truth word boxes.

Lets us measure OCR/locate recall, click accuracy and latency offline, without
touching the real screen or injecting any input.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
FONTS = {
    "sans": "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "liberation": "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "mono": "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
}
VOCAB = (
    "kernel system window browser network settings account billing project server "
    "service report update search result history profile message document folder "
    "download upload install package version release module driver memory storage "
    "display keyboard monitor battery wireless bluetooth terminal command output "
    "process thread socket buffer config option preview export import archive "
    "calendar contacts schedule meeting website article section summary overview"
).split()


@dataclass
class Word:
    text: str
    bbox: tuple[int, int, int, int]  # x, y, w, h


@dataclass
class Scene:
    name: str
    image: np.ndarray  # BGR
    words: list[Word]
    lines: list[list[Word]]


def _font(kind: str, size: int):
    return ImageFont.truetype(FONTS[kind], size)


def _draw_line(d, x, y, words, font, fill):
    out = []
    for text in words:
        bb = d.textbbox((x, y), text, font=font)
        d.text((x, y), text, font=font, fill=fill)
        out.append(Word(text, (bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1])))
        x = bb[2] + int(font.size * 0.35)
    return out


def _paragraph(d, rng, box, font, fill, line_gap, per_line=(6, 11)):
    x0, y0, x1, y1 = box
    lines, y = [], y0
    while y + font.size < y1:
        words = [rng.choice(VOCAB) for _ in range(rng.randint(*per_line))]
        line = _draw_line(d, x0, y, words, font, fill)
        if line and line[-1].bbox[0] + line[-1].bbox[2] <= x1:
            lines.append(line)
        y += line_gap
    return lines


def make_scene(kind: str, seed: int = 0) -> Scene:
    rng = random.Random(seed)
    dark = kind in ("dark_terminal", "dark_page")
    bg = (24, 26, 31) if dark else (255, 255, 255)
    fg = (222, 224, 230) if dark else (32, 33, 36)
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    lines: list[list[Word]] = []

    if kind == "light_page":  # article-style: sidebar + dense paragraphs
        d.rectangle([0, 0, 260, H], fill=(246, 246, 248))
        lines += _paragraph(d, rng, (20, 80, 250, 1000), _font("sans", 15), fg, 34, (1, 2))
        lines += _paragraph(d, rng, (300, 90, 1850, 1040), _font("sans", 15), fg, 24)
    elif kind == "dark_terminal":  # light page left, dark mono terminal right
        d.rectangle([0, 0, 959, H], fill=(255, 255, 255))
        lines += _paragraph(d, rng, (40, 60, 930, 1040), _font("liberation", 16), (32, 33, 36), 30)
        lines += _paragraph(d, rng, (980, 40, 1900, 1050), _font("mono", 14), fg, 20, (5, 9))
    elif kind == "small_text":  # 11px UI text
        lines += _paragraph(d, rng, (40, 40, 1880, 1050), _font("liberation", 11), fg, 17, (10, 20))
    elif kind == "dark_page":
        lines += _paragraph(d, rng, (60, 60, 1860, 1040), _font("sans", 16), fg, 28, (8, 14))
    elif kind == "band_edges":  # words centred exactly on the 4-band cut lines
        lines += _paragraph(d, rng, (60, 40, 1860, 1050), _font("sans", 16), fg, 54, (4, 8))
        for cut in (270, 540, 810):
            y = cut - 9
            lines.append(_draw_line(d, 700, y, ["boundary", "target", f"x{cut}"], _font("sans", 18), fg))
    else:
        raise ValueError(kind)

    bgr = np.array(img)[:, :, ::-1].copy()
    return Scene(kind, bgr, [w for ln in lines for w in ln], lines)


SCENES = ["light_page", "dark_terminal", "small_text", "dark_page", "band_edges"]
