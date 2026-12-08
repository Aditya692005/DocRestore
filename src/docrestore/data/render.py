"""Render clean synthetic document pages with known ground-truth text."""
from __future__ import annotations

import glob
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = [
    "/usr/share/fonts/truetype/**/*.ttf",   # Linux / Colab
    "C:/Windows/Fonts/*.ttf",               # Windows
    "/Library/Fonts/*.ttf",                 # macOS
]
# Fonts that do not look like printed body text
_SKIP = ("ExtraLight", "Condensed", "Symbol", "symbol", "wingding", "webding", "marlett", "holomdl", "segmdl")


@lru_cache(maxsize=1)
def list_fonts() -> list[str]:
    fonts = []
    for pattern in FONT_DIRS:
        fonts += [f for f in glob.glob(pattern, recursive=True) if not any(s in f for s in _SKIP)]
    if not fonts:
        raise RuntimeError("No .ttf fonts found. On Linux: apt-get install fonts-dejavu fonts-liberation")
    return sorted(fonts)


@lru_cache(maxsize=1)
def load_words() -> list[str]:
    """English words from Project Gutenberg (via NLTK)."""
    import nltk

    nltk.download("gutenberg", quiet=True)
    from nltk.corpus import gutenberg

    text = " ".join(gutenberg.raw(f) for f in gutenberg.fileids())
    return [w for w in text.split() if w.isascii()]


def make_page(rng: np.random.Generator, width: int = 768, height: int = 1024,
              font_min: int = 18, font_max: int = 26,
              words: list[str] | None = None, fonts: list[str] | None = None) -> tuple[np.ndarray, str]:
    """Render random text on a white page.

    Returns (uint8 grayscale image of shape (height, width), ground-truth text).
    """
    words = words if words is not None else load_words()
    fonts = fonts if fonts is not None else list_fonts()

    font_size = int(rng.integers(font_min, font_max + 1))
    font = ImageFont.truetype(fonts[rng.integers(len(fonts))], font_size)
    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)

    margin = int(rng.integers(40, 71))
    line_h = int(font_size * rng.uniform(1.4, 1.8))
    max_w = width - 2 * margin
    i = int(rng.integers(0, len(words) - 5000))
    y, lines = margin, []

    while y + line_h < height - margin:
        line = words[i]
        i += 1
        while draw.textlength(line + " " + words[i], font=font) <= max_w:
            line += " " + words[i]
            i += 1
        draw.text((margin, y), line, font=font, fill=int(rng.integers(0, 41)))
        lines.append(line)
        y += line_h
        if rng.random() < 0.08:   # occasional paragraph gap
            y += line_h

    return np.array(img), "\n".join(lines)
