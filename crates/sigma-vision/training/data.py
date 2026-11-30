import os
"""Renders training samples for Sigma's icon recognizer from open icon fonts.

Every sample goes through exactly the steps the Rust side takes (icons.rs): the icon is drawn
on a background, the ink is |pixel - background| (largest channel), its tight box (ink > 40)
is padded to a square and sampled down to 24x24 (4x4 nearest samples per cell, averaged), and
scaled so the strongest ink is 1.
"""
import json, random, re, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classes import CLASSES

import os
D = os.environ.get('ICON_FONTS', 'fonts') + '/'
N = 24
INK = 40

def families():
    fr = json.load(open(D + 'FluentSystemIcons-Regular.json'))
    ff = json.load(open(D + 'FluentSystemIcons-Filled.json'))
    md = {l.split()[0]: int(l.split()[1], 16) for l in open(D + 'MaterialIcons-Regular.codepoints')}
    mo = {l.split()[0]: int(l.split()[1], 16) for l in open(D + 'MaterialIconsOutlined-Regular.codepoints')}
    bs = json.load(open(D + 'bootstrap-icons.json'))
    fa = json.load(open(D + 'icons.json'))
    fl = {}
    for src, font in ((fr, 'FluentSystemIcons-Regular.ttf'), (ff, 'FluentSystemIcons-Filled.ttf')):
        for k, v in src.items():
            m = re.match(r'ic_fluent_(.+)_(20|24)_(regular|filled)$', k)
            if m:
                fl.setdefault(m.group(1), []).append((font, v))
    out = {'fl': fl,
           'md': {k: [('MaterialIcons-Regular.ttf', v)] + ([('MaterialIconsOutlined-Regular.otf', mo[k])] if k in mo else []) for k, v in md.items()},
           'bs': {k: [('bootstrap-icons.woff', v)] for k, v in bs.items()},
           'fa': {}}
    for k, v in fa.items():
        cp = int(v['unicode'], 16)
        g = []
        if 'solid' in v['styles']: g.append(('fa-solid-900.ttf', cp))
        if 'regular' in v['styles']: g.append(('fa-regular-400.ttf', cp))
        if g: out['fa'][k] = g
    return out

_fonts = {}
def font(path, size):
    key = (path, size)
    if key not in _fonts:
        p = path if path.startswith('/') else D + path
        _fonts[key] = ImageFont.truetype(p, size)
    return _fonts[key]

def glyph_mask(path, cp_or_text, size):
    """The glyph's coverage (0..255) on a canvas twice its size."""
    c = size * 3
    im = Image.new('L', (c, c), 0)
    text = chr(cp_or_text) if isinstance(cp_or_text, int) else cp_or_text
    ImageDraw.Draw(im).text((c // 2, c // 2), text, fill=255, font=font(path, size), anchor='mm')
    return im

def colour(rng):
    if rng.random() < 0.6:
        g = rng.randint(0, 255); return (g, g, g)
    return tuple(rng.randint(0, 255) for _ in range(3))

def compose(mask, rng):
    """The mask drawn in a colour on a background colour, as a screen would show it."""
    while True:
        bg, fg = colour(rng), colour(rng)
        if max(abs(a - b) for a, b in zip(bg, fg)) > 90: break
    a = np.asarray(mask, dtype=np.float32)[..., None] / 255
    img = np.array(bg, np.float32) * (1 - a) + np.array(fg, np.float32) * a
    if rng.random() < 0.3:
        img += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)

def features(rgb, jitter=None):
    """The 24x24 input from an RGB crop (numpy HxWx3), as icons.rs computes it."""
    h, w, _ = rgb.shape
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0)
    ink = np.abs(rgb.astype(np.int32) - bg.astype(np.int32)).max(axis=2)
    ys, xs = np.nonzero(ink > INK)
    if len(xs) == 0: return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    if jitter:
        x0 = max(0, x0 + jitter[0]); y0 = max(0, y0 + jitter[1]); x1 = min(w, x1 + jitter[2]); y1 = min(h, y1 + jitter[3])
    return square(ink.astype(np.float32), x0, y0, x1, y1)

def square(ink, x0, y0, x1, y1):
    bw, bh = x1 - x0, y1 - y0
    side = max(bw, bh)
    sx = x0 - (side - bw) / 2.0
    sy = y0 - (side - bh) / 2.0
    h, w = ink.shape
    sub = (np.arange(N * 4) + 0.5) / 4  # sub-sample positions in cells
    ys = np.floor(sy + sub * side / N).astype(int)
    xs = np.floor(sx + sub * side / N).astype(int)
    vy = (ys >= 0) & (ys < h); vx = (xs >= 0) & (xs < w)
    grid = ink[np.clip(ys, 0, h - 1)][:, np.clip(xs, 0, w - 1)] * vy[:, None] * vx[None, :]
    out = grid.reshape(N, 4, N, 4).sum(axis=(1, 3)) / 16
    m = out.max()
    return out / m if m > 0 else None

def sample(path, cp, rng, size=None):
    size = size or rng.randint(11, 40)
    mask = glyph_mask(path, cp, size)
    if rng.random() < 0.15:
        mask = mask.filter(ImageFilter.MaxFilter(3))
    rgb = compose(mask, rng)
    j = [rng.choice([-1, 0, 0, 0, 1]) for _ in range(4)] if rng.random() < 0.5 else None
    return features(rgb, j)
