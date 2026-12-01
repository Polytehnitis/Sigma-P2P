import os
import random, re, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import *
from classes import CLASSES

PER_CLASS = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
OTHER = int(sys.argv[2]) if len(sys.argv) > 2 else 30000
fam = families()
names = list(CLASSES) + ['other']
rng = random.Random(42)
TEXT_FONTS = ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
              '/usr/share/fonts/opentype/inter/Inter-Regular.otf', '/usr/share/fonts/truetype/freefont/FreeSans.ttf',
              '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf']

import os
EX = os.environ.get('EXCLUDE')
def glyphs_of(c, only=None):
    out = []
    for f, ns in CLASSES[c].items():
        if (only and f != only) or (not only and f == EX): continue
        for n in ns:
            out += [(g, f) for g in fam[f][n]]
    return out

used = set()
for c in CLASSES:
    for f, ns in CLASSES[c].items():
        for n in ns: used.add((f, n))
KEY = set('''x gear settings cog search magnifying glass zoom arrow chevron dismiss close xmark plus add trash delete bin home house play pause
star heart favorite bell alert notification notifications person user people folder edit pen pencil mic microphone attach paperclip clip lock
info question help check checkmark done copy content save floppy disk print printer send plane camera photo mail email envelope calendar event
filter funnel volume speaker sound wifi link grid apps menu bars list navigation more dots ellipsis horiz vert minus subtract dash remove square
maximize minimize fullscreen crop refresh sync undo redo rotate clockwise counterclockwise repeat download upload share nodes table cells expand
less caret angle circle box blank outline 3 lg fill'''.split())
# Token sets that make a glyph too close to a class to count as "other".
def is_other(f, n):
    if (f, n) in used: return False
    toks = set(re.split(r'[_\-]', n))
    # Only words that name a class's shape disqualify; "circle", "fill" etc. alone do not.
    strong = KEY - {'circle', 'box', 'blank', 'outline', '3', 'lg', 'fill', 'content', 'photo', 'event', 'less', 'nodes', 'table', 'cells', 'more', 'list', 'event', 'crop', 'remove', 'done', 'disk', 'glass', 'sound', 'people'}
    return not (toks & strong)

others = [(g, f) for f in fam for n, gs in fam[f].items() if is_other(f, n) for g in gs]
print('other glyphs', len(others))

X, Y = [], []
def add(path, cp, label):
    s = sample(path, cp, rng)
    if s is not None:
        X.append(s); Y.append(label)

for k, c in enumerate(CLASSES):
    gl = glyphs_of(c)
    for i in range(PER_CLASS):
        (path, cp), _ = gl[i % len(gl)]
        add(path, cp, k)
other = len(CLASSES)
for i in range(OTHER):
    r = rng.random()
    if r < 0.65:
        (path, cp), _ = rng.choice(others)
        add(path, cp, other)
    elif r < 0.9:
        t = ''.join(rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789') for _ in range(rng.choice([1, 1, 2, 3])))
        add(rng.choice(TEXT_FONTS), t, other)
    else:
        size = rng.randint(11, 40)
        im = Image.new('L', (size * 3, size * 3), 0)
        d = ImageDraw.Draw(im)
        a, b = size, size * 2
        if rng.random() < 0.5: d.ellipse([a, a, b, b], fill=255)
        else: d.rectangle([a, a + rng.randint(0, size // 3), b, b], fill=255)
        s = features(compose(im, rng))
        if s is not None: X.append(s); Y.append(other)
X = np.stack(X).astype(np.float16); Y = np.array(Y, np.int16)
np.savez_compressed(os.environ.get('OUT','data.npz'), X=X, Y=Y, names=np.array(names))
print(X.shape, np.bincount(Y))

if EX:
    X, Y = [], []
    for k, c in enumerate(CLASSES):
        gl = glyphs_of(c, EX)
        for i in range(100):
            (path, cp), _ = gl[i % len(gl)]
            add(path, cp, k)
    np.savez_compressed('holdout.npz', X=np.stack(X), Y=np.array(Y))
