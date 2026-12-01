import os
import numpy as np, torch, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sd = torch.load('net.pt')
layers = ['c1', 'c2', 'c3', 'f1', 'f2']
blob = bytearray(b'SGIC' + struct.pack('<I', 1))
q = {}
for l in layers:
    w = sd[l + '.weight'].numpy().astype(np.float32); b = sd[l + '.bias'].numpy().astype(np.float32)
    o = w.shape[0]; flat = w.reshape(o, -1)
    scale = np.abs(flat).max(1) / 127; scale[scale == 0] = 1
    qi = np.clip(np.round(flat / scale[:, None]), -127, 127).astype(np.int8)
    blob += struct.pack('<II', o, flat.shape[1]) + scale.astype('<f4').tobytes() + qi.tobytes() + b.astype('<f4').tobytes()
    q[l] = (qi.astype(np.float32) * scale[:, None]).reshape(w.shape), b
open('icons.bin', 'wb').write(blob)
print(len(blob))
# Reference forward with the quantized weights, as the Rust code does it.
def conv(x, w, b):  # x: C,H,W ; same padding
    C, H, W = x.shape; o = w.shape[0]
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    out = np.zeros((o, H, W), np.float32)
    for dy in range(3):
        for dx in range(3):
            out += np.einsum('oc,chw->ohw', w[:, :, dy, dx], xp[:, dy:dy + H, dx:dx + W])
    return np.maximum(out + b[:, None, None], 0)
def pool(x):
    C, H, W = x.shape; return x.reshape(C, H // 2, 2, W // 2, 2).max(axis=(2, 4))
def forward(x):
    x = x[None]
    for l in ['c1', 'c2', 'c3']: x = pool(conv(x, *q[l]))
    x = np.maximum(q['f1'][0] @ x.reshape(-1) + q['f1'][1], 0)
    return q['f2'][0] @ x + q['f2'][1]
d = np.load('data.npz'); X = d['X'].astype(np.float32); Y = d['Y']
idx = np.random.default_rng(0).choice(len(X), 2000, replace=False)
pred = np.array([forward(X[i]).argmax() for i in idx]); print('quantized acc (mostly train)', (pred == Y[idx]).mean())
h = np.load('holdout.npz')
# write a few fixtures for the Rust test: input + expected logits
np.save('fixture_x.npy', X[idx[:3]]); np.save('fixture_logits.npy', np.stack([forward(X[i]) for i in idx[:3]])); print(Y[idx[:3]])
