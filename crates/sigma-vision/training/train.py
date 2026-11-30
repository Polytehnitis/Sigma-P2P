import os, numpy as np, torch, torch.nn as nn, sys, time
torch.manual_seed(0)
d = np.load('data.npz')
X = torch.tensor(d['X'].astype(np.float32)).unsqueeze(1); Y = torch.tensor(d['Y'].astype(np.int64))
names = list(d['names']); C = len(names)
perm = torch.randperm(len(X)); X, Y = X[perm], Y[perm]
nv = len(X) // 10
Xv, Yv, Xt, Yt = X[:nv], Y[:nv], X[nv:], Y[nv:]
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.c1 = nn.Conv2d(1, 16, 3, padding=1); s.c2 = nn.Conv2d(16, 32, 3, padding=1); s.c3 = nn.Conv2d(32, 64, 3, padding=1)
        s.f1 = nn.Linear(64 * 9, 96); s.f2 = nn.Linear(96, C); s.p = nn.MaxPool2d(2); s.r = nn.ReLU()
    def forward(s, x):
        x = s.p(s.r(s.c1(x))); x = s.p(s.r(s.c2(x))); x = s.p(s.r(s.c3(x)))
        return s.f2(s.r(s.f1(x.flatten(1))))
net = Net()
opt = torch.optim.Adam(net.parameters(), 2e-3)
E = int(sys.argv[1]) if len(sys.argv) > 1 else 12
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=E * (len(Xt) // 256 + 1))
lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
for ep in range(E):
    t = time.time(); net.train(); p = torch.randperm(len(Xt))
    for i in range(0, len(Xt), 256):
        b = p[i:i + 256]
        opt.zero_grad(); l = lossf(net(Xt[b]), Yt[b]); l.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad(): acc = (net(Xv).argmax(1) == Yv).float().mean().item()
    print(ep, round(l.item(), 3), round(acc, 4), round(time.time() - t, 1), flush=True)
import os
torch.save(net.state_dict(), os.environ.get('NET', 'net.pt'))
if os.environ.get('HOLDOUT'):
    h = np.load('holdout.npz'); hx = torch.tensor(h['X'].astype(np.float32)).unsqueeze(1); hy = torch.tensor(h['Y'].astype(np.int64))
    with torch.no_grad():
        pr = torch.softmax(net(hx), 1); conf, pred = pr.max(1)
    for th in (0.5, 0.8):
        keep = (conf >= th) & (pred != C - 1)
        print('holdout th', th, 'answered', round(keep.float().mean().item(), 3), 'precision', round((pred[keep] == hy[keep]).float().mean().item(), 3))
with torch.no_grad():
    pr = torch.softmax(net(Xv), 1); conf, pred = pr.max(1)
    for th in (0.5, 0.7, 0.8, 0.9):
        keep = (conf >= th) & (pred != C - 1)
        right = (pred[keep] == Yv[keep]).float().mean().item()
        print('th', th, 'answered', round(keep.float().mean().item(), 3), 'precision', round(right, 4),
              'other->class', round(((Yv == C - 1) & keep).float().sum().item() / (Yv == C - 1).sum().item(), 4))
