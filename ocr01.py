#!/usr/bin/env python3
import csv, json, math, resource, sys, time

DATA = 'digits01.csv'
WEIGHTS = 'ocr01-weights.json'
H, IN, OUT = 8, 65, 9
LR, EPOCHS = 0.15, 200

def logistic_weights(n):
    u, ws = 0.123, []
    for _ in range(n):
        ws.append(-0.5 + u)
        u = 4.0 * u * (1.0 - u)
    return ws

def load(path=DATA):
    rows = list(csv.reader(open(path)))[1:]
    zeros = [r for r in rows if int(r[-1]) == 0]
    ones  = [r for r in rows if int(r[-1]) == 1]
    def vec(r):
        return [float(v) for v in r[:64]] + [1.0]
    def lab(r):
        return float(int(r[-1]))
    return ([vec(r) for r in zeros[:150] + ones[:150]],
            [lab(r) for r in zeros[:150] + ones[:150]],
            [vec(r) for r in zeros[150:] + ones[150:]],
            [lab(r) for r in zeros[150:] + ones[150:]])

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def relu(z):
    return z if z > 0 else 0.1 * z

def drelu(z):
    return 1.0 if z > 0 else 0.1

def forward(Xb, Y, W1, W2):
    n = len(Xb)
    Z1 = [[dot(x, w) for w in W1] for x in Xb]
    Hm = [[relu(z) for z in row] for row in Z1]
    Hb = [h + [1.0] for h in Hm]
    Z2 = [dot(h, W2) for h in Hb]
    D = [z - y for z, y in zip(Z2, Y)]
    E = sum(d * d for d in D) / n
    return E, D, Z1, Hb

def train():
    Xtr, Ytr, Xte, Yte = load()
    ws = logistic_weights(H * IN + OUT)
    W1 = [ws[i * IN:(i + 1) * IN] for i in range(H)]
    W2 = ws[H * IN:]
    n = len(Xtr)
    E0, *_ = forward(Xtr, Ytr, W1, W2)
    t0 = time.perf_counter()
    for _ in range(EPOCHS):
        _, D, Z1, Hb = forward(Xtr, Ytr, W1, W2)
        dD = [2.0 * d for d in D]
        dW2 = [sum(dD[i] * Hb[i][k] for i in range(n)) / n for k in range(OUT)]
        dH = [[dD[i] * W2[j] for j in range(H)] for i in range(n)]
        dZ1 = [[drelu(Z1[i][j]) * dH[i][j] for j in range(H)] for i in range(n)]
        dW1 = [[sum(dZ1[i][j] * Xtr[i][k] for i in range(n)) / n for k in range(IN)]
               for j in range(H)]
        W1 = [[W1[j][k] - LR * dW1[j][k] for k in range(IN)] for j in range(H)]
        W2 = [W2[k] - LR * dW2[k] for k in range(OUT)]
    dt = time.perf_counter() - t0
    E1, *_ = forward(Xtr, Ytr, W1, W2)
    def acc(X, Y):
        _, _, _, Hb = forward(X, Y, W1, W2)
        pred = [1.0 if dot(h, W2) >= 0.5 else 0.0 for h in Hb]
        return sum(p == y for p, y in zip(pred, Y)) / len(Y)
    try:
        rss = int(next(l for l in open('/proc/self/status') if l.startswith('VmHWM:')).split()[1])
    except (OSError, StopIteration):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    json.dump({'W1': W1, 'W2': W2}, open(WEIGHTS, 'w'))
    print(f'initial error          {E0:.6g}')
    print(f'final error            {E1:.6g}')
    print(f'train accuracy         {acc(Xtr, Ytr):.4f}')
    print(f'test accuracy          {acc(Xte, Yte):.4f}')
    print(f'training time (s)      {dt:.4f}')
    print(f'peak RSS (KB)          {rss}')

def infer():
    Xtr, Ytr, Xte, Yte = load()
    p = json.load(open(WEIGHTS))
    W1, W2 = p['W1'], p['W2']
    def acc(X, Y):
        _, _, _, Hb = forward(X, Y, W1, W2)
        pred = [1.0 if dot(h, W2) >= 0.5 else 0.0 for h in Hb]
        return sum(a == b for a, b in zip(pred, Y)) / len(Y)
    Ete, *_ = forward(Xte, Yte, W1, W2)
    print(f'test error             {Ete:.6g}')
    print(f'train accuracy         {acc(Xtr, Ytr):.4f}')
    print(f'test accuracy          {acc(Xte, Yte):.4f}')

if __name__ == '__main__':
    (infer if len(sys.argv) > 1 and sys.argv[1] == 'infer' else train)()
