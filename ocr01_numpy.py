import csv, resource, time
import numpy as np

DATA = 'digits01.csv'
H, LR, EPOCHS = 8, 0.15, 200

def logistic_weights(n):
    u, ws = 0.123, np.empty(n)
    for i in range(n):
        ws[i] = -0.5 + u
        u = 4.0 * u * (1.0 - u)
    return ws

def load():
    rows = list(csv.reader(open(DATA)))[1:]
    zeros = [r for r in rows if int(r[-1]) == 0]
    ones = [r for r in rows if int(r[-1]) == 1]
    def mat(rs):
        X = np.array([[float(v) for v in r[:64]] + [1.0] for r in rs], dtype=float)
        Y = np.array([float(int(r[-1])) for r in rs], dtype=float)
        return X, Y
    return (*mat(zeros[:150] + ones[:150]), *mat(zeros[150:] + ones[150:]))

def relu(z): return np.where(z > 0, z, 0.1 * z)
def drelu(z): return np.where(z > 0, 1.0, 0.1)

def forward(Xb, W1, W2):
    Z1 = Xb @ W1.T
    Hm = relu(Z1)
    Hb = np.concatenate([Hm, np.ones((len(Xb), 1))], axis=1)
    Z2 = Hb @ W2
    return Z2, Z1, Hb

def main():
    Xtr, Ytr, Xte, Yte = load()
    ws = logistic_weights(H * 65 + 9)
    W1 = ws[:H * 65].reshape(H, 65).copy()
    W2 = ws[H * 65:].copy()
    Z2, _, _ = forward(Xtr, W1, W2)
    E0 = float(np.mean((Z2 - Ytr) ** 2))
    t0 = time.perf_counter()
    for _ in range(EPOCHS):
        Z2, Z1, Hb = forward(Xtr, W1, W2)
        D = Z2 - Ytr
        dD = 2.0 * D
        dW2 = (Hb * dD[:, None]).mean(axis=0)
        dH = dD[:, None] * W2[:-1][None, :]
        dZ1 = drelu(Z1) * dH
        dW1 = (dZ1[:, :, None] * Xtr[:, None, :]).mean(axis=0)
        W1 = W1 - LR * dW1
        W2 = W2 - LR * dW2
    dt = time.perf_counter() - t0
    Z2, _, _ = forward(Xtr, W1, W2)
    E1 = float(np.mean((Z2 - Ytr) ** 2))
    acc_tr = float(((Z2 >= 0.5).astype(float) == Ytr).mean())
    Z2t, _, _ = forward(Xte, W1, W2)
    acc_te = float(((Z2t >= 0.5).astype(float) == Yte).mean())
    try:
        rss = int(next(l for l in open('/proc/self/status') if l.startswith('VmHWM:')).split()[1])
    except Exception:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f'initial error {E0:.6g}')
    print(f'final error   {E1:.6g}')
    print(f'train accuracy {acc_tr:.4f}')
    print(f'test accuracy  {acc_te:.4f}')
    print(f'training time (s) {dt:.4f}')
    print(f'peak RSS (KB) {rss}')

if __name__ == '__main__':
    main()
