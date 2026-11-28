"""NumPy port of the certificate-survival experiment, so it can run in a browser.

PyTorch is not available in the browser Python runtime, and the verifier here
is pure tensor arithmetic with no autograd in it, so it ports directly. The
network is NOT retrained: `weights.npz` holds the exact parameters the PyTorch
run produced, so every bound computed here is the same number the published
experiment computed.

`verify_against_torch()` checks that claim: it recomputes the certified set and
the per-transform survival with both implementations and reports any
disagreement. See the bottom of this file.
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights.npz")


# ---------------------------------------------------------------------------
# the network: 64 -> 32 -> 32 -> 10, ReLU
# ---------------------------------------------------------------------------
class MLP:
    def __init__(self, W1, b1, W2, b2, W3, b3):
        self.W1, self.b1 = W1, b1
        self.W2, self.b2 = W2, b2
        self.W3, self.b3 = W3, b3

    @staticmethod
    def load(path=WEIGHTS):
        z = np.load(path)
        return MLP(*(z[k].astype(np.float64) for k in
                     ("W1", "b1", "W2", "b2", "W3", "b3")))

    def copy(self):
        return MLP(*(a.copy() for a in self.params()))

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def set_params(self, ps):
        (self.W1, self.b1, self.W2, self.b2, self.W3, self.b3) = ps

    def __call__(self, x):
        x = np.atleast_2d(x)
        h1 = np.maximum(x @ self.W1.T + self.b1, 0)
        h2 = np.maximum(h1 @ self.W2.T + self.b2, 0)
        return h2 @ self.W3.T + self.b3

    def predict(self, x):
        return int(np.argmax(self(x)[0])) if np.ndim(x) == 1 else \
            np.argmax(self(x), axis=1)


# ---------------------------------------------------------------------------
# CROWN bounds -- a line-for-line port of crown_lb / preacts
# ---------------------------------------------------------------------------
def _relax(l, u, alpha):
    sp = (l >= 0).astype(np.float64)
    sn = (u <= 0).astype(np.float64)
    un = 1.0 - sp - sn
    den = np.clip(u - l, 1e-9, None)
    su = u / den
    return sp + un * alpha, sp + un * su, un * (-su * l)


def preacts(m, x, eps, lo=0.0, hi=1.0):
    l0 = np.clip(x - eps, lo, hi)
    u0 = np.clip(x + eps, lo, hi)
    W1, b1, W2, b2 = m.W1, m.b1, m.W2, m.b2
    mu, r = (u0 + l0) / 2, (u0 - l0) / 2
    c1 = mu @ W1.T + b1
    r1 = r @ np.abs(W1).T
    l1, u1 = c1 - r1, c1 + r1
    a1 = (u1 > np.abs(l1)).astype(np.float64)
    sl, su, bu = _relax(l1, u1, a1)

    def bnd(Lam, const, lower=True):
        pos = (Lam >= 0).astype(np.float64) if lower else \
            (Lam < 0).astype(np.float64)
        coef = pos * sl + (1 - pos) * su
        const = const + ((1 - pos) * Lam * bu).sum(-1)
        Lam = Lam * coef
        const = const + (Lam * b1).sum(-1)
        Lam = Lam @ W1
        s = (Lam * mu).sum(-1)
        rad = (np.abs(Lam) * r).sum(-1)
        return s - rad + const if lower else s + rad + const

    l2 = bnd(W2.copy(), b2.copy(), True)
    u2 = bnd(W2.copy(), b2.copy(), False)
    return (l1, u1), (l2, u2), (l0, u0)


def crown_lb(m, x, eps, c_vec, lo=0.0, hi=1.0):
    (l1, u1), (l2, u2), (l0, u0) = preacts(m, x, eps, lo, hi)
    W1, b1, W2, b2, W3, b3 = m.W1, m.b1, m.W2, m.b2, m.W3, m.b3
    a1 = (u1 > np.abs(l1)).astype(np.float64)
    a2 = (u2 > np.abs(l2)).astype(np.float64)

    Lam = c_vec @ W3
    const = (c_vec * b3).sum()
    sl, su, bu = _relax(l2, u2, a2)
    pos = (Lam >= 0).astype(np.float64)
    const = const + ((1 - pos) * Lam * bu).sum()
    Lam = Lam * (pos * sl + (1 - pos) * su)
    const = const + (Lam * b2).sum()
    Lam = Lam @ W2
    sl, su, bu = _relax(l1, u1, a1)
    pos = (Lam >= 0).astype(np.float64)
    const = const + ((1 - pos) * Lam * bu).sum()
    Lam = Lam * (pos * sl + (1 - pos) * su)
    const = const + (Lam * b1).sum()
    Lam = Lam @ W1
    mu, r = (u0 + l0) / 2, (u0 - l0) / 2
    return float((Lam * mu).sum() - (np.abs(Lam) * r).sum() + const)


def margin(t, o, n=10):
    c = np.zeros(n)
    c[t] = 1.0
    c[o] = -1.0
    return c


def certified(m, x, y, eps):
    """True when no label can overtake y anywhere in the eps-ball."""
    for o in range(10):
        if o == int(y):
            continue
        if crown_lb(m, x, eps, margin(int(y), o)) <= 0:
            return False
    return True


# ---------------------------------------------------------------------------
# deployment transforms, applied AFTER certification
# ---------------------------------------------------------------------------
def quantise(m, bits):
    out = m.copy()
    ps = []
    for p in out.params():
        lo, hi = float(p.min()), float(p.max())
        if hi <= lo:
            ps.append(p)
            continue
        s = (hi - lo) / (2 ** bits - 1)
        ps.append(np.round((p - lo) / s) * s + lo)
    out.set_params(ps)
    return out


def prune(m, frac):
    out = m.copy()
    ps = []
    for p in out.params():
        if p.ndim < 2:
            ps.append(p)
            continue
        k = max(int(frac * p.size), 1)
        thr = np.partition(np.abs(p).ravel(), k - 1)[k - 1]
        ps.append(p * (np.abs(p) > thr))
    out.set_params(ps)
    return out


def weight_delta(a, b):
    num = sum(float(((p - q) ** 2).sum()) for p, q in zip(a.params(), b.params()))
    den = sum(float((p ** 2).sum()) for p in a.params())
    return float(np.sqrt(num / max(den, 1e-12)))


# ---------------------------------------------------------------------------
# PGD, with the gradient written out by hand (no autograd in the browser)
# ---------------------------------------------------------------------------
def _grad_logits_wrt_input(m, x, g_out):
    """Backprop g_out through the ReLU MLP to the input."""
    z1 = x @ m.W1.T + m.b1
    h1 = np.maximum(z1, 0)
    z2 = h1 @ m.W2.T + m.b2
    g2 = (g_out @ m.W3) * (z2 > 0)
    g1 = (g2 @ m.W2) * (z1 > 0)
    return g1 @ m.W1


def pgd_attack(m, x, y, eps, steps=60, lr=0.01):
    """Signed-gradient ascent on the cross-entropy of the true class."""
    y = int(y)
    d = np.zeros_like(x)
    for _ in range(steps):
        xa = np.clip(x + d, 0.0, 1.0)
        logits = m(xa)[0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        # d(CE)/d(logits) for the true label, ascending the loss
        g_out = p.copy()
        g_out[y] -= 1.0
        g = _grad_logits_wrt_input(m, xa[None, :], g_out[None, :])[0]
        d = np.clip(d + lr * np.sign(g), -eps, eps)
    return int(np.argmax(m(np.clip(x + d, 0.0, 1.0))[0])) != y


# ---------------------------------------------------------------------------
# data: scikit-learn ships with the browser runtime, so no file to carry
# ---------------------------------------------------------------------------
def test_set():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    d = load_digits()
    X, y = d.data / 16.0, d.target
    _, Xte, _, yte = train_test_split(X, y, test_size=0.3, random_state=0,
                                      stratify=y)
    return Xte.astype(np.float64), yte.astype(int)


# ---------------------------------------------------------------------------
# the check that this file is allowed to exist
# ---------------------------------------------------------------------------
def verify_against_torch(n_points=120, eps=0.0625, verbose=True):
    """Recompute everything both ways and report any disagreement.

    Run this after changing either implementation. It needs PyTorch, so it runs
    on a workstation, not in the browser.
    """
    import experiment_certsurvival as T
    import torch

    Xte, yte = test_set()
    tm = T.MLP()
    z = np.load(WEIGHTS)
    with torch.no_grad():
        tm.fc1.weight.copy_(torch.tensor(z["W1"]))
        tm.fc1.bias.copy_(torch.tensor(z["b1"]))
        tm.fc2.weight.copy_(torch.tensor(z["W2"]))
        tm.fc2.bias.copy_(torch.tensor(z["b2"]))
        tm.fc3.weight.copy_(torch.tensor(z["W3"]))
        tm.fc3.bias.copy_(torch.tensor(z["b3"]))
    nm = MLP.load()

    Xt = torch.tensor(Xte, dtype=torch.float32)
    yt = torch.tensor(yte, dtype=torch.long)

    bad = []
    max_lb_gap = 0.0
    for i in range(n_points):
        a = certified(nm, Xte[i], yte[i], eps)
        b = T.certified(tm, Xt[i], yt[i], eps)
        if a != bool(b):
            bad.append(("certified", i, a, bool(b)))
        lb_n = crown_lb(nm, Xte[i], eps, margin(int(yte[i]), (int(yte[i]) + 1) % 10))
        lb_t = float(T.crown_lb(tm, Xt[i], eps,
                                T.margin(int(yte[i]), (int(yte[i]) + 1) % 10)))
        max_lb_gap = max(max_lb_gap, abs(lb_n - lb_t))

    for kind, amt in (("quantise", 6), ("quantise", 4), ("prune", 0.25),
                      ("prune", 0.4)):
        n2 = quantise(nm, amt) if kind == "quantise" else prune(nm, amt)
        t2 = T.quantise(tm, amt) if kind == "quantise" else T.prune(tm, amt)
        an = sum(certified(n2, Xte[i], yte[i], eps) for i in range(n_points))
        at = sum(bool(T.certified(t2, Xt[i], yt[i], eps)) for i in range(n_points))
        if an != at:
            bad.append((f"{kind} {amt}", "certified count", an, at))
        dn, dt = weight_delta(nm, n2), T.weight_delta(tm, t2)
        if abs(dn - dt) > 1e-5:
            bad.append((f"{kind} {amt}", "weight_delta", dn, dt))
        if verbose:
            print(f"  {kind} {amt}: numpy {an} certified, torch {at}, "
                  f"delta {dn:.6f} vs {dt:.6f}")

    if verbose:
        print(f"  largest CROWN lower-bound gap over {n_points} points: "
              f"{max_lb_gap:.3e}")
        print("  DISAGREEMENTS:", bad if bad else "none")
    return bad, max_lb_gap


if __name__ == "__main__":
    verify_against_torch()
