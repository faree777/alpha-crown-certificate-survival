"""
Does a Robustness CERTIFICATE Survive Deployment?
Verified networks are quantised and pruned before shipping. Nobody re-verifies.

WHY THIS QUESTION
-----------------
Verification research optimises how TIGHTLY and how FAST you can certify a
network. That frontier is well defended and is not where this adds anything.

But every certified network is then put through deployment engineering:
quantised to int8, pruned for latency, fused for a target accelerator. These
are routine, verification-unaware transformations applied AFTER the certificate
is issued.

  A certificate is a statement about a specific weight matrix.
  Deployment changes the weight matrix.
  Does the certificate still hold?

Recent work on floating-point soundness shows that implementation behaviour can
invalidate verification assumptions, so the concern is live. This asks the
deployment-side version: not "is the arithmetic sound" but "is the certified
OBJECT still the one you shipped."

WHAT IS MEASURED
----------------
  Q1  After quantisation/pruning, do previously certified points stay certified?
  Q2  Worse -- do any become genuinely ATTACKABLE, not merely uncertified?
  Q3  Can certificate loss be predicted cheaply, without re-running verification?

Runtime ~45 min CPU (500 certified points; was ~4 min at 40). sklearn
load_digits, no download.
"""

import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)
np.random.seed(0)
OUT = os.path.dirname(os.path.abspath(__file__))


class MLP(nn.Module):
    def __init__(self, din=64, h=32, dout=10):
        super().__init__()
        self.fc1 = nn.Linear(din, h)
        self.fc2 = nn.Linear(h, h)
        self.fc3 = nn.Linear(h, dout)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


def train_model():
    d = load_digits()
    X, y = d.data / 16.0, d.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0,
                                          stratify=y)
    Xtr = torch.tensor(Xtr, dtype=torch.float32)
    ytr = torch.tensor(ytr, dtype=torch.long)
    m = MLP()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    lf = nn.CrossEntropyLoss()
    for _ in range(220):
        opt.zero_grad()
        lf(m(Xtr), ytr).backward()
        opt.step()
    return m, torch.tensor(Xte, dtype=torch.float32), torch.tensor(yte, dtype=torch.long)


# ---------------------------------------------------------------------------
# CROWN verification (same engine as experiment.py, trimmed)
# ---------------------------------------------------------------------------
def _relax(l, u, alpha):
    sp = (l >= 0).float()
    sn = (u <= 0).float()
    un = 1.0 - sp - sn
    den = torch.clamp(u - l, min=1e-9)
    su = u / den
    return sp + un * alpha, sp + un * su, un * (-su * l)


def preacts(model, x, eps, lo=0.0, hi=1.0):
    l0 = torch.clamp(x - eps, lo, hi)
    u0 = torch.clamp(x + eps, lo, hi)
    W1, b1 = model.fc1.weight, model.fc1.bias
    W2, b2 = model.fc2.weight, model.fc2.bias
    mu, r = (u0 + l0) / 2, (u0 - l0) / 2
    c1 = mu @ W1.T + b1
    r1 = r @ W1.abs().T
    l1, u1 = c1 - r1, c1 + r1
    a1 = (u1 > l1.abs()).float()
    sl, su, bu = _relax(l1, u1, a1)

    def bnd(Lam, const, lower=True):
        pos = (Lam >= 0).float() if lower else (Lam < 0).float()
        coef = pos * sl + (1 - pos) * su
        const = const + ((1 - pos) * Lam * bu).sum(-1)
        Lam = Lam * coef
        const = const + (Lam * b1).sum(-1)
        Lam = Lam @ W1
        s = (Lam * mu).sum(-1)
        rad = (Lam.abs() * r).sum(-1)
        return s - rad + const if lower else s + rad + const

    l2 = bnd(W2.clone(), b2.clone(), True)
    u2 = bnd(W2.clone(), b2.clone(), False)
    return (l1, u1), (l2, u2), (l0, u0)


def crown_lb(model, x, eps, c_vec, lo=0.0, hi=1.0):
    (l1, u1), (l2, u2), (l0, u0) = preacts(model, x, eps, lo, hi)
    W1, b1 = model.fc1.weight, model.fc1.bias
    W2, b2 = model.fc2.weight, model.fc2.bias
    W3, b3 = model.fc3.weight, model.fc3.bias
    a1 = (u1 > l1.abs()).float()
    a2 = (u2 > l2.abs()).float()

    Lam = c_vec @ W3
    const = (c_vec * b3).sum()
    sl, su, bu = _relax(l2, u2, a2)
    pos = (Lam >= 0).float()
    const = const + ((1 - pos) * Lam * bu).sum()
    Lam = Lam * (pos * sl + (1 - pos) * su)
    const = const + (Lam * b2).sum()
    Lam = Lam @ W2
    sl, su, bu = _relax(l1, u1, a1)
    pos = (Lam >= 0).float()
    const = const + ((1 - pos) * Lam * bu).sum()
    Lam = Lam * (pos * sl + (1 - pos) * su)
    const = const + (Lam * b1).sum()
    Lam = Lam @ W1
    mu, r = (u0 + l0) / 2, (u0 - l0) / 2
    return (Lam * mu).sum() - (Lam.abs() * r).sum() + const


def margin(t, o, n=10):
    c = torch.zeros(n)
    c[t] = 1.0
    c[o] = -1.0
    return c


def certified(model, x, y, eps):
    for o in range(10):
        if o == int(y):
            continue
        if float(crown_lb(model, x, eps, margin(int(y), o))) <= 0:
            return False
    return True


# ---------------------------------------------------------------------------
# Deployment transformations, applied AFTER certification
# ---------------------------------------------------------------------------
def quantise(model, bits):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for p in m.parameters():
            lo, hi = float(p.min()), float(p.max())
            if hi <= lo:
                continue
            s = (hi - lo) / (2 ** bits - 1)
            p.copy_(torch.round((p - lo) / s) * s + lo)
    return m


def prune(model, frac):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() < 2:
                continue
            k = max(int(frac * p.numel()), 1)
            thr = torch.kthvalue(p.abs().flatten(), k).values
            p.mul_((p.abs() > thr).float())
    return m


# ---------------------------------------------------------------------------
# Is a decertified point merely uncertified, or genuinely attackable?
# ---------------------------------------------------------------------------
def pgd_attack(model, x, y, eps, steps=60, lr=0.01):
    d = torch.zeros_like(x, requires_grad=True)
    for _ in range(steps):
        out = model((x + d).clamp(0, 1))
        loss = -nn.functional.cross_entropy(out.unsqueeze(0),
                                            torch.tensor([int(y)]))
        loss.backward()
        with torch.no_grad():
            d += lr * d.grad.sign()
            d.clamp_(-eps, eps)
        d.grad = None
    with torch.no_grad():
        return int(model((x + d).clamp(0, 1)).argmax()) != int(y)


def weight_delta(a, b):
    num = sum(float(((p - q) ** 2).sum()) for p, q in zip(a.parameters(), b.parameters()))
    den = sum(float((p ** 2).sum()) for p in a.parameters())
    return float(np.sqrt(num / max(den, 1e-12)))


def main():
    print("=" * 78)
    print("Does a robustness certificate survive deployment transformations?")
    print("=" * 78)

    model, Xte, yte = train_model()
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        acc = float((model(Xte).argmax(1) == yte).float().mean())
    print(f"\n[1/4] MLP 64-32-32-10 on sklearn digits, test accuracy {acc:.4f}")

    # Certify each point AT ITS OWN BOUNDARY.
    # A fixed small eps leaves enormous margin, so no realistic weight
    # perturbation can break it -- an earlier version used eps=0.02 and lost
    # 1 certificate out of 47, which says nothing. In practice you certify at
    # the LARGEST radius you can defend, which puts every point near its
    # boundary. That is the regime where the question has an answer.
    # Sample size drives the width of the bootstrap CI on certificate loss.
    # At N = 40 only 39 points certified, so "51% of certificates lost" was
    # 20 of 39 and the 95% CI spanned [0.333, 0.667] -- too wide to separate
    # "a third" from "two thirds". The test split holds 540 points, so 500
    # costs ~12x the compute and narrows the interval by roughly sqrt(12.5).
    N = 500
    base_cert, eps_of = [], {}
    for i in range(N):
        if int(model(Xte[i]).argmax()) != int(yte[i]):
            continue
        lo_e, hi_e = 0.0, 0.3
        for _ in range(12):
            mid = (lo_e + hi_e) / 2
            if certified(model, Xte[i], yte[i], mid):
                lo_e = mid
            else:
                hi_e = mid
        if lo_e > 1e-3:
            base_cert.append(i)
            eps_of[i] = lo_e * 0.98          # just inside the certified radius
    EPS = float(np.mean([eps_of[i] for i in base_cert])) if base_cert else 0.0
    print(f"      certified at each point's own radius: {len(base_cert)}/{N}")
    print(f"      mean certified radius {EPS:.4f}")

    print("\n[2/4] Q1/Q2 -- apply deployment transforms, then RE-verify")
    print("      {:>16} {:>9} {:>12} {:>12} {:>12}".format(
        "transform", "acc", "still cert", "LOST cert", "ATTACKABLE"))
    ops = {
        "quantise 8-bit": lambda m: quantise(m, 8),
        "quantise 6-bit": lambda m: quantise(m, 6),
        "quantise 4-bit": lambda m: quantise(m, 4),
        "prune 10%": lambda m: prune(m, 0.10),
        "prune 25%": lambda m: prune(m, 0.25),
        "prune 40%": lambda m: prune(m, 0.40),
    }
    rows = []
    for name, fn in ops.items():
        m2 = fn(model)
        for p in m2.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            a2 = float((m2(Xte).argmax(1) == yte).float().mean())
        kept, lost, attackable = 0, [], 0
        for i in base_cert:
            if certified(m2, Xte[i], yte[i], eps_of[i]):
                kept += 1
            else:
                lost.append(i)
                for p in m2.parameters():
                    p.requires_grad_(True)
                if pgd_attack(m2, Xte[i], yte[i], eps_of[i]):
                    attackable += 1
                for p in m2.parameters():
                    p.requires_grad_(False)
        rows.append({"op": name, "acc": a2, "kept": kept, "lost": len(lost),
                     "attackable": attackable,
                     "delta": weight_delta(model, m2)})
        print("      {:>16} {:>9.4f} {:>12d} {:>12d} {:>12d}".format(
            name, a2, kept, len(lost), attackable))

    # Bootstrap over the certified points: 39 points is few, and a
    # "51% lost" headline deserves an interval.
    for r in rows:
        n = len(base_cert)
        obs = np.array([1] * r["lost"] + [0] * (n - r["lost"]))
        boot_lost = [float(obs[np.random.default_rng(s_).integers(0, n, n)].mean())
                     for s_ in range(400)]
        r["lost_frac"] = r["lost"] / max(n, 1)
        r["lost_ci"] = [float(np.percentile(boot_lost, 2.5)),
                        float(np.percentile(boot_lost, 97.5))]
    print("")
    print("      bootstrap 95% CI on the fraction of certificates lost:")
    for r in rows:
        print("      {:>16} {:>8.3f}  [{:.3f}, {:.3f}]".format(
            r["op"], r["lost_frac"], r["lost_ci"][0], r["lost_ci"][1]))

    worst = max(rows, key=lambda r: r["lost"])
    print(f"\n      worst: '{worst['op']}' decertified {worst['lost']}/"
          f"{len(base_cert)} previously certified points "
          f"({worst['lost']/max(len(base_cert),1):.0%})")
    atk = sum(r["attackable"] for r in rows)
    print(f"      of all decertified points, {atk} were genuinely ATTACKABLE "
          f"by PGD within the same eps")
    if atk == 0:
        print("      -> certificate loss here is CONSERVATIVE: the guarantee")
        print("         vanishes but no concrete attack was found. Still a")
        print("         problem: you can no longer claim what you shipped.")

    print("\n[3/4] Q3 -- can loss be predicted without re-verifying?")
    print("      {:>16} {:>14} {:>14}".format("transform", "weight delta", "frac lost"))
    for r in rows:
        print("      {:>16} {:>14.5f} {:>14.3f}".format(
            r["op"], r["delta"], r["lost"] / max(len(base_cert), 1)))
    dl = np.array([r["delta"] for r in rows])
    fl = np.array([r["lost"] / max(len(base_cert), 1) for r in rows])
    if dl.std() > 0 and fl.std() > 0:
        rr = float(np.corrcoef(dl, fl)[0, 1])
        print(f"      correlation(weight delta, certificate loss) = {rr:.3f}")
        print("      A norm over weights costs microseconds; re-verification")
        print("      costs minutes per point. If the correlation holds at scale,")
        print("      it is a cheap deployment-time gate.")
    else:
        rr = float("nan")

    print("\n[4/4] The asymmetry worth reporting")
    q = [r for r in rows if r["op"].startswith("quantise")]
    p_ = [r for r in rows if r["op"].startswith("prune")]
    print(f"      quantisation: mean {np.mean([r['lost'] for r in q]):.1f} "
          f"certificates lost, mean accuracy {np.mean([r['acc'] for r in q]):.4f}")
    print(f"      pruning     : mean {np.mean([r['lost'] for r in p_]):.1f} "
          f"certificates lost, mean accuracy {np.mean([r['acc'] for r in p_]):.4f}")
    print("      Accuracy is the metric deployment teams watch. If accuracy")
    print("      holds while certificates fall, the regression is INVISIBLE to")
    print("      every check that is actually run.")

    with open(os.path.join(OUT, "results_certsurvival.json"), "w") as f:
        json.dump({"eps": EPS, "n_certified": len(base_cert),
                   "transforms": rows, "delta_loss_corr": rr}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    names = [r["op"] for r in rows]
    ax[0].bar(range(len(rows)), [r["kept"] for r in rows], label="still certified")
    ax[0].bar(range(len(rows)), [r["lost"] for r in rows],
              bottom=[r["kept"] for r in rows], label="certificate LOST")
    ax[0].set_xticks(range(len(rows)))
    ax[0].set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    ax[0].set_ylabel("points (of originally certified)")
    ax[0].set_title("Certificate survival at each point's radius")
    # every bar totals the same height, so the legend needs headroom of its own
    # rather than sitting on top of the bars
    ax[0].set_ylim(0, len(base_cert) * 1.28)
    ax[0].legend(fontsize=8, loc="upper right", framealpha=0.95)
    ax[0].grid(alpha=0.3, axis="y")

    n_cert = max(len(base_cert), 1)
    ax[1].scatter(dl, fl, s=70, zorder=3)
    # quantise 4-bit and prune 25% land almost on the same point, and the
    # largest transform sits against the right spine, so each label gets its
    # own offset and alignment instead of one fixed up-right nudge
    label_offsets = {
        "quantise 8-bit": (7, -2, "left"),
        "quantise 6-bit": (7, 3, "left"),
        "prune 10%": (7, -9, "left"),
        "quantise 4-bit": (7, 4, "left"),
        "prune 25%": (-8, -10, "right"),
        "prune 40%": (-8, 1, "right"),
    }
    for r in rows:
        dx, dy, ha = label_offsets.get(r["op"], (7, 4, "left"))
        ax[1].annotate(r["op"], (r["delta"], r["lost"] / n_cert),
                       fontsize=7, ha=ha, textcoords="offset points",
                       xytext=(dx, dy))
    ax[1].set_xlim(-0.015, max(dl) * 1.12)
    ax[1].set_ylim(-0.04, max(fl) * 1.12)
    ax[1].set_xlabel("relative weight delta")
    ax[1].set_ylabel("fraction of certificates lost")
    ax[1].set_title("Cheap predictor of certificate loss")
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_certsurvival.png"), dpi=140)
    print("\nDone. Wrote results_certsurvival.json and figure_certsurvival.png")


if __name__ == "__main__":
    main()
