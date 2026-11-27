"""
Sensitivity-Weighted Alpha Initialisation for Tighter Neural Network Verification

WHAT THIS IMPLEMENTS
--------------------
From scratch, no verification library:
  1. IBP      -- interval bound propagation (fast, loose)
  2. CROWN    -- backward linear relaxation (tighter)
  3. a-CROWN  -- CROWN with the ReLU lower-bound slopes alpha optimised by
                 gradient ascent on the certified bound
  4. THE CONTRIBUTION: a sensitivity-weighted initialisation of alpha

WHY THE INITIALISATION MATTERS
------------------------------
alpha-CROWN optimises one slope per unstable ReLU. Standard practice initialises
alpha_j = 1 if u_j > |l_j| else 0 -- a purely LOCAL rule using only that neuron's
own pre-activation bounds. It ignores how much the final bound actually depends
on that neuron.

We instead initialise alpha from the BACKWARD SENSITIVITY coefficient Lambda_j,
which CROWN already computes for free. Neurons the output barely depends on start
neutral; neurons it depends on strongly start at the slope that helps them most.

This costs nothing (Lambda is already computed) and should converge faster.

Dataset: sklearn load_digits (8x8, bundled with sklearn -- NO DOWNLOAD).
Runtime: ~2 minutes on CPU.
"""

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
DEV = "cpu"


# ---------------------------------------------------------------------------
# Small ReLU MLP -- small enough to verify exactly, real enough to be nontrivial
# ---------------------------------------------------------------------------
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
    X = d.data / 16.0
    y = d.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    Xtr = torch.tensor(Xtr, dtype=torch.float32)
    ytr = torch.tensor(ytr, dtype=torch.long)
    Xte_t = torch.tensor(Xte, dtype=torch.float32)
    yte_t = torch.tensor(yte, dtype=torch.long)

    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    lossf = nn.CrossEntropyLoss()
    for ep in range(220):
        opt.zero_grad()
        loss = lossf(model(Xtr), ytr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (model(Xte_t).argmax(1) == yte_t).float().mean().item()
    return model, Xte_t, yte_t, acc


# ---------------------------------------------------------------------------
# IBP: interval arithmetic forward
# ---------------------------------------------------------------------------
def ibp_preacts(model, x, eps, lo=0.0, hi=1.0):
    """Return pre-activation [l, u] for each hidden layer, plus output bounds."""
    l0 = torch.clamp(x - eps, lo, hi)
    u0 = torch.clamp(x + eps, lo, hi)
    pre = []
    cl, cu = l0, u0
    for layer in (model.fc1, model.fc2, model.fc3):
        W, b = layer.weight, layer.bias
        mu, r = (cu + cl) / 2, (cu - cl) / 2
        c = mu @ W.T + b
        rad = r @ W.abs().T
        zl, zu = c - rad, c + rad
        pre.append((zl, zu))
        cl, cu = torch.relu(zl), torch.relu(zu)
    return pre, (l0, u0)


# ---------------------------------------------------------------------------
# CROWN: backward linear relaxation.
# Returns a lower bound on  c^T f(x)  for all x in the input box.
# ---------------------------------------------------------------------------
def _relu_relax_coeffs(l, u, alpha):
    """
    Per-neuron linear relaxation of ReLU on [l, u].
      lower:  a >= alpha * z
      upper:  a <= su * z + tu      with su = u/(u-l), tu = -su*l
    Returns (slope_lo, slope_up, bias_up, mask_unstable)
    """
    stable_pos = (l >= 0).float()
    stable_neg = (u <= 0).float()
    unstable = 1.0 - stable_pos - stable_neg

    denom = torch.clamp(u - l, min=1e-9)
    su = u / denom
    tu = -su * l

    slope_lo = stable_pos + unstable * alpha
    slope_up = stable_pos + unstable * su
    bias_up = unstable * tu
    return slope_lo, slope_up, bias_up, unstable


def crown_preacts(model, x, eps, lo=0.0, hi=1.0):
    """
    TIGHTER INTERMEDIATE BOUNDS via recursive CROWN.

    The IBP version above computes layer-2 pre-activation bounds with interval
    arithmetic through the ReLU, which is loose and compounds. Here layer-2
    bounds are obtained by running a CROWN backward pass for EVERY layer-2
    neuron at once -- a linear relaxation rather than an interval one.

    Layer 1 needs no improvement: it is affine in the input, so interval
    arithmetic on the input box is already exact for z1.

    Returns [(l1, u1), (l2, u2)] with l2/u2 strictly tighter than IBP's.
    """
    l0 = torch.clamp(x - eps, lo, hi)
    u0 = torch.clamp(x + eps, lo, hi)
    W1, b1 = model.fc1.weight, model.fc1.bias
    W2, b2 = model.fc2.weight, model.fc2.bias

    mu, r = (u0 + l0) / 2, (u0 - l0) / 2
    c1 = mu @ W1.T + b1
    r1 = r @ W1.abs().T
    l1, u1 = c1 - r1, c1 + r1          # exact for an affine first layer

    # relaxation coefficients for relu(z1), standard alpha heuristic
    a1 = (u1 > l1.abs()).float()
    sl, su, bu, _ = _relu_relax_coeffs(l1, u1, a1)

    def bound(Lam, const, lower=True):
        """Bound Lam . a1 + const over the input box (lower or upper)."""
        if lower:
            pos = (Lam >= 0).float()
        else:
            pos = (Lam < 0).float()        # swap relaxation choice for upper
        coef = pos * sl + (1 - pos) * su
        const = const + ((1 - pos) * Lam * bu).sum(-1)
        Lam = Lam * coef
        const = const + (Lam * b1).sum(-1)
        Lam = Lam @ W1
        if lower:
            return (Lam * mu).sum(-1) - (Lam.abs() * r).sum(-1) + const
        return (Lam * mu).sum(-1) + (Lam.abs() * r).sum(-1) + const

    l2 = bound(W2.clone(), b2.clone(), lower=True)
    u2 = bound(W2.clone(), b2.clone(), lower=False)
    return [(l1, u1), (l2, u2)]


def crown_lower_v2(model, x, eps, c_vec, alphas=None, lo=0.0, hi=1.0, tight=False):
    """
    Backward CROWN for a 3-layer ReLU MLP.
    alphas: list [alpha_layer1, alpha_layer2] each shape (h,), in [0,1], or None
            for the standard heuristic init.
    Returns (lower_bound_scalar, sensitivity_layer1, sensitivity_layer2)
    """
    pre, (l0, u0) = ibp_preacts(model, x, eps, lo, hi)
    (l1, u1), (l2, u2), _ = pre
    if tight:
        (l1, u1), (l2, u2) = crown_preacts(model, x, eps, lo, hi)

    W1, b1 = model.fc1.weight, model.fc1.bias
    W2, b2 = model.fc2.weight, model.fc2.bias
    W3, b3 = model.fc3.weight, model.fc3.bias

    if alphas is None:
        a1 = (u1 > l1.abs()).float()
        a2 = (u2 > l2.abs()).float()
    else:
        a1, a2 = alphas

    # ---- start from output: f = c^T W3 a2 + c^T b3
    Lam = c_vec @ W3
    const = (c_vec * b3).sum()
    sens2 = Lam.detach().clone()

    # ---- relax layer-2 ReLU
    sl, su_, bu, _ = _relu_relax_coeffs(l2, u2, a2)
    pos = (Lam >= 0).float()
    coef = pos * sl + (1 - pos) * su_          # choose relaxation per sign
    const = const + ((1 - pos) * Lam * bu).sum()
    Lam = Lam * coef

    # ---- through W2: Lam . z2 = Lam . (W2 a1 + b2)
    const = const + (Lam * b2).sum()
    Lam = Lam @ W2
    sens1 = Lam.detach().clone()

    # ---- relax layer-1 ReLU
    sl, su_, bu, _ = _relu_relax_coeffs(l1, u1, a1)
    pos = (Lam >= 0).float()
    coef = pos * sl + (1 - pos) * su_
    const = const + ((1 - pos) * Lam * bu).sum()
    Lam = Lam * coef

    # ---- through W1: Lam . z1 = Lam . (W1 x + b1)
    const = const + (Lam * b1).sum()
    Lam = Lam @ W1                              # coefficients on the INPUT

    # ---- minimise Lam . x over the input box [l0, u0]
    mu, r = (u0 + l0) / 2, (u0 - l0) / 2
    lb = (Lam * mu).sum() - (Lam.abs() * r).sum() + const
    return lb, sens1, sens2


def ibp_lower(model, x, eps, c_vec, lo=0.0, hi=1.0):
    pre, _ = ibp_preacts(model, x, eps, lo, hi)
    zl, zu = pre[-1]
    return (torch.where(c_vec >= 0, c_vec * zl, c_vec * zu)).sum()


# ---------------------------------------------------------------------------
# alpha-CROWN: optimise the lower slopes.  Two initialisations compared.
# ---------------------------------------------------------------------------
def alpha_crown(model, x, eps, c_vec, init="standard", steps=20, lr=0.1,
                warm=None, return_alpha=False, tol=1e-4):
    pre, _ = ibp_preacts(model, x, eps)
    (l1, u1), (l2, u2), _ = pre

    if init == "standard":
        # local heuristic: alpha = 1 if u > |l| else 0
        a1 = (u1 > l1.abs()).float().clone()
        a2 = (u2 > l2.abs()).float().clone()
    elif init == "parallel":
        # alpha set to the UPPER relaxation slope u/(u-l): lower and upper
        # relaxation lines become parallel, minimising the relaxation AREA.
        d1 = torch.clamp(u1 - l1, min=1e-9)
        d2 = torch.clamp(u2 - l2, min=1e-9)
        a1 = torch.clamp(u1 / d1, 0, 1).clone()
        a2 = torch.clamp(u2 / d2, 0, 1).clone()
    else:
        # ---- sensitivity-weighted initialisation (hypothesis under test) ----
        # Lambda (backward coefficients) is already produced by one CROWN pass.
        # Neurons with |Lambda| small barely affect the bound -> start neutral
        # at 0.5. Neurons with large |Lambda| start at the slope that is locally
        # best for their sign, since they dominate the bound.
        with torch.no_grad():
            _, s1, s2 = crown_lower_v2(model, x, eps, c_vec, alphas=None)

            def init_from(sens, l, u):
                local = (u > l.abs()).float()
                w = sens.abs()
                w = w / (w.max() + 1e-9)        # normalised sensitivity in [0,1]
                return torch.clamp(0.5 + w * (local - 0.5) * 2.0, 0.0, 1.0)
            a1 = init_from(s1, l1, u1)
            a2 = init_from(s2, l2, u2)

    if warm is not None:
        # WARM START: reuse alphas converged at a nearby epsilon
        a1, a2 = warm[0].detach().clone(), warm[1].detach().clone()

    a1 = a1.clone().requires_grad_(True)
    a2 = a2.clone().requires_grad_(True)
    opt = torch.optim.Adam([a1, a2], lr=lr)

    best = -1e9
    trace = []
    used = 0
    prev = None
    for _ in range(steps):
        opt.zero_grad()
        lb, _, _ = crown_lower_v2(model, x, eps, c_vec, alphas=(a1, a2))
        (-lb).backward()
        opt.step()
        with torch.no_grad():
            a1.clamp_(0, 1)
            a2.clamp_(0, 1)
        v = float(lb.detach())
        trace.append(v)
        best = max(best, v)
        used += 1
        if prev is not None and abs(v - prev) < tol:
            break                      # converged -- stop early
        prev = v
    if return_alpha:
        return best, trace, (a1.detach(), a2.detach()), used
    return best, trace


# ---------------------------------------------------------------------------
# Verification driver
# ---------------------------------------------------------------------------
def margin_vector(true_class, other, n=10):
    c = torch.zeros(n)
    c[true_class] = 1.0
    c[other] = -1.0
    return c


def verify_point(model, x, y, eps, method, steps=20):
    """Verified iff the lower bound of (true - other) > 0 for EVERY other class."""
    worst = 1e9
    for o in range(10):
        if o == int(y):
            continue
        c = margin_vector(int(y), o)
        if method == "IBP":
            lb = float(ibp_lower(model, x, eps, c))
        elif method == "CROWN":
            lb = float(crown_lower_v2(model, x, eps, c, alphas=None)[0])
        elif method == "CROWN-tight":
            lb = float(crown_lower_v2(model, x, eps, c, alphas=None, tight=True)[0])
        elif method == "aCROWN-std":
            lb, _ = alpha_crown(model, x, eps, c, init="standard", steps=steps)
        elif method == "aCROWN-sens":
            lb, _ = alpha_crown(model, x, eps, c, init="sensitivity", steps=steps)
        else:
            raise ValueError(method)
        worst = min(worst, lb)
        if worst <= 0:
            break
    return worst > 0, worst


def certified_radius(model, x, y, steps=20, iters=12, warm_start=False):
    """
    Binary-search the certified radius with alpha-CROWN.

    Each probe re-optimises alpha from scratch unless warm_start=True, in which
    case the alphas converged at the previous epsilon seed the next probe.
    Returns (radius, total optimiser steps consumed).
    """
    others = [o for o in range(10) if o != int(y)]
    lo_e, hi_e = 0.0, 0.6
    total_steps = 0
    cache = {o: None for o in others}

    for _ in range(iters):
        mid = (lo_e + hi_e) / 2
        ok = True
        for o in others:
            c = margin_vector(int(y), o)
            lb, _, a, used = alpha_crown(model, x, mid, c, init="standard",
                                         steps=steps,
                                         warm=cache[o] if warm_start else None,
                                         return_alpha=True)
            total_steps += used
            if warm_start:
                cache[o] = a
            if lb <= 0:
                ok = False
                break
        if ok:
            lo_e = mid
        else:
            hi_e = mid
    return lo_e, total_steps


def main():
    print("=" * 78)
    print("Sensitivity-Weighted Alpha Init for Neural Network Verification")
    print("=" * 78)

    print("\n[1/4] Training small MLP on sklearn digits (8x8, no download) ...")
    model, Xte, yte, acc = train_model()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"      test accuracy: {acc:.4f}   architecture 64-32-32-10")

    N = 60
    Xs, ys = Xte[:N], yte[:N]
    with torch.no_grad():
        correct = (model(Xs).argmax(1) == ys)
    print(f"      verifying the {int(correct.sum())} correctly-classified points of {N}")

    methods = ["IBP", "CROWN", "CROWN-tight", "aCROWN-std", "aCROWN-sens"]
    eps_list = [0.02, 0.06, 0.10, 0.14, 0.18, 0.22]

    print("\n[2/4] Verified accuracy vs epsilon ...")
    print("      (fraction of points PROVED robust -- higher is tighter)")
    header = "      {:>8}".format("eps") + "".join("{:>14}".format(m) for m in methods)
    print(header)

    results = {m: [] for m in methods}
    for eps in eps_list:
        row = "      {:>8.3f}".format(eps)
        for m in methods:
            ok = 0
            tot = 0
            for i in range(N):
                if not bool(correct[i]):
                    continue
                tot += 1
                v, _ = verify_point(model, Xs[i], ys[i], eps, m, steps=14)
                ok += int(v)
            frac = ok / max(tot, 1)
            results[m].append(frac)
            row += "{:>14.4f}".format(frac)
        print(row)

    print("\n[3/4] Convergence: does the new init reach a good bound sooner? ...")
    conv_std, conv_sens, conv_par = [], [], []
    n_probe = 0
    probe_eps_used = []
    for i in range(N):
        if not bool(correct[i]) or n_probe >= 12:
            continue
        o = int((int(ys[i]) + 1) % 10)
        c = margin_vector(int(ys[i]), o)
        # binary-search the eps where plain CROWN sits at the decision boundary
        lo_e, hi_e = 0.0, 1.0
        for _ in range(14):
            mid = (lo_e + hi_e) / 2
            if float(crown_lower_v2(model, Xs[i], mid, c, alphas=None)[0]) > 0:
                lo_e = mid
            else:
                hi_e = mid
        pe = lo_e
        if pe <= 1e-4:
            continue
        n_probe += 1
        probe_eps_used.append(pe)
        _, t_std = alpha_crown(model, Xs[i], pe, c, init="standard", steps=25, tol=-1.0)
        _, t_sen = alpha_crown(model, Xs[i], pe, c, init="sensitivity", steps=25, tol=-1.0)
        _, t_par = alpha_crown(model, Xs[i], pe, c, init="parallel", steps=25, tol=-1.0)
        conv_std.append(t_std)
        conv_sens.append(t_sen)
        conv_par.append(t_par)
    probe_eps = float(np.mean(probe_eps_used))
    print("      mean critical eps = {:.4f}".format(probe_eps))
    conv_std = np.array(conv_std).mean(0)
    conv_sens = np.array(conv_sens).mean(0)
    conv_par = np.array(conv_par).mean(0)
    print("      step :  " + "".join("{:>9d}".format(s) for s in [0, 4, 9, 14, 19, 24]))
    print("      std  :  " + "".join("{:>9.4f}".format(conv_std[s]) for s in [0, 4, 9, 14, 19, 24]))
    print("      sens :  " + "".join("{:>9.4f}".format(conv_sens[s]) for s in [0, 4, 9, 14, 19, 24]))
    print("      para :  " + "".join("{:>9.4f}".format(conv_par[s]) for s in [0, 4, 9, 14, 19, 24]))
    print("      (higher = tighter certified bound at that optimisation step)")

    print("")
    print("[3b] Warm-starting alpha across the certified-radius search ...")
    cold_r, cold_s, warm_r, warm_s = [], [], [], []
    n_ws = 0
    for i in range(N):
        if not bool(correct[i]) or n_ws >= 10:
            continue
        n_ws += 1
        r1, s1 = certified_radius(model, Xs[i], ys[i], warm_start=False)
        r2, s2 = certified_radius(model, Xs[i], ys[i], warm_start=True)
        cold_r.append(r1); cold_s.append(s1)
        warm_r.append(r2); warm_s.append(s2)
    cr, ws_ = float(np.mean(cold_r)), float(np.mean(warm_r))
    cs, wss = float(np.mean(cold_s)), float(np.mean(warm_s))
    ci = lambda v: float(1.96 * np.std(v, ddof=1) / np.sqrt(max(len(v), 1)))
    radius_ci, steps_ci = ci(warm_r), ci(warm_s)
    print("      mean certified radius : cold {:.5f}   warm {:.5f}".format(cr, ws_))
    print("      mean optimiser steps  : cold {:.1f}       warm {:.1f}".format(cs, wss))
    print("      step reduction        : {:.1f}%".format(100 * (1 - wss / max(cs, 1e-9))))
    print("      95% CI  radius {:.5f}  steps {:.1f}  (n={})".format(
        radius_ci, steps_ci, len(warm_r)))
    print("      radius difference     : {:.2e}".format(abs(cr - ws_)))
    print("")
    print("\n[4/4] Writing results and figures ...")
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({
            "test_accuracy": acc,
            "eps_list": eps_list,
            "verified_accuracy": results,
            "convergence_standard_init": conv_std.tolist(),
            "convergence_sensitivity_init": conv_sens.tolist(),
            "convergence_parallel_init": conv_par.tolist(),
            "warm_start": {"radius_cold": cr, "radius_warm": ws_, "steps_cold": cs, "steps_warm": wss,
                           "radius_ci": radius_ci, "steps_ci": steps_ci},
            
        }, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in methods:
        ax[0].plot(eps_list, results[m], marker="o", label=m)
    ax[0].set_xlabel("perturbation radius epsilon (L-inf)")
    ax[0].set_ylabel("verified accuracy")
    ax[0].set_title("Certified robustness by method")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot(conv_std, label="standard init")
    ax[1].plot(conv_sens, label="sensitivity init")
    ax[1].plot(conv_par, label="parallel init")
    ax[1].set_xlabel("alpha optimisation step")
    ax[1].set_ylabel("certified lower bound")
    ax[1].set_title(f"Convergence of alpha-CROWN (eps={probe_eps})")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_verification.png"), dpi=140)

    print("\nDone. Wrote results.json and figure_verification.png")


if __name__ == "__main__":
    main()
