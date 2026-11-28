"""Does a robustness certificate survive deployment?

Runs in the browser on the NumPy port in certsurvival_np.py, using the exact
weights the PyTorch training produced (weights.npz). The verifier is pure
arithmetic, so every bound here is the number the published experiment
computed -- checked point by point against PyTorch by
`certsurvival_np.verify_against_torch()`.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import certsurvival_np as cs
import demo_kit

TITLE = "Does a robustness certificate survive deployment?"

INTRO = """A verifier proves a network's prediction cannot be flipped anywhere
inside an ε-ball and issues a certificate. Then the model is quantised or
pruned to fit the device it ships on — *after* the proof was written.

**Certify the network, then compress it.** Watch the accuracy stay put while
the certificates disappear."""

NOTE = """The network is not retrained here: `weights.npz` holds the exact
parameters from the PyTorch run, and the CROWN verifier is pure arithmetic, so
these are the published numbers rather than a re-estimate."""

EXPLAIN = r"""**What the experiment does.** It certifies a batch of test points
with CROWN — proving no other label can overtake the prediction anywhere in the
ε-ball — then applies a deployment transform to the *same* network and
re-certifies the *same* points. Nothing is retrained between the two, so any
certificate that disappears was destroyed by the compression alone.

**The table** is the before/after. Watch the two rows move at different rates:
accuracy is what a deployment team checks, and it barely moves; the certified
count is what the proof was about, and it collapses.

**The PGD row** separates two very different outcomes. A decertified point may
simply have lost its *proof* while remaining robust, or it may now be genuinely
breakable. PGD attacks each decertified point inside the same ε-ball and
reports how many actually broke.

**The left plot** puts both effects on one axis as the transform gets more
aggressive: certificates lost against accuracy dropped. The gap between those
two curves is the whole finding — the regression is invisible to the check that
is actually run.

**The right plot** is the cheap predictor: relative weight change against
certificates lost. If it holds, you can estimate the damage from the weights
alone, without re-running the verifier.

**What to try.** Quantise to 8-bit: almost nothing is lost. Then 4-bit, then
prune 40% — accuracy moves by a hundredth while a third of the certificates go.
Turn ε up and the certified set shrinks to begin with, which makes the
surviving certificates the interesting ones."""

CONTROLS = [
    {"id": "eps", "label": "ε — certified radius", "type": "slider",
     "min": 0.005, "max": 0.12, "step": 0.005, "value": 0.0625},
    {"id": "kind", "label": "Deployment transform", "type": "dropdown",
     "choices": ["quantise", "prune", "none"], "value": "quantise"},
    {"id": "n_points", "label": "Test points to certify", "type": "slider",
     "min": 40, "max": 240, "step": 20, "value": 100},
    {"id": "q_bits", "label": "Quantisation bits", "type": "slider",
     "min": 2, "max": 10, "step": 1, "value": 6},
    {"id": "p_frac", "label": "Fraction pruned", "type": "slider",
     "min": 0.05, "max": 0.6, "step": 0.05, "value": 0.25},
    {"id": "attack", "label": "PGD-attack the decertified points",
     "type": "checkbox", "value": True},
]

ACTIONS = [{"id": "run", "label": "Certify, then compress", "primary": True}]

_D = {}


def data():
    if "X" not in _D:
        X, y = cs.test_set()
        _D["X"], _D["y"] = X, y
        _D["m"] = cs.MLP.load()
    return _D["m"], _D["X"], _D["y"]


def baseline(eps, n):
    """The originally certified points. Cached: the interesting part is what
    the transform does to an already-issued certificate."""
    key = (round(float(eps), 6), int(n))
    if _D.get("bkey") != key:
        m, X, y = data()
        idx = [i for i in range(int(n)) if m.predict(X[i]) == int(y[i])]
        _D["bkey"] = key
        _D["base"] = (idx, [i for i in idx if cs.certified(m, X[i], y[i], eps)])
    return _D["base"]


def transform(m, kind, amount):
    if kind == "quantise":
        return cs.quantise(m, int(amount)), f"quantise to {int(amount)}-bit"
    if kind == "prune":
        return cs.prune(m, float(amount)), f"prune {float(amount):.0%} of weights"
    return m, "no transform"


def run(eps, kind, n_points, q_bits, p_frac, attack):
    plt.close("all")
    m, X, y = data()
    n = int(n_points)
    idx, cert = baseline(eps, n)
    amount = q_bits if kind == "quantise" else p_frac
    m2, label = transform(m, kind, amount)

    acc_before = len(idx) / max(n, 1)
    acc_after = float((m2.predict(X[:n]) == y[:n]).mean())
    delta = cs.weight_delta(m, m2)

    kept, lost, attackable = [], [], 0
    for i in cert:
        if cs.certified(m2, X[i], y[i], eps):
            kept.append(i)
        else:
            lost.append(i)
            if attack and cs.pgd_attack(m2, X[i], y[i], eps):
                attackable += 1

    frac_lost = len(lost) / max(len(cert), 1)
    md = (
        f"**{label}** at ε = {eps:.4f}, over the first {n} test points.\n\n"
        f"| | before | after |\n|---|---|---|\n"
        f"| accuracy | {acc_before:.4f} | {acc_after:.4f} |\n"
        f"| points certified | {len(cert)} | {len(kept)} |\n"
        f"| certificates lost | — | **{len(lost)}** ({frac_lost:.1%}) |\n"
        f"| relative weight change | — | {delta:.4f} |\n\n")
    if attack:
        md += (f"Of the {len(lost)} decertified points, **{attackable}** were "
               f"genuinely broken by PGD inside the same ε-ball; the rest "
               f"merely lost their guarantee.\n\n")
    md += (f"Accuracy moved by {abs(acc_after - acc_before):.4f} while "
           f"{frac_lost:.0%} of the certificates are gone. That is the "
           f"regression no deployment check would catch.")

    if kind == "quantise":
        settings = xs = [8, 6, 4]
        xlabel = "quantisation bits"
    elif kind == "prune":
        settings = xs = [0.1, 0.25, 0.4]
        xlabel = "fraction of weights pruned"
    else:
        settings, xs, xlabel = [], [], ""

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    if settings:
        losts, accs, deltas = [], [], []
        for s in settings:
            mm, _ = transform(m, kind, s)
            k = sum(1 for i in cert if cs.certified(mm, X[i], y[i], eps))
            losts.append(1 - k / max(len(cert), 1))
            accs.append(float((mm.predict(X[:n]) == y[:n]).mean()))
            deltas.append(cs.weight_delta(m, mm))
        ax[0].plot(xs, losts, marker="o", lw=2, label="certificates lost")
        ax[0].plot(xs, [acc_before - a for a in accs], marker="s", lw=2,
                   label="accuracy dropped")
        ax[0].axhline(0, color="k", lw=.8)
        ax[0].set_xlabel(xlabel)
        ax[0].set_ylabel("fraction")
        ax[0].set_ylim(-0.08, max(max(losts), 0.1) * 1.35)
        ax[0].set_title("What the accuracy check misses")
        ax[0].legend(fontsize=8, loc="upper left", framealpha=.95)
        ax[0].grid(alpha=.3)

        ax[1].plot(deltas, losts, marker="o", lw=2)
        ax[1].set_xlabel("relative weight change")
        ax[1].set_ylabel("fraction of certificates lost")
        ax[1].set_title("A cheap predictor of certificate loss")
        ax[1].grid(alpha=.3)
        fig.tight_layout()
        demo_kit.label_points(ax[1], deltas, losts,
                              [f"{s:g}" for s in settings])
    else:
        ax[0].text(.5, .5, "pick a transform", ha="center", va="center")
        ax[0].axis("off")
        ax[1].axis("off")
        fig.tight_layout()
    return md, fig


def call(action, v):
    return run(v["eps"], v["kind"], v["n_points"], v["q_bits"], v["p_frac"],
               v["attack"])
