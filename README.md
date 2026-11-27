# Does a Robustness Certificate Survive Deployment?

*Quantisation, pruning, and the limits of accuracy monitoring.*

A robustness certificate is proved about one specific set of weights. Deployment
then quantises, prunes and fuses those weights, and nobody re-verifies. This
measures what the certificates do when that happens, using a CROWN verifier
written from scratch.

![Architecture diagram](architecture.png)

## The question

Verification produces a guarantee attached to a weight matrix. The model that
ships is not that weight matrix. Accuracy is checked after compression, as a
matter of routine, and accuracy barely moves, so the compression is declared
safe. The certificate is not checked at all.

The question is whether accuracy monitoring is a usable proxy for certificate
survival. It is not, and the way it fails is specific.

## What it found

**482 of 500** test points certify at their own radius, mean radius **0.0625**.
Then the routine transforms are applied and everything is re-verified:

| transform | accuracy | **certificates lost** | bootstrap 95% CI | PGD-attackable |
|---|---|---|---|---|
| quantise 8-bit | 0.9630 | 0.017 | [0.006, 0.029] | 0 |
| quantise 6-bit | 0.9648 | 0.272 | [0.234, 0.313] | 0 |
| quantise 4-bit | **0.9611** | **0.496** | [0.452, 0.548] | **0** |
| prune 10% | 0.9611 | 0.207 | [0.174, 0.247] | **1** |
| prune 25% | 0.9648 | 0.492 | [0.446, 0.541] | **3** |
| prune 40% | 0.9370 | **0.662** | [0.620, 0.703] | **6** |

**Accuracy holds while certificates vanish.** Four-bit quantisation costs 0.002
accuracy and half the certificates.

**The sharper finding is the asymmetry.** Across all three quantisation levels,
**zero** decertified points are adversarially attackable, so the loss is
genuinely conservative: the verifier can no longer prove the point is safe, and
the point is still safe. **Pruning produces ten attackable points** at the same
accuracy. Those are points that were certified before the transform and are
broken after it, under an accuracy check reading 0.9611 that notices nothing.

The practical reading is that quantisation and pruning are not interchangeable
compression choices once a certificate is involved, and that the usual
post-compression accuracy check cannot tell them apart.

![Certificate survival under deployment transforms](figure_certsurvival.png)

## What the sample size was hiding

Two conclusions reversed when the sample grew from 40 points to 500.

| claim at N = 40 | at N = 500 |
|---|---|
| 8-bit quantisation is lossless: 0.000, CI [0, 0] | **0.017 [0.006, 0.029]**, excludes zero |
| certificate loss is purely conservative, 0 attackable | **10 attackable under pruning** |
| 4-bit loss is 51% | **0.496 [0.452, 0.548]**, held |

A zero that was never measured, only unobserved: at 40 points a 1.7% failure rate
reads as exactly 0.000 with a confidence interval of [0.000, 0.000].

## Scope

| | |
|---|---|
| **model** | one MLP, 64-32-32-10, on 8×8 `load_digits` |
| **verifier** | CROWN written from scratch, no verification library |
| **sample** | 500 points, an earlier 40 was too few |
| **attack** | PGD only, so ten attackable points is a **lower bound** |
| **shows** | certificates are lost at deployment, and quantisation loses them conservatively while pruning does not |
| **does not show** | CNNs or production-scale networks, or the full attack surface |

## Honest positioning

The from-scratch CROWN implementation is the artifact worth showing here, because
writing the backward relaxation by hand demonstrates the mechanism rather than
familiarity with an API. It reproduces the two findings the field rests on,
CROWN ≫ IBP and α-CROWN > CROWN, on an independent implementation. A 41% saving
in optimisation steps from warm-starting α is also measured, but warm-starting is
very likely already inside production verifiers, so that number is a measurement
on this implementation and not a claimed improvement on anyone's tool.

## Running it

```bash
pip install -r requirements.txt
python experiment.py                  # CROWN vs IBP, alpha-CROWN, warm-starting
python experiment_certsurvival.py     # certificate survival under deployment
```

| script | runtime | outputs |
|---|---|---|
| `experiment.py` | ~2 min | `results.json`, `figure_verification.png` |
| `experiment_certsurvival.py` | **~45 min** | `results_certsurvival.json`, `figure_certsurvival.png` |

CPU only, no download.

## Full write-up

The complete report, with the verifier's derivation, the full transform sweep and
the sample-size analysis, is in **[report.pdf](report.pdf)**. The architecture
diagram is also available as [architecture.pdf](architecture.pdf). The report’s closing section states the limitations of every result in full.
