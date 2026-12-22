"""
Regenerates every figure (and Table IV) used in the paper
Output folder: paper_figs/
  fig1.png       chromagram + projection residuals of one test clip   (sigma = 0.05)
  sv.png         singular values of the learned subspaces             (sigma = 0.05)
  confusion.png  24x24 confusion matrix of the best model             (sigma = 0.5)
  acc_vs_k.png   accuracy vs. subspace dimension k, three noise levels
  + results_noise*.csv and the printed error-type table (Table IV)
"""
import argparse, csv, os, shutil
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import chord_recognition as cr

OUT = "paper_figs"
NOISES = (0.05, 0.5, 1.0)
os.makedirs(OUT, exist_ok=True)


# 1) Run the full experiment once per noise level (each call writes its own figures + CSV)
for n in NOISES:
    args = argparse.Namespace(out=f"{OUT}/run_noise{n}", noise=n, seed=0, window=7, quick=False)
    print(f"\n##### noise sigma = {n}")
    cr.run_experiment(args)
    shutil.copy(f"{OUT}/run_noise{n}/results.csv", f"{OUT}/results_noise{n}.csv")

# 2) Pick the figures that were used in the paper
shutil.copy(f"{OUT}/run_noise0.05/fig1_chromagram_residual.png", f"{OUT}/fig1.png")
shutil.copy(f"{OUT}/run_noise0.05/fig5_singular_values.png", f"{OUT}/sv.png")
shutil.copy(f"{OUT}/run_noise0.5/fig4_confusion_matrix.png", f"{OUT}/confusion.png")

# 3) Accuracy vs. k for the three noise levels (the wide 3-panel figure)
fig, axs = plt.subplots(1, 3, figsize=(10, 3.0))
ks = [1, 2, 3, 4]
for ax, n in zip(axs, NOISES):
    rows = {r["method"]: r for r in csv.DictReader(open(f"{OUT}/results_noise{n}.csv"))}
    ax.axhline(float(rows["baseline"]["all_smooth"]), color="gray", ls="--", label="cosine baseline")
    ax.plot(ks, [float(rows[f"A (k={k})"]["all_smooth"]) for k in ks], "o-", color="tab:blue", label="A: hand-built")
    ax.plot(ks, [float(rows[f"B (k={k})"]["all_smooth"]) for k in ks], "s-", color="tab:red", label="B: SVD-learned")
    ax.set_title(f"noise $\\sigma$ = {n}", fontsize=9)
    ax.set_xticks(ks); ax.set_xlabel("subspace dimension $k$", fontsize=8)
    ax.grid(alpha=.3); ax.tick_params(labelsize=8)
axs[0].set_ylabel("smoothed frame accuracy (%)", fontsize=8)
axs[0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(f"{OUT}/acc_vs_k.png", dpi=220)


# 4) Table IV: what kind of mistakes each model makes
def relation(t, p):
    rt, qt, rp, qp = t % 12, t // 12, p % 12, p // 12
    d = (rp - rt) % 12
    if qt == qp and d == 5: return "fourth up"
    if qt != qp and rt == rp: return "parallel"
    if (qt, qp, d) in ((0, 1, 9), (1, 0, 3)): return "relative"
    return "other"

print("\nTable IV: share of errors by relation (smoothed)")
for noise in (0.05, 0.5):
    train = cr.make_training(np.random.default_rng(0), 6, noise)
    test = cr.make_test(np.random.default_rng(1000), 10, 8, noise)
    models = {"cosine baseline": cr.predict_cosine}
    for m, k in (("A", 2), ("A", 3), ("B", 3)):
        b = cr.expand_to_24(cr.build_A(k) if m == "A" else cr.learn_B(train, k)[0])
        models[f"{m}, k={k}"] = (lambda b: lambda X: cr.predict_projection(X, b))(b)
    for name, fn in models.items():
        C, n_err = Counter(), 0
        for items in test.values():
            for X, y in items:
                p = cr.majority_filter(fn(X), 7)
                wrong = p != y
                n_err += wrong.sum()
                C.update(relation(int(t), int(q)) for t, q in zip(y[wrong], p[wrong]))
        share = {k: round(100 * v / max(n_err, 1)) for k, v in C.items()}
        print(f"  sigma={noise:<4} {name:16s} errors={n_err:5d}  {share}")

print(f"\nDone. Figures are in ./{OUT}/")
