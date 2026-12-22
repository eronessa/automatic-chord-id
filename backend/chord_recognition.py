"""
Chord Recognition from Audio Using Chroma Vectors and Orthogonal Projection
onto Chord Subspaces  (IF2123 Aljabar Linier dan Geometri)

Everything that is linear algebra (Gram-Schmidt/QR, projection, SVD subspace
learning, circulant shift) is written in plain NumPy. librosa is used only to
compute the chroma vectors.

Usage
-----
  python chord_recognition.py --toy                 # reproduce the paper's toy example
  python chord_recognition.py                       # full experiment + figures + CSV
  python chord_recognition.py --quick               # smaller/faster experiment
  python chord_recognition.py --predict song.wav    # label chords of your own audio
                                [--method B --k 3]

Requirements: numpy, scipy (not required), matplotlib, librosa
"""
import argparse
import csv
import os

import numpy as np

# constants
SR = 22050          # sample rate
N_FFT = 4096        # STFT window
HOP = 2048          # hop length (~93 ms per frame)
CHORD_DUR = 2.0     # seconds per chord in synthetic data
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
N_CLASSES = 24      # classes 0-11 = major (root = index), 12-23 = minor

# Overtone offsets (in semitones above the fundamental's pitch class) for harmonics h = 1..8
# Harmonic 3 -> +7 (fifth), 5 -> +4 (major third), 7 -> +10 (approx. minor seventh).
HARMONIC_OFFSETS = (0, 0, 7, 0, 4, 7, 10, 0)
ALPHAS = (0.0, 0.5, 0.8, 1.0)   # overtone strengths for Method A

# Synthetic "instruments": amplitude of harmonic h = decay**(h-1); tau = pluck decay
TIMBRES = {
    "piano":  dict(decay=0.55, tau=1.2),
    "organ":  dict(decay=0.85, tau=None),
    "guitar": dict(decay=0.70, tau=0.8),
}
TRAIN_TIMBRES = ("piano", "organ")   # "guitar" is kept unseen for testing


def chord_name(c):
    return NOTE_NAMES[c % 12] + ("" if c < 12 else "m")


def chord_pcs(c):
    root = c % 12
    third = 4 if c < 12 else 3
    return [root, (root + third) % 12, (root + 7) % 12]


# audio synthesis
def synth_chord(c, timbre, rng, dur=CHORD_DUR, noise=0.05):
    t = np.arange(int(SR * dur)) / SR
    y = np.zeros_like(t)
    p = TIMBRES[timbre]
    for pc in chord_pcs(c):
        octave = rng.integers(3, 6)                 # random voicing (octaves 3-5)
        midi = 12 * (octave + 1) + pc
        f0 = 440.0 * 2 ** ((midi - 69) / 12)
        f0 *= 2 ** (rng.normal(0, 5) / 1200)        # slight detune (cents)
        for h in range(1, 9):
            f = f0 * h
            if f >= SR / 2:
                break
            y += p["decay"] ** (h - 1) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    if p["tau"]:
        y *= np.exp(-t / p["tau"])
    fade = int(0.01 * SR)
    y[:fade] *= np.linspace(0, 1, fade)
    y[-fade:] *= np.linspace(1, 0, fade)
    y /= np.max(np.abs(y)) + 1e-12
    y += rng.normal(0, noise, size=y.shape)
    return y


# chroma
def chroma_frames(y):
    """Return (n_frames, 12) unit-length chroma vectors."""
    import librosa
    C = librosa.feature.chroma_stft(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, tuning=0.0, norm=None)
    X = C.T.astype(float)
    return normalize_rows(X)


def normalize_rows(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def frame_labels(n_frames, chord_seq):
    """Ground-truth chord per frame (frame center time -> chord index)."""
    times = np.arange(n_frames) * HOP / SR
    idx = np.minimum((times // CHORD_DUR).astype(int), len(chord_seq) - 1)
    return np.array(chord_seq)[idx]


# itung alin
def gram_schmidt(vectors, tol=1e-8):
    """Classical Gram-Schmidt with re-orthogonalization. Input: list of 1-D arrays.
    Returns B (n x r) with orthonormal columns; dependent vectors are dropped."""
    Q = []
    for a in vectors:
        u = a.astype(float).copy()
        for _ in range(2):                      # twice is enough for stability
            for q in Q:
                u -= (q @ u) * q
        nrm = np.linalg.norm(u)
        if nrm > tol * max(1.0, np.linalg.norm(a)):
            Q.append(u / nrm)
    return np.stack(Q, axis=1)


def projection_matrix(B):
    """P = B (B^T B)^-1 B^T, Eq. (2). For orthonormal B this equals B B^T."""
    return B @ np.linalg.inv(B.T @ B) @ B.T


def residual_sq(X, B):
    """||x - P x||^2 for every row of X, via Eq. (3): ||x||^2 - ||B^T x||^2."""
    return np.sum(X ** 2, axis=1) - np.sum((X @ B) ** 2, axis=1)


def harmonic_template(pcs, alpha):
    """Eq. (6): chord template with overtone strength alpha."""
    t = np.zeros(12)
    for pc in pcs:
        for h, off in enumerate(HARMONIC_OFFSETS, start=1):
            t[(pc + off) % 12] += alpha ** (h - 1)   # note: 0.0 ** 0 == 1
    return t


def build_A(k):
    """Method A: hand-built subspaces for C major and C minor (root = C)."""
    bases = []
    for c in (0, 12):                                  # C major, C minor
        vecs = [harmonic_template(chord_pcs(c), a) for a in ALPHAS[:k]]
        bases.append(gram_schmidt(vecs))
    return bases                                       # [B_major, B_minor]


def learn_B(frames_by_class, k):
    """Method B: SVD subspace per quality. Every training frame is rotated back to
    root C (circulant shift) before pooling. Returns bases and singular values."""
    bases, svals = [], []
    for q in (0, 1):
        cols = []
        for c, X in frames_by_class.items():
            if c // 12 == q:
                cols.append(np.roll(X, -(c % 12), axis=1))   # shift root -> C
        M = np.vstack(cols).T                                # 12 x N
        U, S, _ = np.linalg.svd(M, full_matrices=False)
        bases.append(U[:, :k])
        svals.append(S)
    return bases, svals


def expand_to_24(base_pair):
    """Eq. (7): rotate the C-major / C-minor bases to all 12 roots."""
    out = []
    for q in (0, 1):
        for r in range(12):
            out.append(np.roll(base_pair[q], r, axis=0))     # S^r B
    return out


def residual_matrix(X, bases24):
    return np.stack([residual_sq(X, B) for B in bases24], axis=1)   # (n, 24)


def predict_projection(X, bases24):
    return np.argmin(residual_matrix(X, bases24), axis=1)


def cosine_templates():
    T = np.zeros((N_CLASSES, 12))
    for c in range(N_CLASSES):
        T[c, chord_pcs(c)] = 1.0
    return T / np.linalg.norm(T, axis=1, keepdims=True)


def predict_cosine(X):
    return np.argmax(X @ cosine_templates().T, axis=1)


def majority_filter(lbl, w):
    """Temporal smoothing: sliding-window majority vote over frame labels."""
    if w <= 1:
        return lbl.copy()
    h = w // 2
    out = np.empty_like(lbl)
    for i in range(len(lbl)):
        seg = lbl[max(0, i - h): i + h + 1]
        out[i] = np.bincount(seg, minlength=N_CLASSES).argmax()
    return out


#data sets
def make_training(rng, voicings, noise):
    by_class = {c: [] for c in range(N_CLASSES)}
    for timbre in TRAIN_TIMBRES:
        for c in range(N_CLASSES):
            for _ in range(voicings):
                by_class[c].append(chroma_frames(synth_chord(c, timbre, rng, noise=noise)))
    return {c: np.vstack(v) for c, v in by_class.items()}


def make_test(rng, clips, n_chords, noise):
    data = {}
    for timbre in TIMBRES:
        items = []
        for _ in range(clips):
            seq = list(rng.integers(0, N_CLASSES, size=n_chords))
            for i in range(1, len(seq)):                 # avoid repeated neighbours
                while seq[i] == seq[i - 1]:
                    seq[i] = rng.integers(0, N_CLASSES)
            y = np.concatenate([synth_chord(c, timbre, rng, noise=noise) for c in seq])
            X = chroma_frames(y)
            items.append((X, frame_labels(len(X), seq)))
        data[timbre] = items
    return data


# eval
def evaluate(predict_fn, test, w):
    """Returns {timbre: (raw_acc, smoothed_acc)} + 'all', plus pooled y_true/y_pred."""
    res, all_raw, all_smo = {}, [], []
    yt_all, yp_all, per_timbre = [], [], {}
    for timbre, items in test.items():
        raw, smo = [], []
        for X, y in items:
            p = predict_fn(X)
            raw.append(p == y)
            smo.append(majority_filter(p, w) == y)
            yt_all.append(y)
            yp_all.append(majority_filter(p, w))
        raw, smo = np.concatenate(raw), np.concatenate(smo)
        res[timbre] = (raw.mean(), smo.mean())
        all_raw.append(raw)
        all_smo.append(smo)
    res["all"] = (np.concatenate(all_raw).mean(), np.concatenate(all_smo).mean())
    return res, np.concatenate(yt_all), np.concatenate(yp_all)


def confusion(yt, yp):
    M = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    np.add.at(M, (yt, yp), 1)
    return M


# figures buat paper
def make_figures(out, test, results, ks, best, svals, bases_best, w):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fig 1+2: chromagram and residuals on one test clip (piano)
    X, y = test["piano"][0]
    t = np.arange(len(X)) * HOP / SR
    R = residual_matrix(X, bases_best)
    pred = majority_filter(np.argmin(R, axis=1), w)

    fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    ax[0].imshow(X.T, aspect="auto", origin="lower", cmap="magma",
                 extent=[t[0], t[-1] + HOP / SR, -0.5, 11.5])
    ax[0].set_yticks(range(12)); ax[0].set_yticklabels(NOTE_NAMES)
    ax[0].set_ylabel("pitch class"); ax[0].set_title("Chromagram (unit-normalized frames)")
    im = ax[1].imshow(R.T, aspect="auto", origin="lower", cmap="viridis_r",
                      extent=[t[0], t[-1] + HOP / SR, -0.5, 23.5])
    ax[1].set_yticks(range(24)); ax[1].set_yticklabels([chord_name(c) for c in range(24)], fontsize=6)
    ax[1].plot(t, y, "w.", ms=3, label="true chord")
    ax[1].plot(t, pred, "r.", ms=2, label="predicted (smoothed)")
    ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("chord class")
    ax[1].set_title("Projection residual $\\|x - Px\\|^2$ per chord (darker = smaller)")
    ax[1].legend(loc="upper right", fontsize=7)
    fig.colorbar(im, ax=ax, label="residual", pad=0.01)
    fig.savefig(os.path.join(out, "fig1_chromagram_residual.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: accuracy vs k
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    base = results[("cosine", 1)]["all"][1]
    ax.axhline(base, color="gray", ls="--", label="cosine baseline")
    for m, col, name in (("A", "tab:blue", "A: hand-built"), ("B", "tab:red", "B: SVD-learned")):
        ax.plot(ks, [results[(m, k)]["all"][1] for k in ks], "o-", color=col, label=name + " (all)")
        ax.plot(ks, [results[(m, k)]["guitar"][1] for k in ks], "s:", color=col, alpha=0.6,
                label=name + " (unseen guitar)")
    ax.set_xticks(ks); ax.set_xlabel("subspace dimension $k$")
    ax.set_ylabel("frame accuracy (smoothed)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.savefig(os.path.join(out, "fig3_accuracy_vs_k.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: confusion matrix of best config
    yt, yp = best["yt"], best["yp"]
    M = confusion(yt, yp)
    fig, ax = plt.subplots(figsize=(7, 6.2))
    ax.imshow(M / np.maximum(M.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(24)); ax.set_yticks(range(24))
    ax.set_xticklabels([chord_name(c) for c in range(24)], rotation=90, fontsize=6)
    ax.set_yticklabels([chord_name(c) for c in range(24)], fontsize=6)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix: method {best['m']}, k={best['k']} (row-normalized)")
    fig.savefig(os.path.join(out, "fig4_confusion_matrix.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: singular values of learned subspaces
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(range(1, 13), svals[0], "o-", label="major (rooted at C)")
    ax.plot(range(1, 13), svals[1], "s-", label="minor (rooted at C)")
    ax.set_yscale("log"); ax.set_xlabel("index $i$"); ax.set_ylabel("$\\sigma_i$")
    ax.set_title("Singular values of pooled training chroma"); ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(os.path.join(out, "fig5_singular_values.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# modes
def toy_example():
    x = np.zeros(12)
    x[0], x[4], x[7], x[9] = 0.55, 0.45, 0.50, 0.30      # C, E, G, A
    print(f"||x|| = {np.linalg.norm(x):.4f}")
    xn = x / np.linalg.norm(x)
    T = cosine_templates()
    print(f"{'class':8s} {'x.t (raw)':>10s} {'cosine':>8s} {'residual':>9s}")
    for c in (0, 21, 5):                                  # C, Am, F
        t = T[c]
        print(f"{chord_name(c):8s} {x @ t:10.3f} {xn @ t:8.3f} {1 - (xn @ t) ** 2:9.3f}")


def run_experiment(args):
    out = args.out
    os.makedirs(out, exist_ok=True)
    rng_train = np.random.default_rng(args.seed)
    rng_test = np.random.default_rng(args.seed + 1000)
    voicings, clips, n_chords = (2, 4, 6) if args.quick else (6, 10, 8)

    print("Synthesizing training data ...")
    train = make_training(rng_train, voicings, args.noise)
    print("Synthesizing test data ...")
    test = make_test(rng_test, clips, n_chords, args.noise)
    n_test = sum(len(X) for items in test.values() for X, _ in items)
    print(f"  train frames: {sum(len(v) for v in train.values())},  test frames: {n_test}")

    ks = [1, 2, 3, 4]
    results, preds = {}, {}

    results[("cosine", 1)], yt, yp = evaluate(predict_cosine, test, args.window)
    preds[("cosine", 1)] = (yt, yp)

    svals = None
    for k in ks:
        bA = expand_to_24(build_A(k))
        results[("A", k)], yt, yp = evaluate(lambda X: predict_projection(X, bA), test, args.window)
        preds[("A", k)] = (yt, yp)
        pair, sv = learn_B(train, k)
        svals = sv
        bB = expand_to_24(pair)
        results[("B", k)], yt, yp = evaluate(lambda X: predict_projection(X, bB), test, args.window)
        preds[("B", k)] = (yt, yp)

    # sanity check: A with k=1 must equal the cosine baseline (Eq. 3 with k=1)
    b1 = expand_to_24(build_A(1))
    agree = np.mean(np.concatenate([predict_projection(X, b1) == predict_cosine(X)
                                    for items in test.values() for X, _ in items]))
    print(f"Check: Method A (k=1) agrees with cosine baseline on {100 * agree:.2f}% of frames")

    # table
    print(f"\nFrame accuracy (%), smoothed with majority filter w={args.window}  [raw in brackets]")
    print(f"{'method':14s}{'piano':>14s}{'organ':>14s}{'guitar(unseen)':>16s}{'ALL':>14s}")
    rows = []
    order = [("cosine", 1)] + [(m, k) for m in ("A", "B") for k in ks]
    for key in order:
        r = results[key]
        label = "baseline" if key[0] == "cosine" else f"{key[0]} (k={key[1]})"
        cells = [f"{100 * r[g][1]:6.1f} [{100 * r[g][0]:5.1f}]" for g in ("piano", "organ", "guitar", "all")]
        print(f"{label:14s}" + "".join(f"{c:>14s}" if i < 2 else f"{c:>16s}" if i == 2 else f"{c:>14s}"
                                      for i, c in enumerate(cells)))
        rows.append([label] + [f"{100 * r[g][i]:.2f}" for g in ("piano", "organ", "guitar", "all")
                               for i in (0, 1)])
    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "piano_raw", "piano_smooth", "organ_raw", "organ_smooth",
                     "guitar_raw", "guitar_smooth", "all_raw", "all_smooth"])
        wr.writerows(rows)

    # best projection model (by smoothed accuracy on all test data)
    best_key = max([(m, k) for m in ("A", "B") for k in ks], key=lambda key: results[key]["all"][1])
    print(f"\nBest projection model: method {best_key[0]}, k={best_key[1]}")
    m, k = best_key
    bases_best = expand_to_24(build_A(k) if m == "A" else learn_B(train, k)[0])
    yt, yp = preds[best_key]
    M = confusion(yt, yp)
    np.savetxt(os.path.join(out, "confusion_matrix.csv"), M, fmt="%d", delimiter=",")
    off = [(M[i, j], i, j) for i in range(24) for j in range(24) if i != j]
    print("Most frequent confusions (true -> predicted):")
    for cnt, i, j in sorted(off, reverse=True)[:6]:
        print(f"  {chord_name(i):4s} -> {chord_name(j):4s}: {cnt}")

    make_figures(out, test, results, ks, dict(m=m, k=k, yt=yt, yp=yp), svals, bases_best, args.window)
    print(f"\nSaved results.csv, confusion_matrix.csv and figures to: {out}")


def predict_file(args):
    import librosa
    y, _ = librosa.load(args.predict, sr=SR, mono=True)
    X = chroma_frames(y)
    rng = np.random.default_rng(args.seed)
    if args.method == "A":
        bases = expand_to_24(build_A(args.k))
    else:
        train = make_training(rng, 6, args.noise)
        bases = expand_to_24(learn_B(train, args.k)[0])
    pred = majority_filter(predict_projection(X, bases), args.window)
    print(f"Chords for {args.predict} (method {args.method}, k={args.k}):")
    start = 0
    for i in range(1, len(pred) + 1):
        if i == len(pred) or pred[i] != pred[start]:
            print(f"  {start * HOP / SR:7.2f}s - {i * HOP / SR:7.2f}s : {chord_name(pred[start])}")
            start = i


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toy", action="store_true", help="print the toy example from the paper")
    ap.add_argument("--quick", action="store_true", help="smaller dataset for a fast run")
    ap.add_argument("--predict", metavar="AUDIO", help="label chords in an audio file")
    ap.add_argument("--method", choices=["A", "B"], default="B")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--window", type=int, default=7, help="majority-filter window (frames)")
    ap.add_argument("--noise", type=float, default=0.05, help="white-noise std added to audio")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    if args.toy:
        toy_example()
    elif args.predict:
        predict_file(args)
    else:
        run_experiment(args)


if __name__ == "__main__":
    main()
