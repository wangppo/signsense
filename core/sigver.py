# -*- coding: utf-8 -*-
"""sigver.py - training and evaluation of the dual-branch online signature verification model (TensorFlow).

  Section 1  Features            raw signature -> 13 features x 256 steps (the time-resampled view)   commands build-svc, build-mobisig
  Section 2  Folds and metrics   reading the feature folders, writer-disjoint folds, equal error rate
  Section 3  Dual-branch model   stroke data, the two branches, training, cross-validation            commands build-strokes, cv-dual, train-dual

Usage (from the repository root):  python core/sigver.py <command> [options]
                                   python core/sigver.py <command> -h          # the options of one command
The model is described in README.md; the section numbers in the comments below refer to it. SigComp2011 and SignEEG are
converted by core/lab/build_online_generic.py. core/sig_dual.py scores signatures with the trained weights in plain NumPy.
"""
import argparse, csv, glob, itertools, json, os, pickle, random, re, sys, time
from multiprocessing import Pool

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from scipy.signal import savgol_filter
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ════════════════════════════════════════════════════════════════════════════
# Section 1  Features: raw signature -> (256, 13)
#   SVC-2004 Task 2 (.TXT), MOBISIG (.csv) and the other datasets all go through feature_from_xyp (README, section 2.2).
#   13 features = [X, Y, P, dX, dY, dP, ddX, ddY, speed, acceleration, cos, sin, curvature]; they are then standardised
#   with the mean and standard deviation of genuine signatures.
# ════════════════════════════════════════════════════════════════════════════
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "Task2")  # default folder of the raw SVC-2004 Task 2 files (--src overrides it)
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_task2_256")
STEPS = 256
USE_KIN = False     # --kin: add 5 kinematic features (8 -> 13)
USE_ARCLEN = False  # --arclen: resample at equal arc length instead of equal time (not used by the final model)
USE_SMOOTH = False  # --smooth: Savitzky-Golay smoothing before differencing (not used by the final model)
SMOOTH_WIN = 7      # smoothing window (odd)
ZERO_PDP = False    # --zero_pdp: set pressure P and dP to zero, as on a device without pressure (not used by the final model)
PRESNORM = False    # --presnorm: standardise the pressure within each signature, so no device-specific pressure scale is needed
GENUINE_MAX = 20    # SVC: S1-S20 of every writer are genuine, S21-S40 are skilled forgeries
N_TRAIN_U, N_VAL_U, N_TEST_U = 32, 4, 4   # the three parts written by build-svc (load_all merges them again)


def resample_param(X, Y, arclen):
    """Source parameter `old` for np.interp (length T, within [0, 1]).
    arclen=False -> uniform over the point index (equal time for a constant sampling rate; the default).
    arclen=True  -> uniform over the cumulative arc length of (X, Y): the sampling no longer depends on the writing speed,
                    but the speed signal is flattened (v becomes almost constant)."""
    T = len(X)
    if not arclen:
        return np.linspace(0.0, 1.0, T)          # float64 (only the source coordinate of np.interp)
    seg = np.sqrt(np.diff(X.astype(np.float64)) ** 2 + np.diff(Y.astype(np.float64)) ** 2)
    if seg.sum() <= 1e-12:                        # degenerate: all points coincide -> fall back to equal time
        return np.linspace(0.0, 1.0, T)
    seg = np.maximum(seg, 1e-9)                   # no zero-length segment, so the parameter is strictly increasing (np.interp needs that)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return s / s[-1]                             # float64 is precise enough to keep it strictly increasing


def read_txt(path):
    """SVC .TXT -> (N, 7): X Y T button azimuth altitude pressure."""
    with open(path) as f:
        lines = f.read().split("\n")
    n = int(lines[0].strip())
    rows = [list(map(float, l.split())) for l in lines[1:1+n] if l.strip()]
    return np.array(rows, dtype=np.float32)   # X Y T button azimuth altitude pressure


def feature(path):
    return feature_from_array(read_txt(path))


def feature_from_array(a):
    """Raw SVC rows (N, 7) -> features: X, Y and pressure (columns 0, 1 and 6) go to feature_from_xyp."""
    return feature_from_xyp(a[:, 0].astype(np.float32), a[:, 1].astype(np.float32), a[:, 6].astype(np.float32))


def feature_from_xyp(X, Y, P):
    """The feature pipeline shared by all datasets: the time-resampled view (README, section 2.2).

    Steps:
      1. Resample X, Y and pressure to STEPS points by linear interpolation (uniform over the point index; over the arc length
         with --arclen). The time column is not used.
      2. Pressure: --zero_pdp sets it to zero, --presnorm standardises it within the signature.
      3. With --smooth, Savitzky-Golay smoothing comes first.
      4. Differences give velocity and acceleration -> 8 features [X, Y, P, dX, dY, dP, ddX, ddY]; --kin adds 5 more -> 13.
    """
    if len(X) < 2:                            # a single point: duplicate it so that the interpolation is defined
        X = np.repeat(X, 2); Y = np.repeat(Y, 2); P = np.repeat(P, 2)
    old = resample_param(X, Y, USE_ARCLEN)    # equal time, or equal arc length
    new = np.linspace(0.0, 1.0, STEPS)
    Xr = np.interp(new, old, X)               # resample to STEPS points (interpolating between the samples)
    Yr = np.interp(new, old, Y)
    Pr = np.interp(new, old, P)
    coords = np.stack([Xr, Yr], axis=1).astype(np.float32)   # (STEPS, 2)
    pres = Pr[:, None].astype(np.float32)                    # (STEPS, 1)
    if ZERO_PDP:                                             # no pressure sensor: P = 0, and therefore dP = 0
        pres = np.zeros_like(pres)
    elif PRESNORM:                                           # pressure standardised within the signature
        pm, ps = float(pres.mean()), float(pres.std())
        pres = ((pres - pm) / (ps + 1e-6)).astype(np.float32)
    if USE_SMOOTH:                                           # remove digitiser jitter before differencing (the order in time is kept)
        coords = savgol_filter(coords, SMOOTH_WIN, 2, axis=0).astype(np.float32)
        if not ZERO_PDP:
            pres = savgol_filter(pres, SMOOTH_WIN, 2, axis=0).astype(np.float32)
    d1 = np.diff(coords, axis=0, prepend=coords[:1])         # dX, dY
    d2 = np.diff(d1, axis=0, prepend=d1[:1])                 # ddX, ddY
    d1p = np.diff(pres, axis=0, prepend=pres[:1])            # dP
    feat = np.concatenate([coords, pres, d1, d1p, d2], axis=1).astype(np.float32)  # [X,Y,P,dX,dY,dP,ddX,ddY]
    return add_kinematic(feat) if USE_KIN else feat


def add_kinematic(feat, eps=1e-6, kappa_clip=10.0):
    """feat = (T, 8) [X, Y, P, dX, dY, dP, ddX, ddY] -> (T, 13), appending [speed v, acceleration a, direction cos, sin, curvature kappa].
    All five are computed from differences of the position."""
    dX, dY = feat[:, 3], feat[:, 4]
    ddX, ddY = feat[:, 6], feat[:, 7]
    v = np.sqrt(dX * dX + dY * dY)
    a = np.sqrt(ddX * ddX + ddY * ddY)
    cosT = dX / (v + eps)
    sinT = dY / (v + eps)
    kappa = np.clip((dX * ddY - dY * ddX) / (v ** 3 + eps), -kappa_clip, kappa_clip)
    extra = np.stack([v, a, cosT, sinT, kappa], axis=1).astype(np.float32)
    return np.concatenate([feat, extra], axis=1).astype(np.float32)


def center_xy(X):
    """Subtract from the standardised X and Y of every signature their mean over time, so that the place where it was written does not matter. X: (N, T, D)."""
    X = X.copy()
    X[:, :, :2] -= X[:, :, :2].mean(axis=1, keepdims=True)
    return X


def list_users(d):
    us = set()
    for n in os.listdir(d):
        m = re.match(r"(U\d+)S\d+\.TXT", n, re.I)
        if m:
            us.add(m.group(1).upper())
    return sorted(us, key=lambda u: int(u[1:]))


def files_for(d, user):
    """Files of one SVC writer -> (genuine S1-S20, forgeries S21-S40), sorted by number."""
    g, fk = [], []
    for n in sorted(os.listdir(d), key=lambda s: int(re.search(r"S(\d+)", s).group(1))):
        m = re.match(rf"{user}S(\d+)\.TXT", n, re.I)
        if not m:
            continue
        (g if int(m.group(1)) <= GENUINE_MAX else fk).append(os.path.join(d, n))
    return g, fk


def collect_svc(users):
    """Returns X_all (forgeries included), y_all_str, X_real, y_real_str."""
    Xa, ya = [], []
    for u in users:
        g, fk = files_for(DATA_DIR, u)
        for p in g:
            Xa.append(feature(p)); ya.append(u)            # genuine: label Uxx
        for p in fk:
            Xa.append(feature(p)); ya.append(f"fake_{u}")  # forgery: label fake_Uxx
    Xa = np.stack(Xa).astype(np.float32)
    ya = np.array(ya, dtype=object)
    real_mask = np.array([not str(l).startswith("fake_") for l in ya])
    return Xa, ya, Xa[real_mask], ya[real_mask]


def feature_from_mobisig_csv(path):
    """One MOBISIG csv (columns X, Y, t, pressure) -> features; points with NaN are dropped, None if no point is left."""
    arr = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    X, Y, P = arr[:, 0], arr[:, 1], arr[:, 3]
    ok = ~(np.isnan(X) | np.isnan(Y) | np.isnan(P))
    if not ok.any():
        return None
    return feature_from_xyp(X[ok], Y[ok], P[ok])


def collect_mobisig(root):
    """MOBISIG: USER<n>/SIGN_GEN_*.csv = genuine -> U<n>; SIGN_FOR_*.csv = forgery -> fake_U<n>."""
    Xa, ya = [], []
    user_dirs = sorted([d for d in os.listdir(root) if re.match(r"USER\d+$", d)],
                       key=lambda d: int(d[4:]))
    for d in user_dirs:
        uid = int(d[4:])
        label = "U%d" % uid
        folder = os.path.join(root, d)
        for p in sorted(glob.glob(os.path.join(folder, "SIGN_GEN_*.csv"))):
            f = feature_from_mobisig_csv(p)
            if f is not None:
                Xa.append(f); ya.append(label)
        for p in sorted(glob.glob(os.path.join(folder, "SIGN_FOR_*.csv"))):
            f = feature_from_mobisig_csv(p)
            if f is not None:
                Xa.append(f); ya.append("fake_" + label)
    return np.stack(Xa).astype(np.float32), np.array(ya, dtype=object)


def feature_args(ap):
    """Feature flags shared by build-svc and build-mobisig."""
    ap.add_argument("--kin", action="store_true", help="add 5 kinematic features (8 -> 13)")
    ap.add_argument("--arclen", action="store_true", help="resample at equal arc length instead of equal time")
    ap.add_argument("--smooth", action="store_true", help="Savitzky-Golay smoothing before differencing")
    ap.add_argument("--smooth_win", type=int, default=SMOOTH_WIN, help="smoothing window (odd)")
    ap.add_argument("--zero_pdp", action="store_true", help="set pressure P and dP to zero, as on a device without pressure")
    ap.add_argument("--presnorm", action="store_true", help="standardise the pressure within each signature")


def apply_feature_args(args):
    global USE_KIN, USE_ARCLEN, USE_SMOOTH, SMOOTH_WIN, ZERO_PDP, PRESNORM
    USE_KIN, USE_ARCLEN, USE_SMOOTH = args.kin, args.arclen, args.smooth
    SMOOTH_WIN, ZERO_PDP, PRESNORM = args.smooth_win, args.zero_pdp, args.presnorm


def build_svc_main(argv):
    """SVC-2004 Task 2 -> feature folder (three parts tr/va/te + scaler.pkl + metadata.json)."""
    global DATA_DIR
    ap = argparse.ArgumentParser(prog="sigver.py build-svc")
    feature_args(ap)
    ap.add_argument("--src", default=DATA_DIR, help="folder with the raw SVC-2004 Task 2 .TXT files")
    ap.add_argument("--out", default=OUTDIR)
    args = ap.parse_args(argv)
    apply_feature_args(args)
    DATA_DIR = args.src
    outdir = args.out
    os.makedirs(outdir, exist_ok=True)
    users = list_users(DATA_DIR)
    rng = random.Random(SEED); rng.shuffle(users)
    trainU = sorted(users[:N_TRAIN_U], key=lambda u: int(u[1:]))
    valU = sorted(users[N_TRAIN_U:N_TRAIN_U+N_VAL_U], key=lambda u: int(u[1:]))
    testU = sorted(users[N_TRAIN_U+N_VAL_U:N_TRAIN_U+N_VAL_U+N_TEST_U], key=lambda u: int(u[1:]))
    print(f"[split] train={trainU}\n        val={valU}\n        test={testU}")

    Xtr_all, ytr_all, Xtr, ytr = collect_svc(trainU)
    Xva_all, yva_all, _, yva = collect_svc(valU)
    Xte_all, yte_all, _, yte = collect_svc(testU)

    # the scaler is fitted on the genuine signatures of the training part only
    scaler = StandardScaler().fit(np.concatenate(Xtr, axis=0))

    def tf_(X):
        return np.stack([scaler.transform(x) for x in X]).astype(np.float32)

    for tag, Xa, ya, yr in (("tr", Xtr_all, ytr_all, ytr),
                            ("va", Xva_all, yva_all, yva),
                            ("te", Xte_all, yte_all, yte)):
        Xa_s = tf_(Xa)
        rmask = np.array([not str(l).startswith("fake_") for l in ya])
        np.save(f"{outdir}/X{tag}.npy", Xa_s[rmask]); np.save(f"{outdir}/y{tag}_str.npy", yr)
        np.save(f"{outdir}/X{tag}_all.npy", Xa_s); np.save(f"{outdir}/y{tag}_all_str.npy", ya)
    with open(f"{outdir}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    meta = {"USE_COLS": ["X", "Y", "Z"], "TARGET_TIMESTEPS": STEPS,
            "RESAMPLE": ("arclen-interp (equal arc length)" if USE_ARCLEN
                         else "linear-interp (point-to-point)"),
            "KIN": USE_KIN, "ARCLEN": USE_ARCLEN,
            "SMOOTH": USE_SMOOTH, "SMOOTH_WIN": SMOOTH_WIN, "ZERO_PDP": ZERO_PDP, "PRESNORM": PRESNORM,
            "SOURCE": "SVC-2004 Task2 (interp-resample, raw X,Y,pressure)",
            "SPLIT": {"trainU": trainU, "valU": valU, "testU": testU}}
    with open(f"{outdir}/metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[done] -> {outdir}  (STEPS={STEPS}, resampled by interpolation)")
    print(f"  train real={len(ytr)} all={len(ytr_all)} | "
          f"val real={len(yva)} | test real={len(yte)}")
    print(f"  scaler mean={np.round(scaler.mean_,1)}")


def build_mobisig_main(argv):
    """MOBISIG (finger signatures on a touch screen, 83 writers) -> feature folder; standardised with MOBISIG's own genuine signatures, saved as
    scaler_mobisig.npz."""
    ap = argparse.ArgumentParser(prog="sigver.py build-mobisig")
    ap.add_argument("--src", required=True, help="MOBISIG root folder (the one that contains USER1, USER2, ...)")
    ap.add_argument("--out", default="data_mobisig_256")
    feature_args(ap)
    args = ap.parse_args(argv)
    apply_feature_args(args)

    Xall, yall = collect_mobisig(args.src)
    real_mask = np.array([not str(l).startswith("fake_") for l in yall])
    Xreal = Xall[real_mask]
    n_users = len({str(l) for l in yall[real_mask]})
    print("MOBISIG: users %d | genuine %d | forgery %d | seq %s" % (
        n_users, int(real_mask.sum()), int((~real_mask).sum()), str(Xall.shape)))

    flat = np.concatenate(Xreal, axis=0)
    mean_ = flat.mean(axis=0).astype(np.float32)
    scale_ = flat.std(axis=0).astype(np.float32)
    scale_[scale_ == 0] = 1.0

    def tf_(X):
        return ((X - mean_) / scale_).astype(np.float32)

    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "scaler_mobisig.npz"), mean_=mean_, scale_=scale_)
    Xall_s = tf_(Xall)
    np.save(os.path.join(args.out, "Xtr_all.npy"), Xall_s)
    np.save(os.path.join(args.out, "ytr_all_str.npy"), yall)
    np.save(os.path.join(args.out, "Xtr.npy"), Xall_s[real_mask])
    np.save(os.path.join(args.out, "ytr_str.npy"), yall[real_mask])
    meta = {"TARGET_TIMESTEPS": STEPS, "SOURCE": "MOBISIG",
            "DIM": int(Xall.shape[2]), "N_USERS": int(n_users)}
    with open(os.path.join(args.out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[done] -> %s  dim=%d  mean=%s" % (args.out, Xall.shape[2], np.round(mean_, 2)))


# ════════════════════════════════════════════════════════════════════════════
# Section 2  Folds and metrics: reading the feature folders, writer-disjoint folds, equal error rate
# ════════════════════════════════════════════════════════════════════════════
def load_all(data_dir):
    """Read a folder written by build-svc (tr/va/te merged) -> X, labels, writer of each row, forgery flags, list of writers."""
    Xs, ys = [], []
    for s in ("tr", "va", "te"):
        Xs.append(np.load(os.path.join(data_dir, f"X{s}_all.npy")))
        ys.append(np.load(os.path.join(data_dir, f"y{s}_all_str.npy"), allow_pickle=True))
    X = np.concatenate(Xs).astype(np.float32, copy=False)
    y = np.concatenate(ys).astype(str)
    base = np.array([s.replace("fake_", "") for s in y])
    is_fake = np.array([s.startswith("fake_") for s in y])
    users = sorted({u for u in base}, key=lambda u: int(u[1:]))
    return X, y, base, is_fake, users


def load_extra(d):
    """Read any other feature folder (Xtr_all / ytr_all_str) -> (X, writer of each row, forgery flags)."""
    X = np.load(os.path.join(d, "Xtr_all.npy")).astype(np.float32, copy=False)
    y = np.load(os.path.join(d, "ytr_all_str.npy"), allow_pickle=True)
    base = np.array([str(l).replace("fake_", "") for l in y])
    is_fake = np.array([str(l).startswith("fake_") for l in y])
    return X, base, is_fake


def make_folds(users, k, seed=SEED):
    """Folds from a fixed seed (independent of the training seed, so the results of different seeds are comparable)."""
    rng = np.random.RandomState(seed)
    order = list(users); rng.shuffle(order)
    return [sorted(order[i::k], key=lambda u: int(u[1:])) for i in range(k)]


def _eer_from_scores(y_pairs, scores):
    fpr, tpr, _ = roc_curve(y_pairs, scores)
    roc_auc = auc(fpr, tpr)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[i] + fnr[i]) / 2
    return eer, roc_auc, fpr, fnr


def _best_threshold_acc(gen, frg):
    cand = np.unique(np.r_[gen, frg])
    best_acc, best_th = 0.0, 0.0
    for th in cand:
        acc = np.r_[gen <= th, frg > th].mean()
        if acc > best_acc:
            best_acc, best_th = acc, float(th)
    return best_th, best_acc


# ════════════════════════════════════════════════════════════════════════════
# Section 3  The dual-branch verifier (README, sections 3 to 6)
#   Alignment branch: aligns the query to every enrolment signature and looks, segment by segment, at where the two differ
#                     and how much larger the difference is than this writer's usual variation.
#   Habit branch:     works out the writer's habit from the 5 enrolment signatures and asks, position by position, whether
#                     the dynamics look like the writer or like someone copying the shape.
#   No DTW at inference. The two branches are trained separately; score = alignment / scale + 0.6 x habit / scale (larger =
#   more likely forged). 0.6 was chosen on the MOBISIG development data only; scale = standard deviation of the genuine
#   scores, taken in cross-validation from the writers of the other folds.
#
#   Names of the tensor axes (every einsum string follows them):
#     m models trained at the same time (one per fold; XLA fuses them into one large computation, much faster than fold by fold)
#     w writers    j signatures (the first 5 = enrolment)    i enrolment signature used as the template
#     t, s time steps (template, query)    c, d channels
# ════════════════════════════════════════════════════════════════════════════
DUAL_SETS = {"svc": "data_task2_256_kin_presnorm", "mob": "data_mobisig_256_kin_presnorm", "nl": "data_sc11nl_256_kin_presnorm_xyc",
             "cn": "data_sc11cn_256_kin_presnorm_xyc", "eeg": "data_signeeg_256_kin_presnorm_xyc"}
DUAL_SCALE = {"align": 2.914, "habit": 5.799}     # branch-score scales of the development set: used when there is a single fold (held-out datasets)
DUAL_WEIGHT = {"align": 1.0, "habit": 0.6}
ENROLL = 5
N_AUG = 4                                         # habit branch: number of slightly perturbed copies kept for every genuine signature


# ---- 3.1 Raw strokes -> inputs of the habit branch ----
def pack_strokes(x, y, p, t, hover, gap):
    """One signature -> (points, 5) = [x, y, pressure, time in ms (from 0), index of the pen-down stroke]; hovering points are dropped, and a pause of more than
    gap ms between two points also counts as a pen lift."""
    k = np.where(~hover)[0]
    if len(k) == 0:
        return np.zeros((0, 5), np.float32)
    run = np.cumsum(np.r_[0, (np.diff(k) > 1) | (np.diff(t[k]) > gap)])
    return np.stack([x[k], y[k], p[k], t[k] - t[k][0], run], 1).astype(np.float32)


def sign_no(path):
    """Signature number in the file name (the n-th signature of this writer): the first two digits in the SigComp test set (24_019.HWR), the last number in the
    other datasets."""
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.match(r"(\d\d)_", stem)
    return int(m.group(1) if m else re.findall(r"\d+", stem)[-1])


def save_strokes(out_dir, rows):
    """rows = [(strokes, duration, signature number)], in the same order as the features of that folder -> <out_dir>/strokes.npz; the pressure is divided by the
    maximum of the whole dataset."""
    strokes, dur, no = zip(*rows)
    A = np.concatenate(strokes)
    A[:, 2] /= A[:, 2].max()
    np.savez(os.path.join(out_dir, "strokes.npz"), A=A, off=np.r_[0, np.cumsum(list(map(len, strokes)))],
             dur=np.array(dur, np.float64), no=np.array(no, np.int32))
    print(f"[done] -> {out_dir}/strokes.npz  {len(rows)} signatures, {len(A)} points")


def build_strokes_main(argv):
    """Raw SVC-2004 Task 2 / MOBISIG files -> strokes.npz next to the features (SigComp and SignEEG: lab/build_online_generic.py --strokes)."""
    ap = argparse.ArgumentParser(prog="sigver.py build-strokes")
    ap.add_argument("--dataset", required=True, choices=("svc", "mob"))
    ap.add_argument("--src", required=True, help="folder with the raw files")
    ap.add_argument("--out", default="", help="feature folder; empty = derived/<name in DUAL_SETS>")
    args = ap.parse_args(argv)
    out, rows = args.out or os.path.join("derived", DUAL_SETS[args.dataset]), []
    if args.dataset == "svc":
        files = {("fake_" if k else "") + u: iter(ps) for u in list_users(args.src) for k, ps in enumerate(files_for(args.src, u))}
        for label in load_all(out)[1]:
            p = next(files[label])
            with open(p) as f:                                        # float64: the time stamps are about 3e7, float32 would lose precision
                a = np.array([l.split() for l in f.read().split("\n")[1:] if l.strip()], np.float64)
            rows.append((pack_strokes(a[:, 0], a[:, 1], a[:, 6], a[:, 2], a[:, 3] == 0, 15), a[-1, 2] - a[0, 2], sign_no(p)))
    else:
        for d in sorted((d for d in os.listdir(args.src) if re.match(r"USER\d+$", d)), key=lambda d: int(d[4:])):
            for pat in ("SIGN_GEN_*.csv", "SIGN_FOR_*.csv"):
                for p in sorted(glob.glob(os.path.join(args.src, d, pat))):
                    a = np.genfromtxt(p, delimiter=",", skip_header=1, dtype=np.float64, ndmin=2)
                    a = a[~np.isnan(a[:, [0, 1, 3]]).any(1)]
                    if len(a):                                        # about one point every 17 ms, with jitter -> only a pause of 50 ms or more counts as a pen lift
                        rows.append((pack_strokes(a[:, 0], a[:, 1], a[:, 3], a[:, 2], np.zeros(len(a), bool), 50), a[-1, 2] - a[0, 2], sign_no(p)))
        assert len(rows) == len(load_extra(out)[1]), "the raw files and the features differ in number"
    save_strokes(out, rows)


def _arc_axis(x, y):
    """Cumulative arc length along the trajectory (bounding-box diagonal = 1), plus a tiny increasing term so that points that stay in place can still be
    interpolated."""
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))] / (np.hypot(np.ptp(x), np.ptp(y)) + 1e-6)
    return s + np.arange(len(s)) * 1e-7


def _at_least_3(a):
    if len(a) >= 3:
        return a
    a = np.repeat(a if len(a) else np.zeros((1, 5)), 3, 0)
    a[:, 3] += np.arange(len(a)) * 10
    return a


def arc_feature(a):
    """(points, 5) -> (256, 7) arc-length features: [sin theta, cos theta, turning angle, log step time, its change, pressure (standardised per signature), pen
    just lifted].

    Equal arc length = every step covers the same length of ink, so step t refers to the same part of the shape; how fast it was written stays in the log step
    time (its median is 0)."""
    a = _at_least_3(a)
    x, y, p, t, run = a.T
    s = _arc_axis(x, y)
    g = np.linspace(0, s[-1], STEPS + 1)
    X, Y, P, T = (np.interp(g, s, v) for v in (x, y, p, t))
    dx, dy = np.diff(X), np.diff(Y)
    step = np.hypot(dx, dy) + 1e-9
    th = np.arctan2(dy, dx)
    turn = np.angle(np.exp(1j * np.diff(th, prepend=th[0])))
    dt = np.maximum(np.diff(T), 1e-2)
    ldt = np.clip(np.log(dt / np.median(dt)), -3, 3)
    P = (P[1:] - P[1:].mean()) / (P[1:].std() + 1e-6)
    i = np.clip(np.searchsorted(s, g[1:]), 1, len(a) - 1)
    f = np.stack([dy / step, dx / step, turn, ldt, np.diff(ldt, prepend=ldt[0]), P, run[i] != run[i - 1]], 1)
    return f.clip(-6, 6).astype(np.float16)


def global_feature(a):
    """(points, 5) -> 7 global quantities: log total time, mean and standard deviation of the log step time, log mean pressure, log standard deviation of
    pressure, log ink length, log coefficient of variation of pressure."""
    a = _at_least_3(a)
    x, y, p, t, _ = a.T
    s = _arc_axis(x, y)
    g = np.linspace(0, s[-1], STEPS + 1)
    ldt = np.log(np.maximum(np.diff(np.interp(g, s, t)), 1e-2))
    P = np.interp(g, s, p)[1:]
    m, d = P.mean(), P.std()
    return np.array([np.log(t[-1] - t[0] + 1), ldt.mean(), ldt.std(), np.log(m + 1e-3), np.log(d + 1e-3),
                     np.log(np.hypot(np.diff(x), np.diff(y)).sum() + 1e-6), np.log(d / (m + 1e-3) + 1e-3)], np.float32)


def jitter_strokes(a, rng):
    """A slightly perturbed copy of a genuine signature (as if the same person had signed once more): rotation ±5°, scale ±10 %, smooth displacement and jitter
    of 0.5 %, speed ±15 %."""
    n, b = len(a), a.copy()
    size = np.hypot(np.ptp(a[:, 0]), np.ptp(a[:, 1])) + 1e-6
    wave = lambda: np.interp(np.linspace(0, 1, n), np.linspace(0, 1, 6), rng.randn(6))       # a smooth curve through 6 knots
    th, k = np.deg2rad(rng.uniform(-5, 5)), rng.uniform(0.9, 1.1)
    q = (a[:, :2] - a[:, :2].mean(0)) * k
    b[:, 0], b[:, 1] = q[:, 0] * np.cos(th) - q[:, 1] * np.sin(th), q[:, 0] * np.sin(th) + q[:, 1] * np.cos(th)
    b[:, :2] += rng.randn(n, 2) * 0.005 * size + np.stack([wave(), wave()], 1) * 0.005 * size
    b[:, 3] = np.cumsum(np.diff(a[:, 3], prepend=a[0, 3]) * np.clip(1 + 0.15 * wave(), 0.4, 2.0))
    return b


def _habit_inputs(job):
    """One signature -> [(arc-length features, global quantities)]: the original; for a genuine signature also N_AUG perturbed copies. The random numbers depend
    only on the index, so every run produces the same copies."""
    i, a, genuine = job
    rng = np.random.RandomState(i * 31 + 5)
    versions = [a] + ([jitter_strokes(a, rng) for _ in range(N_AUG)] if genuine else [])
    return [(arc_feature(v), global_feature(v)) for v in versions]


class DualData:
    """All signatures needed by the two branches, kept on the GPU; a training step only passes signature indices.

    writers[(dataset, writer)] = (indices of the genuine signatures in recording order, indices of the forgeries); the N_AUG perturbed copies of genuine
    signature i are aug[i] ... aug[i] + N_AUG - 1."""

    def __init__(self, sets):
        X, dur, strokes, genuine, source, self.sets, self.writers, base_no = [], [], [], [], [], sets, {}, 0
        for s, name in enumerate(sets):
            d = os.path.join("derived", DUAL_SETS[name])
            if name == "svc":
                x, _, user, fake, _ = load_all(d)
            else:
                x, user, fake = load_extra(d)
            X.append(center_xy(x))                                                          # centred here, so the position does not matter; scaled later, in fit_scale
            source.append(np.full(len(x), s))
            with np.load(os.path.join(d, "strokes.npz")) as z:
                points, off, ms, no = z["A"].astype(np.float64), z["off"], z["dur"], z["no"]
            assert len(ms) == len(x), f"{d}: strokes.npz and the features differ in number"
            dur.append(np.log(np.maximum(ms, 1.0)))
            strokes += [points[a:b] for a, b in zip(off[:-1], off[1:])]
            genuine.append(~fake)
            for u in sorted(set(user), key=lambda u: int(u[1:])):
                g, f = np.where((user == u) & ~fake)[0], np.where((user == u) & fake)[0]
                if len(g) >= 8 and len(f) >= 2:                                             # besides the 5 enrolment signatures something must be left to test
                    self.writers[name, u] = (g[np.argsort(no[g], kind="stable")] + base_no, f + base_no)
            base_no += len(x)
        genuine = np.concatenate(genuine)
        with Pool(4) as pool:
            rows = pool.map(_habit_inputs, [(i, a, g) for i, (a, g) in enumerate(zip(strokes, genuine))], chunksize=64)
        self.aug = np.where(genuine, base_no + N_AUG * (np.cumsum(genuine) - 1), -1)
        flat = [r[0] for r in rows] + [v for r in rows for v in r[1:]]
        self.raw = np.concatenate(X)
        with tf.device("GPU" if tf.config.list_physical_devices("GPU") else "CPU"):
            self.x = tf.constant(self.raw.astype(np.float16))                               # (N, 256, 13) alignment branch
            self.source = tf.constant(np.concatenate(source).astype(np.int32))              # (N,) index of the dataset
            self.dur = tf.constant(np.concatenate(dur).astype(np.float32))                  # (N,) log duration
            self.arc = tf.constant(np.stack([a for a, _ in flat]))                          # (N + perturbed copies, 256, 7) habit branch
            self.glob = tf.constant(np.stack([g for _, g in flat]))                         # (N + perturbed copies, 7) global quantities

    def fit_scale(self, writer_lists):
        """Mean and standard deviation of the 13 features: every model uses only the genuine signatures of its own training writers, one pair per dataset,
        because every dataset is a different device -> self.scale (m, datasets, 2, 1, 13).

        A dataset without any training writer uses its own genuine signatures, which amounts to calibrating the units of a new device."""
        out = np.zeros((len(writer_lists), len(self.sets), 2, 1, 13), np.float32)
        for (m, ws), (s, name) in itertools.product(enumerate(writer_lists), enumerate(self.sets)):
            keys = [k for k in ws if k[0] == name] or [k for k in self.writers if k[0] == name]
            v = self.raw[np.concatenate([self.writers[k][0] for k in keys])]
            out[m, s, 0], out[m, s, 1] = v.mean((0, 1), np.float64), v.std((0, 1), np.float64)
        self.scale = tf.constant(out)


# ---- 3.2 Parts shared by the two branches ----
class Branch:
    """Every model has its own weights: self.p[name] has shape (m, ...). off = the components removed for an ablation."""
    consecutive = False                           # True: in training the 5 enrolment signatures are 5 consecutive ones (as a real user would enrol), not 5 random ones

    def __init__(self, seeds, off=()):
        self.off, self.p = set(off), {}
        self.rngs = [np.random.RandomState(1000 + s) for s in seeds]

    def add(self, name, init):
        """init(rng) -> the initial value for one model."""
        self.p[name] = tf.Variable(np.stack([init(r) for r in self.rngs]).astype(np.float32))

    def add_dense(self, name, c, d, bias=True, gain=None):
        """Matrix (c, d): Glorot uniform when gain is None, otherwise He normal (variance gain / c)."""
        self.add(name, lambda r: r.uniform(-1, 1, (c, d)) * np.sqrt(6 / (c + d)) if gain is None else r.randn(c, d) * np.sqrt(gain / c))
        if bias:
            self.add(name + "_b", lambda r: np.zeros(d))

    def dense(self, name, x):
        y = tf.einsum("mbc,mcd->mbd", tf.reshape(x, [x.shape[0], -1, x.shape[-1]]), self.p[name])
        if name + "_b" in self.p:
            y += self.p[name + "_b"][:, None]
        return tf.reshape(y, [*x.shape[:-1], y.shape[-1]])

    def conv(self, name, x, k, stride=1, dilation=1, pad="CONSTANT"):
        """1-D convolution along the second-to-last axis (time): the k neighbours of each step are concatenated into one row, then a dense layer follows."""
        r, n = dilation * (k // 2), x.shape[-2]
        q = tf.pad(x, [[0, 0]] * (len(x.shape) - 2) + [[r, r], [0, 0]], pad)
        return self.dense(name, tf.concat([q[..., i * dilation:i * dilation + n:stride, :] for i in range(k)], -1))

    def shuffle_own(self, rng, g):
        """Genuine signatures (in recording order) -> reordered: the first 5 are the enrolment, the others are verified."""
        if not self.consecutive:
            return rng.permutation(g)
        s = rng.randint(len(g) - ENROLL + 1)
        return np.r_[g[s:s + ENROLL], rng.permutation(np.delete(g, np.s_[s:s + ENROLL]))]

    @property
    def n_params(self):
        return sum(int(np.prod(v.shape[1:])) for v in self.p.values())


# ---- 3.3 Alignment branch ----
class AlignBranch(Branch):
    """Alignment branch (12,547 parameters): the query is compared with each of the 5 enrolment signatures; a larger score means more likely forged.

    Steps as in the README, section 3: ① comparison features (Conv1D) -> ② alignment attention (replaces DTW) -> ③ difference map
    -> ④ local personalisation -> ⑤ two convolutions, a unidirectional LSTM and attention pooling into 8 kinds of evidence -> ⑥ enrolment calibration.
    off can remove: attn alignment attention, loc local personalisation, lstm, pool attention pooling, calib learned calibration;
    prs pressure, time speed and rhythm, dir direction and curvature, xy coordinates."""
    T, SEG, WIDTH, EVID = 128, 32, 24, 8
    N_STEPS, N_WRITERS, N_GEN, N_FORG = 600, 24, 6, 6
    GROUPS = {"xy": (0, 1), "prs": (2, 5), "time": (3, 4, 6, 7, 8, 9), "dir": (10, 11, 12)}

    def __init__(self, seeds, off=()):
        super().__init__(seeds, off)
        self.cols = [c for c in range(13) if not any(c in self.GROUPS[g] for g in self.off & set(self.GROUPS))]
        n, w, k = len(self.cols), self.WIDTH, self.EVID
        self.rhythm = "time" not in self.off                                                # 5 rhythm channels
        n_abs = n + 4 * self.rhythm                                                         # number of difference-size channels (used by the local personalisation)
        if "attn" not in self.off:
            self.add("phi", lambda r: r.randn(7 * n, w) / np.sqrt(7 * w))                   # comparison features
            self.add("sharp", lambda r: np.zeros(()))                                       # log sharpness of the attention
            self.add("window", lambda r: np.log(0.08))                                      # log width of the position window (fraction of the length)
        self.add_dense("c1", 3 * (2 * n + 5 * self.rhythm + n_abs * ("loc" not in self.off)), w)
        self.add_dense("c2", 3 * w, w)
        if "lstm" not in self.off:
            self.add_dense("lstm", w, 4 * w, bias=False)
            self.add_dense("lstm_u", w, 4 * w, bias=False)
            self.add("lstm_b", lambda r: np.repeat([0, 1, 0, 0], w))                        # forget-gate bias 1
        if "pool" not in self.off:
            self.add_dense("att", w, k)
        self.add_dense("ev", w, k)
        if "calib" in self.off:
            self.add("out", lambda r: np.ones(1))
        else:
            self.add("out", lambda r: np.r_[np.ones(k), np.zeros(2 * k)] / np.sqrt(k))
        self.add("bias", lambda r: -np.ones(()))

    def inputs(self, data, idx):
        """(m,w,j) signature indices -> (m,w,j,128,channels): standardised with this model's own scale, clipped to ±2, 256 -> 128 steps."""
        sc = tf.gather(data.scale, tf.gather(data.source, idx), batch_dims=1)               # (m,w,j,2,1,13)
        x = (tf.cast(tf.gather(data.x, idx), tf.float32) - sc[..., 0, :, :]) / sc[..., 1, :, :]
        x = tf.reduce_mean(tf.reshape(tf.clip_by_value(x, -2, 2), [*idx.shape, self.T, 2, 13]), -2)
        return tf.gather(x, self.cols, axis=-1)

    def film(self, x, dur):
        """x (m,w,j,s,c), dur (m,w,j) -> (m,w,j,i,32 segments,channels): the query j is aligned to the time axis of the template i; how much every segment
        differs, in value and in speed."""
        T, n, per = self.T, x.shape[-1], lambda v: tf.reshape(v, [-1, 1, 1, 1, 1, 1])       # one number per model
        q, t = x[:, :, :ENROLL], tf.range(self.T, dtype=tf.float32) / self.T
        if "attn" in self.off:                                                              # ablation: no alignment, step t is compared with step t
            rep = lambda v: tf.repeat(v[:, :, :, None], ENROLL, 3)
            m1, m2 = rep(x), rep(x * x)
            pos = tf.broadcast_to(t, m1.shape[:-1])
            pos2 = pos * pos
        else:
            e = self.conv("phi", x, 7, pad="SYMMETRIC")
            eq = e[:, :, :ENROLL]
            dist = (tf.reduce_sum(eq * eq, -1)[:, :, None, :, :, None] + tf.reduce_sum(e * e, -1)[:, :, :, None, None]
                    - 2 * tf.einsum("mwjsd,mwitd->mwjits", e, eq))
            near = -dist * per(tf.exp(self.p["sharp"])) - ((t[None] - t[:, None]) / per(tf.exp(self.p["window"]))) ** 2   # similar features near the diagonal are matched
            att = tf.reshape(tf.nn.softmax(tf.reshape(near, [-1, T])), near.shape)          # weight of every query step for template step t (flattened: softmax on CPU takes at most 5 dimensions)
            ts = tf.broadcast_to(t[:, None], [*x.shape[:-1], 1])
            al = tf.einsum("mwjits,mwjsc->mwjitc", att, tf.concat([x, x * x, ts, ts * ts], -1))
            m1, m2, pos, pos2 = al[..., :n], al[..., n:2 * n], al[..., -2], al[..., -1]
        q = q[:, :, None]
        signed = tf.clip_by_value(m1 - q, -4, 4)
        rms = tf.clip_by_value(tf.sqrt(tf.nn.relu(m2 - 2 * q * m1 + q * q) + 1e-4), 0, 4)
        f = [signed, rms]
        if self.rhythm:
            h = T // 16                                                                     # local speed, measured over 8 steps on either side
            hi, lo = np.minimum(np.arange(T) + h, T - 1), np.maximum(np.arange(T) - h, 0)
            rate = (tf.gather(pos, hi, axis=-1) - tf.gather(pos, lo, axis=-1)) / ((hi - lo) / T).astype(np.float32)
            longer = dur[:, :, :, None] - dur[:, :, None, :ENROLL]                          # difference of the log total durations
            slow = tf.clip_by_value(tf.math.log(tf.clip_by_value(rate, 0.1, 10)) + longer[..., None], -2.5, 2.5)
            blur = 10 * tf.sqrt(tf.nn.relu(pos2 - pos * pos) + 1e-6)                        # poor match: the attention is spread out
            shift = 5 * (pos - t)
            f.append(tf.stack([tf.abs(slow), tf.nn.relu(slow), blur, tf.abs(shift), slow], -1))
        f = tf.concat(f, -1)
        return tf.reduce_mean(tf.reshape(f, [*f.shape[:-2], self.SEG, T // self.SEG, f.shape[-1]]), -2)

    def personalize(self, f):
        """Difference of every segment divided by how much this template usually differs from the other enrolment signatures at that segment (as a log; no
        parameters). When enrolment signatures are compared with each other, a signature's own term is left out."""
        n = len(self.cols)
        a = f[..., n:2 * n + 4 * self.rhythm]
        own = a[:, :, :ENROLL] * (1 - tf.eye(ENROLL))[:, :, None, None]
        total = tf.reduce_sum(own, 2, keepdims=True)
        usual = tf.concat([(total - own) / (ENROLL - 2), tf.repeat(total / (ENROLL - 1), a.shape[2] - ENROLL, 2)], 2)
        return tf.math.log((a + 0.05) / (usual + 0.05))

    def encode(self, x, train):
        """Difference map of every pair (m,b,32,channels) -> 8 kinds of evidence (m,b,8); larger = less alike."""
        if train:                                                                           # whole channels are zeroed at random
            x *= tf.cast(tf.random.uniform([*x.shape[:2], 1, x.shape[-1]]) > 0.1, tf.float32) / 0.9
        x = tf.nn.relu(self.conv("c1", x, 3))
        x = tf.nn.relu(self.conv("c2", x, 3))
        x = tf.nn.dropout(x, 0.3) if train else x
        if "lstm" not in self.off:
            h = c = tf.zeros([*x.shape[:2], self.WIDTH])
            out = []
            for z in tf.unstack(self.dense("lstm", x), axis=2):                             # unidirectional: sees the past only
                i, f, g, o = tf.split(z + self.dense("lstm_u", h), 4, -1)
                c = tf.sigmoid(f) * c + tf.sigmoid(i) * tf.tanh(g)
                h = tf.sigmoid(o) * tf.tanh(c)
                out.append(h)
            x = tf.stack(out, 2)
            x = tf.nn.dropout(x, 0.3) if train else x
        e = tf.nn.softplus(self.dense("ev", x))
        return tf.reduce_mean(e, 2) if "pool" in self.off else tf.reduce_sum(tf.nn.softmax(self.dense("att", x), 2) * e, 2)

    def calibrate(self, h):
        """h (m,w,j,i,8) -> (m,w,j-5). For every kind of evidence the 2 most similar templates are averaged, then compared with the mean and the spread among
        the 5 enrolment signatures."""
        nearest2 = lambda a: -tf.reduce_mean(tf.math.top_k(-a, 2).values, -1)
        h = tf.transpose(h, [0, 1, 2, 4, 3])
        own = nearest2(h[:, :, :ENROLL] + 1e6 * tf.eye(ENROLL)[:, None])                    # a signature is not compared with itself
        d = nearest2(h[:, :, ENROLL:]) + 0.02
        mu, sd = tf.reduce_mean(own, 2, keepdims=True) + 0.02, tf.math.reduce_std(own, 2, keepdims=True)
        if "calib" in self.off:                                                             # ablation: fixed z-norm formula, the 8 kinds of evidence weighted equally
            f = tf.reduce_mean((d - mu) / tf.maximum(sd, 0.08 * mu), -1, keepdims=True)
        else:
            one = tf.ones_like(d)
            f = tf.concat([tf.nn.relu(tf.math.log(d / mu)), tf.math.log(mu) * one, sd / mu * one], -1)
        return tf.einsum("mwjk,mk->mwj", f, self.p["out"]) + self.p["bias"][:, None, None]

    def forward(self, data, idx, train=False):
        """idx (m,w,j) signature indices, the first 5 are the enrolment -> scores from the 6th on."""
        f = self.film(self.inputs(data, idx), tf.gather(data.dur, idx))
        if "loc" not in self.off:
            f = tf.concat([f, self.personalize(f)], -1)
        m, w, j, i, s, c = f.shape
        return self.calibrate(tf.reshape(self.encode(tf.reshape(f, [m, w * j * i, s, c]), train), [m, w, j, i, self.EVID]))

    def loss(self, data, idx):
        y = tf.constant([0.0] * self.N_GEN + [1.0] * self.N_FORG)
        z = self.forward(data, idx, train=True)
        return tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(tf.broadcast_to(y, z.shape), z), (1, 2))

    def sample(self, rng, data, writers):
        """One training step: 24 writers x (5 enrolment + 6 genuine + 6 skilled forgeries)."""
        rows = []
        for b in rng.choice(len(writers), self.N_WRITERS, replace=False):
            g, f = data.writers[writers[b]]
            g = self.shuffle_own(rng, g)
            rest = g[ENROLL:]
            rows.append(np.r_[np.sort(g[:ENROLL]), rest[:self.N_GEN] if len(rest) >= self.N_GEN else rng.choice(rest, self.N_GEN),
                              rng.choice(f, self.N_FORG, replace=len(f) < self.N_FORG)])
        return np.stack(rows)

    def lr(self, t):
        """20 warm-up steps, then cosine decay to 0."""
        return 3e-3 * min(1, t / 20) * 0.5 * (1 + np.cos(np.pi * t / self.N_STEPS))


# ---- 3.4 Habit branch ----
class HabitBranch(Branch):
    """Habit branch (53,765 parameters): the shape tells where the pen is and what the signature looks like; the dynamics (speed, pressure, pen lifts)
    tell how it was written. A larger score means more likely forged.

    Two linear heads are shared by all users: the dynamics that an average writer, and that someone copying, would show at this part of this shape.
    Enrolment solves a closed-form ridge regression for how this user differs from the average writer; verification asks at every position whether
    the dynamics look more like the user's own habit or like a copier.
    off can remove: hab personal habit, cop copier, glob global quantities, shape shape deviation; prs pressure, time speed, xy ink length."""
    T, S, D, C = 128, 32, 12, 6                  # 128 steps per signature; per step: shape 32, dynamics 12, shape code 6
    N_STEPS, N_WRITERS = 2200, 32
    LAM_GROUPS = (1, 32, 64)                     # the 97 regressors: constant, shape, position

    def __init__(self, seeds, off=()):
        super().__init__(seeds, off)
        drop = {"prs": ((5,), (3, 4, 6)), "time": ((3, 4), (0, 1, 2)), "xy": ((), (5,))}    # (arc-length channels, global quantities) that belong to each group
        gone = [drop[g] for g in self.off & set(drop)]
        self.dyn = [c for c in (3, 4, 5, 6) if not any(c in a for a, _ in gone)]
        self.glb = [] if "glob" in self.off else [c for c in range(7) if not any(c in b for _, b in gone)]
        he = dict(gain=2.0)
        self.add_dense("s1", 7 * 3, self.S, **he)                                           # shape trunk, 256 -> 128 steps
        for name in ("s2", "s3", "s4"):
            self.add_dense(name, 5 * self.S, self.S, **he)
        self.add_dense("d1", 5 * len(self.dyn), 24, **he)                                   # dynamics encoder
        self.add_dense("d2", 5 * 24, self.D, **he)
        if "shape" not in self.off:
            self.add_dense("c1", 5 * 3, 16, **he)                                           # shape code
            self.add_dense("c2", 5 * 16, self.C, **he)
            self.add("noise_shape", lambda r: np.full(self.C, np.log(0.1)))
        self.add("pop", lambda r: np.zeros((sum(self.LAM_GROUPS), self.D)))                 # average writer
        if "hab" not in self.off:
            self.add("lam", lambda r: np.full(3, np.log(0.01)))                             # one shrinkage strength per group of regressors
        self.add("noise_own", lambda r: np.full(self.D, np.log(0.1)))
        if "cop" not in self.off:
            self.add("copy", lambda r: np.zeros((sum(self.LAM_GROUPS), self.D)))            # copier
            self.add("noise_copy", lambda r: np.zeros(self.D))
            self.add("mix_ridge", lambda r: np.full(1, -2.0))
        n_ev = self.D + 1 + (2 * self.D + 3) * ("cop" not in self.off) + 2 * self.C * ("shape" not in self.off)
        self.add_dense("r1", 5 * n_ev, 48, **he)                                            # read-out: looks at the 52 evidence channels along the signature
        self.add_dense("r2", 5 * 48, 48, **he)
        self.add_dense("h1", 2 * 48 + 6 * ("cop" not in self.off) + 4 * len(self.glb), 64, **he)
        self.add_dense("h2", 64, 1, **he)
        t = np.arange(self.T)[:, None]
        centers = (np.arange(64) + 0.5) * 2 - 0.5
        self.position = tf.constant(np.exp(-((t - centers) / 2) ** 2 / 2), tf.float32)      # 64 Gaussian bumps = how far along the signature
        box = (np.abs(t - np.arange(self.T)) <= 8).astype(np.float32)
        self.box = tf.constant(box / box.sum(1, keepdims=True))                             # moving average over 17 steps

    def smooth(self, v):
        return tf.einsum("ts,...sd->...td", self.box, v)

    def embed(self, arc):
        """(m,w,j,256,7) -> shape (...,128,32), dynamics (...,128,12), shape code (...,128,6)."""
        relu, shape, dyn = tf.nn.relu, arc[..., :3], tf.gather(arc, self.dyn, axis=-1)
        s = relu(self.conv("s1", shape, 7, stride=2))
        s = relu(self.conv("s2", s, 5))
        s = relu(self.conv("s3", s, 5, dilation=2))
        s = self.conv("s4", s, 5, dilation=4)
        d = self.conv("d2", relu(self.conv("d1", dyn, 5)), 5, stride=2)
        c = None if "shape" in self.off else self.conv("c2", relu(self.conv("c1", shape, 5)), 5, stride=2)
        return s, d, c

    def regressors(self, s):
        """The 97 regressors of every step = 1 + shape 32 + position 64."""
        return tf.concat([tf.ones_like(s[..., :1]), s, tf.broadcast_to(self.position, [*s.shape[:-1], 64])], -1)

    def enroll(self, s, d, c):
        """5 enrolment signatures -> the user's own weights, the error variance at every step, mean and variance of the shape code.

        Weights = argmin over W of sum|dynamics - regressors W|² / N + lambda |W - W_pop|², W_pop being the average writer: ridge regression in closed form,
        solved once at enrolment."""
        m, w, j, t, _ = s.shape
        R, Y, n, pop = tf.reshape(self.regressors(s), [m, w, j * t, -1]), tf.reshape(d, [m, w, j * t, self.D]), float(j * t), self.p["pop"]
        own = pop[:, None]
        if "hab" not in self.off:
            A = tf.einsum("mwnr,mwnq->mwrq", R, R) / n + tf.linalg.diag(tf.repeat(tf.exp(self.p["lam"]), self.LAM_GROUPS, 1))[:, None]
            B = tf.einsum("mwnr,mwnd->mwrd", R, Y - tf.einsum("mwnr,mrd->mwnd", R, pop)) / n
            own += tf.linalg.cholesky_solve(tf.linalg.cholesky(A), B)
        own = tf.broadcast_to(own, [m, w, *pop.shape[1:]])
        err = tf.reshape(Y - tf.einsum("mwnr,mwrd->mwnd", R, own), [m, w, j, t, self.D])
        var = self.smooth(tf.reduce_mean(err * err, 2)) + tf.exp(self.p["noise_own"])[:, None, None]
        if c is None:
            return own, var, None, None
        cm = tf.reduce_mean(c, 2)
        cv = self.smooth(tf.reduce_sum((c - cm[:, :, None]) ** 2, 2) / (j - 1)) + tf.exp(self.p["noise_shape"])[:, None, None]
        return own, var, cm, cv

    def judge(self, habit, s, d, c, ge, gq):
        """habit = the result of enroll(); s, d, c (m,w,j,128,·) of the queries; ge, gq global quantities of the enrolment signatures and of the queries ->
        (m,w,j)."""
        own, var, cm, cv = habit
        clip8, mean_c, log = lambda a: tf.clip_by_value(a, -8.0, 8.0), lambda a: tf.reduce_mean(a, -1, keepdims=True), tf.math.log
        R, sd = self.regressors(s), tf.sqrt(var)[:, :, None]
        y_own = tf.einsum("mwjtr,mwrd->mwjtd", R, own)
        z_own = clip8((d - y_own) / sd)                                                     # standard deviations away from the user's own habit
        ev, summary = [z_own], []
        if "cop" not in self.off:
            y_cop, log_sc = tf.einsum("mwjtr,mrd->mwjtd", R, self.p["copy"]), self.p["noise_copy"][:, None, None, None] / 2
            z_cop = clip8((d - y_cop) * tf.exp(-log_sc))
            llr = clip8((z_cop ** 2 - z_own ** 2) / 2 + log_sc - log(sd))                   # log-likelihood ratio: the user against a copier
            # where the dynamics lie on the line from the copier (0) to the user (1): least squares within a 17-step window
            u = (y_own - y_cop) / sd
            num, den = tf.reduce_sum((d - y_cop) / sd * u, -1, keepdims=True), tf.reduce_sum(u * u, -1, keepdims=True)
            ridge = tf.nn.softplus(self.p["mix_ridge"])
            mix = tf.clip_by_value(self.smooth(num) / (self.smooth(den) + ridge[:, None, None, None]), -3, 3)
            ev += [z_cop, llr]
            avg = lambda a: tf.reduce_mean(a, 3)
            summary += [avg(mix), tf.reduce_min(mix, 3), tf.reduce_max(mix, 3), tf.sqrt(tf.math.reduce_variance(mix, 3) + 1e-6),
                        tf.clip_by_value(avg(num) / (avg(den) + ridge[:, None, None]), -3, 3), tf.math.log1p(avg(den))]
        if c is not None:
            z_shape = clip8((c - cm[:, :, None]) / tf.sqrt(cv)[:, :, None])
            ev += [z_shape, tf.math.log1p(z_shape ** 2)]
        if "cop" not in self.off:
            ev += [mix, tf.math.log1p(self.smooth(den)), mean_c(llr)]
        ev.append(tf.broadcast_to(mean_c(log(sd)), [*d.shape[:-1], 1]))
        h = tf.nn.relu(self.conv("r1", tf.concat(ev, -1), 5))
        h = tf.nn.relu(self.conv("r2", h, 5))
        x = [tf.reduce_mean(h, 3), tf.reduce_max(h, 3)] + summary
        if self.glb:                                                                        # global quantities: deviation from the mean of the user's 5 enrolment signatures
            ge, gq = tf.gather(ge, self.glb, axis=-1), tf.gather(gq, self.glb, axis=-1)
            mu = tf.reduce_mean(ge, 2, keepdims=True)
            sg = tf.sqrt(tf.reduce_sum((ge - mu) ** 2, 2, keepdims=True) / (ENROLL - 1) + 0.0025)
            z = clip8((gq - mu) / sg)
            x += [z, tf.abs(z), tf.broadcast_to(log(sg), z.shape), clip8(gq - mu)]
        return self.dense("h2", tf.nn.relu(self.dense("h1", tf.concat(x, -1))))[..., 0]

    def forward(self, data, idx, parts=False):
        """idx (m,w,j) signature indices, the first 5 are the enrolment -> scores from the 6th on; parts=True also returns the shape and the dynamics of every
        step (for the auxiliary loss)."""
        s, d, c = self.embed(tf.cast(tf.gather(data.arc, idx), tf.float32))
        g, e, q = tf.gather(data.glob, idx), slice(None, ENROLL), slice(ENROLL, None)
        cut = lambda a, k: None if a is None else a[:, :, k]
        z = self.judge(self.enroll(cut(s, e), cut(d, e), cut(c, e)), cut(s, q), cut(d, q), cut(c, q), g[:, :, e], g[:, :, q])
        return (z, s, d) if parts else z

    def loss(self, data, idx):
        """Genuine-or-forged cross-entropy + 0.3 x (the average-writer head has to predict the dynamics of genuine signatures, the copier head those of skilled
        forgeries)."""
        z, s, d = self.forward(data, idx, parts=True)
        y = tf.constant([0.0, 0, 1, 1, 1, 1])
        bce = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(tf.broadcast_to(y, z.shape), z), (1, 2))

        def predict_error(head, cols):
            target = tf.stop_gradient(tf.gather(d, cols, axis=2))
            pred = tf.einsum("mwjtr,mrd->mwjtd", self.regressors(tf.gather(s, cols, axis=2)), self.p[head])
            return tf.reduce_mean((target - pred) ** 2 / (tf.math.reduce_variance(target, (1, 2, 3), keepdims=True) + 1e-3), (1, 2, 3, 4))
        aux = predict_error("pop", [0, 1, 2, 3, 4, 5, 6, 9, 10])
        if "cop" not in self.off:
            aux += predict_error("copy", [7, 8])
        return bce + 0.3 * aux

    def sample(self, rng, data, writers):
        """One training step: 32 writers x (5 enrolment + 2 genuine + 2 skilled forgeries + 2 genuine signatures of other writers); 80 % of the genuine queries
        are replaced by perturbed copies."""
        rows = []
        for b in rng.choice(len(writers), self.N_WRITERS, replace=False):
            g, f = data.writers[writers[b]]
            own = [i if rng.rand() < 0.2 else data.aug[i] + rng.randint(N_AUG) for i in self.shuffle_own(rng, g)[:ENROLL + 2]]
            others = [data.writers[writers[(b + k) % len(writers)]][0] for k in rng.choice(np.arange(1, len(writers)), 2, replace=False)]
            rows.append([*own, *rng.choice(f, 2, replace=False), *(rng.choice(o) for o in others)])
        return np.array(rows)

    def lr(self, t):
        """One-cycle: rises from 1.2e-4 to 3e-3 over the first 30 %, then cosine decay to almost 0."""
        top, up = 3e-3, 0.3 * self.N_STEPS - 1
        cos = lambda a, b, r: b + (a - b) / 2 * (1 + np.cos(np.pi * r))
        return cos(top / 25, top, (t - 1) / up) if t - 1 <= up else cos(top, top / 25e4, (t - 1 - up) / (self.N_STEPS - 1 - up))


# ---- 3.5 Training and cross-validation ----
def train_branch(net, data, writer_lists, seed):
    """AdamW; the gradient of every model is clipped on its own (norm <= 1). writer_lists[k] = the training writers of model k."""
    tf.random.set_seed(seed)
    params = list(net.p.values())
    mom, var = ([tf.Variable(tf.zeros_like(p)) for p in params] for _ in range(2))
    rngs = [np.random.RandomState(seed) for _ in writer_lists]

    @tf.function(jit_compile=True)
    def step(idx, lr, t):
        with tf.GradientTape() as tape:
            ls = net.loss(data, idx)
            total = tf.reduce_sum(ls)                                                       # the models are independent: add the losses and differentiate once
        grads = tape.gradient(total, params)
        norm = tf.sqrt(tf.add_n([tf.reduce_sum(g * g, list(range(1, len(g.shape)))) for g in grads]))
        for p, g, a, b in zip(params, grads, mom, var):
            g *= tf.reshape(tf.minimum(1.0, 1 / (norm + 1e-6)), [-1] + [1] * (len(g.shape) - 1))
            a.assign(0.9 * a + 0.1 * g)
            b.assign(0.999 * b + 0.001 * g * g)
            decay = 1e-2 * p if len(p.shape) == 3 else 0.0                                  # weight decay on matrices only
            p.assign_sub(lr * (a / (1 - 0.9 ** t) / (tf.sqrt(b / (1 - 0.999 ** t)) + 1e-8) + decay))
        return ls

    hist = []
    for t in range(1, net.N_STEPS + 1):
        idx = np.stack([net.sample(r, data, ws) for r, ws in zip(rngs, writer_lists)]).astype(np.int32)
        hist.append(step(tf.constant(idx), tf.constant(net.lr(t), tf.float32), tf.constant(float(t))).numpy())
    hist = np.array(hist)
    assert np.isfinite(hist).all(), "training diverged (the loss is not finite)"
    return hist


DRAWS = ("spread", "random1", "random2", "random3", "random4", "earliest5")


def enroll_draws(key, n_genuine):
    """The 6 enrolment choices (6, 5): spread = 5 evenly spaced signatures; 5 random ones, four times; the earliest 5 (closest to real use). They depend only on
    the writer, so every seed and every method gets the same ones."""
    rng = np.random.RandomState([900, list(DUAL_SETS).index(key[0]), int(key[1][1:])])
    return np.stack([np.linspace(0, n_genuine - 1, ENROLL).round().astype(int)]
                    + [np.sort(rng.choice(n_genuine, ENROLL, replace=False)) for _ in range(4)] + [np.arange(ENROLL)])


def score_branch(net, data, writer_lists, chunk=4):
    """writer_lists[k] = the test writers of model k -> {writer: scores (6 enrolment choices, number of genuine + forged signatures)}."""
    run = tf.function(lambda idx: net.forward(data, idx), jit_compile=True)
    most = max(len(g) + len(f) for ws in writer_lists for g, f in (data.writers[k] for k in ws))
    out, longest = {}, max(map(len, writer_lists))
    for c in range(0, longest, chunk):
        ks = [[ws[min(c + b, len(ws) - 1)] for b in range(chunk)] for ws in writer_lists]   # short lists repeat their last writer, so that the shapes stay fixed for XLA
        for r in range(len(DRAWS)):
            idx = np.zeros((len(ks), chunk, ENROLL + most), np.int32)
            for a, b in np.ndindex(len(ks), chunk):
                g, f = data.writers[ks[a][b]]
                idx[a, b] = np.r_[g[enroll_draws(ks[a][b], len(g))[r]], np.resize(np.r_[g, f], most)]
            z = run(tf.constant(idx)).numpy()
            for a, b in np.ndindex(len(ks), chunk):
                k = ks[a][b]
                out.setdefault(k, np.zeros((len(DRAWS), sum(map(len, data.writers[k]))), np.float32))[r] = z[a, b, :sum(map(len, data.writers[k]))]
    return out


def dual_folds(writers, test, n_folds, fold_seed=SEED):
    """Every dataset is split into folds on its own, and fold k of all datasets is tested together -> [[(dataset, writer), ...] per fold]."""
    folds = [[] for _ in range(n_folds)]
    for name in test:
        users = sorted((u for s, u in writers if s == name), key=lambda u: int(u[1:]))
        for k, us in enumerate(make_folds(users, n_folds, fold_seed)):
            folds[k] += [(name, u) for u in us]
    return folds


def genuine_forged(scores, n_genuine, keys, r):
    """(genuine scores, forged scores) of these writers pooled, for enrolment choice r; the 5 enrolment signatures are not scored."""
    g = [np.delete(scores[k][r, :n_genuine[k]], enroll_draws(k, n_genuine[k])[r]) for k in keys]
    return np.concatenate(g), np.concatenate([scores[k][r, n_genuine[k]:] for k in keys])


def dual_merge(align, habit, n_genuine, folds):
    """Scores of the two branches -> dual-branch score. The scale of a fold = standard deviation of the genuine scores (spread enrolment) of the writers in the
    other folds, so the test writers of that fold are never used."""
    out = {}
    for i, ws in enumerate(folds):
        rest = [k for j, o in enumerate(folds) if j != i for k in o]
        scale = {b: genuine_forged(s, n_genuine, rest, 0)[0].std() for b, s in (("align", align), ("habit", habit))} if rest else DUAL_SCALE
        out.update({k: DUAL_WEIGHT["align"] / scale["align"] * align[k] + DUAL_WEIGHT["habit"] / scale["habit"] * habit[k] for k in ws})
    return out


def dual_fold_table(scores, n_genuine, folds):
    """scores {writer: (6, signatures)} -> {(dataset, enrolment choice): [(EER, ACC) per fold]}: in each fold the test writers of a dataset are pooled and share
    one threshold.

    Dataset "all" = the test writers of all datasets pooled, with one shared threshold."""
    out, names = {}, sorted({k[0] for ws in folds for k in ws}, key=list(DUAL_SETS).index)
    for name in names + ["all"] * (len(names) > 1):
        for r, draw in enumerate(DRAWS):
            rows = []
            for ws in folds:
                g, f = genuine_forged(scores, n_genuine, [k for k in ws if name in (k[0], "all")], r)
                eer = _eer_from_scores(np.r_[np.ones(len(g)), np.zeros(len(f))], -np.r_[g, f])[0]
                rows.append((100 * eer, 100 * _best_threshold_acc(g, f)[1]))
            out[name, draw] = np.array(rows)
    return out


def load_dual(path):
    """Per-signature scores saved by cv-dual -> {"n": {writer: number of genuine signatures}, "folds": [[writers] per fold], branch: {writer: (6 enrolment
    choices, signatures)}}."""
    with np.load(path) as z:
        keys, cut = [tuple(k.split("|")) for k in z["writers"]], np.cumsum(z["sizes"])[:-1]
        out = {"n": dict(zip(keys, z["n_genuine"].tolist())), "folds": [[k for k, f in zip(keys, z["fold"]) if f == i] for i in range(z["fold"].max() + 1)]}
        out.update({b: dict(zip(keys, np.split(z[b], cut, 1))) for b in z.files if z[b].ndim == 2})
    return out


def cv_dual_main(argv):
    """Cross-validation of the dual-branch model (writer-disjoint folds). The per-signature scores of each branch are saved as npz; an ablation retrains only
    the branch it changes and takes the other one from --with."""
    ap = argparse.ArgumentParser(prog="sigver.py cv-dual", description=cv_dual_main.__doc__)
    ap.add_argument("--sets", default="svc,mob", help=f"datasets to use ({', '.join(DUAL_SETS)}); those not listed in --test are used for training only")
    ap.add_argument("--test", default="svc", help="datasets that are split into folds and tested; each is split on its own and fold k of all of them is tested together")
    ap.add_argument("--folds", type=int, default=10, help="1 = the test datasets are not used for training at all (held-out datasets)")
    ap.add_argument("--fold_seed", type=int, default=SEED, help="seed of the fold split; the protocol uses 42")
    ap.add_argument("--seed", type=int, default=SEED, help="training seed")
    ap.add_argument("--branches", default="align,habit")
    ap.add_argument("--off", default="", help="ablation: comma-separated names, see the docstrings of AlignBranch and HabitBranch")
    ap.add_argument("--consecutive", action="store_true", help="in training, enrol 5 consecutive signatures instead of 5 random ones")
    ap.add_argument("--with", dest="other", default="", help="score file of another run: supplies the branch that this run does not train")
    ap.add_argument("--parallel", type=int, default=5, help="number of folds trained together (lower it if the GPU runs out of memory)")
    ap.add_argument("--n_steps", type=int, default=0, help="for quick tests: overrides the number of training steps")
    ap.add_argument("--save_weights", default="", help="file name pattern for saving the weights as npz (with {branch} and {group}); empty = not saved")
    ap.add_argument("--out", required=True, help="result CSV; the per-signature scores go to the .npz of the same name")
    args = ap.parse_args(argv)
    data = DualData(args.sets.split(","))
    folds = dual_folds(data.writers, args.test.split(","), args.folds, args.fold_seed)
    train = [[k for k in data.writers if k not in set(ws)] for ws in folds]
    print(f"[cv-dual] datasets {args.sets} ({len(data.writers)} writers, {len(data.x)} signatures); testing {args.test}, {args.folds} folds, "
          f"training on {min(map(len, train))}–{max(map(len, train))} writers per fold; seed {args.seed}; removed: {args.off or 'nothing'}", flush=True)
    scores = {b: v for b, v in load_dual(args.other).items() if b in DUAL_SCALE} if args.other else {}
    for branch in args.branches.split(","):
        scores[branch] = {}
        for s in range(0, args.folds, args.parallel):
            part, t0 = slice(s, s + args.parallel), time.time()
            net = {"align": AlignBranch, "habit": HabitBranch}[branch]([args.seed] * len(folds[part]), [o for o in args.off.split(",") if o])
            net.N_STEPS, net.consecutive = args.n_steps or net.N_STEPS, args.consecutive
            data.fit_scale(train[part])
            hist = train_branch(net, data, train[part], args.seed)
            t1 = time.time()
            scores[branch].update(score_branch(net, data, folds[part]))
            print(f"  {branch} folds {s + 1}–{s + len(folds[part])}: {net.n_params} parameters, loss {hist[:20].mean():.3f} → {hist[-50:].mean():.3f}, "
                  f"training {t1 - t0:.0f} s, testing {time.time() - t1:.0f} s", flush=True)
            if args.save_weights:
                np.savez(args.save_weights.format(branch=branch, group=s // args.parallel), scale=data.scale, **{k: v.numpy() for k, v in net.p.items()})
    n_genuine = {k: len(g) for k, (g, _) in data.writers.items()}
    if len(scores) == 2:
        scores["dual"] = dual_merge(scores["align"], scores["habit"], n_genuine, folds)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    keys = [k for ws in folds for k in ws]
    np.savez(args.out.replace(".csv", ".npz"), writers=np.array(["|".join(k) for k in keys]), sizes=np.array([scores[args.branches.split(",")[0]][k].shape[1] for k in keys]),
             n_genuine=np.array([n_genuine[k] for k in keys]), fold=np.repeat(np.arange(args.folds), [len(ws) for ws in folds]),
             **{b: np.concatenate([v[k] for k in keys], 1) for b, v in scores.items()})
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["branch", "set", "draw", "EER_mean", "EER_fold_std", "ACC_mean"])
        for b, v in scores.items():
            table = dual_fold_table(v, n_genuine, folds)
            for (name, draw), q in table.items():
                w.writerow([b, name, draw, f"{q[:, 0].mean():.4f}", f"{q[:, 0].std():.4f}", f"{q[:, 1].mean():.4f}"])
            for name in dict.fromkeys(n for n, _ in table):
                m = {d: table[name, d].mean(0) for d in DRAWS}
                print(f"  {b:5s} {name:3s} spread EER {m['spread'][0]:5.2f}, ACC {m['spread'][1]:.1f} | 4 random draws {np.mean([m[f'random{i}'][0] for i in range(1, 5)]):5.2f} | earliest five {m['earliest5'][0]:5.2f}")
    print(f"saved {args.out}")


def train_dual_main(argv):
    """Deployment training: one model trained on all writers (nobody is left for testing, so no accuracy is reported here; see cv-dual on the same datasets).

    The fusion scales and the thresholds come from the out-of-fold scores given by --cv; the thresholds use the earliest-five enrolment, because a real user
    signs five times in a row."""
    ap = argparse.ArgumentParser(prog="sigver.py train-dual", description=train_dual_main.__doc__)
    ap.add_argument("--sets", default=",".join(DUAL_SETS))
    ap.add_argument("--cv", required=True, help="per-signature scores (.npz) of cv-dual on the same datasets")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--skip", default="cn/U163", help="writers left out of training and of the thresholds; the default one probably has 12 mislabelled signatures (README, section 8.1)")
    ap.add_argument("--n_steps", type=int, default=0, help="for quick tests: overrides the number of training steps")
    ap.add_argument("--out", default="outputs/model/deploy_dual.npz")
    args = ap.parse_args(argv)
    data, keep = DualData(args.sets.split(",")), lambda ks: [k for k in ks if "/".join(k) not in args.skip.split(",")]
    everyone = [keep(data.writers)]
    data.fit_scale(everyone)
    out = {"sets": np.array(data.sets), "scale": data.scale.numpy()[0]}
    for branch, cls in (("align", AlignBranch), ("habit", HabitBranch)):
        net = cls([args.seed])
        net.N_STEPS = args.n_steps or net.N_STEPS
        hist = train_branch(net, data, everyone, args.seed)
        print(f"{branch}: {len(everyone[0])} writers, {net.n_params} parameters, loss {hist[:20].mean():.3f} → {hist[-50:].mean():.3f}", flush=True)
        out.update({f"{branch}/{k}": v.numpy()[0] for k, v in net.p.items()})
    cv = load_dual(args.cv)
    keys = keep(cv["n"])
    weight = {b: w / genuine_forged(cv[b], cv["n"], keys, 0)[0].std() for b, w in DUAL_WEIGHT.items()}
    g, f = genuine_forged({k: sum(w * cv[b][k] for b, w in weight.items()) for k in keys}, cv["n"], keys, DRAWS.index("earliest5"))
    out.update({f"weight_{b}": w for b, w in weight.items()})
    for far in (0.05, 0.01, 0.001):                                                         # accepted share of the forgeries -> upper limit of the score
        th = np.quantile(f, far)
        out[f"th_far{far:g}"] = th
        print(f"threshold {th:+.3f}: out-of-fold forgeries accepted {100 * (f <= th).mean():.1f} %, genuine rejected {100 * (g > th).mean():.1f} % (earliest-five enrolment, {len(keys)} writers)")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, **out)
    print(f"saved {args.out}")


# ════════════════════════════════════════════════════════════════════════════
# Command line
# ════════════════════════════════════════════════════════════════════════════
COMMANDS = {
    "build-svc": build_svc_main,
    "build-mobisig": build_mobisig_main,
    "build-strokes": build_strokes_main,
    "cv-dual": cv_dual_main,
    "train-dual": train_dual_main,
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__ + "\nCommands: " + ", ".join(COMMANDS))
    COMMANDS[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
