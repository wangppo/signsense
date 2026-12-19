# -*- coding: utf-8 -*-
"""build_online_generic.py - convert an online signature dataset to the 13-feature x 256-step format of sigver.py.

A preset (--dataset) holds the file layout of one dataset. sigcomp11 and signeeg are the ones used in this work (README, section 10);
the mcyt and deepsign presets have not been run on the real data. Every dataset needs its own --uid_base, so that the writer ids do
not collide (MOBISIG uses U1..U83).
"""
import argparse, glob, hashlib, json, os, re
import numpy as np
import sigver as SV

DATASET_PRESETS = {
    "mcyt": dict(
        skip_header=0, xcol=0, ycol=1, pcol=2,
        uid_re=r"(\d{4})", gen_pat=r"[0-9]v", frg_pat=r"[0-9]f",
        match_path=False, uid_base=1000, delimiter="whitespace", file_glob="**/*.txt",
    ),
    "deepsign": dict(
        skip_header=1, xcol=0, ycol=1, pcol=6,
        uid_re=r"[uU](\d+)", gen_pat=r"_g", frg_pat=r"_f|_s",
        match_path=True, uid_base=3000, delimiter="whitespace", file_glob="**/*.txt",
    ),
    "sigcomp11": dict(
        skip_header=0, xcol=0, ycol=1, pcol=2,
        uid_re=(r"Genuine/(\d{3})_\d+\.HWR$|Forgeries/\d{4}(\d{3})_\d+\.HWR$"
                r"|Forgeries/\d{3}_(\d{3})_\d+\.HWR$|/(\d{3})/\d{2}_[\d_]+\.HWR$"),
        gen_pat="", frg_pat=r"Forgeries/|/\d{2}_(\d{7}|\d{3}_\d{3})\.HWR$",
        match_path=True, uid_base=83, delimiter="whitespace", file_glob="**/Dutch/**/*.HWR",
    ),
    "signeeg": dict(
        skip_header=2, xcol=3, ycol=4, pcol=6,
        uid_re=r"/(\d{15})/(?:Genuine|Forged)/", gen_pat="", frg_pat=r"/Forged/",
        match_path=True, uid_base=172, delimiter=",", uid_rank=True, file_glob="**/*.csv", tcol=5,
    ),
}

_FALLBACK = dict(
    skip_header=1, xcol=0, ycol=1, pcol=2,
    uid_re=r"[uU](\d+)", gen_pat="", frg_pat="",
    match_path=False, uid_base=0, delimiter="whitespace",
    file_glob="**/*.txt", uid_rank=False, tcol=None,
)


def _raw_uid(m):
    return int(next(g for g in m.groups() if g))


def resolve_dataset_flags(args):
    if args.dataset and args.dataset not in DATASET_PRESETS:
        raise SystemExit(f"[error] unknown --dataset {args.dataset!r} (available: {', '.join(DATASET_PRESETS)})")
    preset = DATASET_PRESETS.get(args.dataset, {}) if args.dataset else {}
    for k, fb in _FALLBACK.items():
        if getattr(args, k, None) is None:
            setattr(args, k, preset.get(k, fb))
    return args


def _raw_xyp(path, delimiter, skip_header, xcol, ycol, pcol):
    if os.path.getsize(path) == 0:
        return None
    deli = None if delimiter == "whitespace" else delimiter
    arr = np.genfromtxt(path, delimiter=deli, skip_header=skip_header, dtype=np.float64, comments=None)
    if arr.size == 0:
        return None
    if arr.ndim == 1:
        arr = arr[None, :]
    if max(xcol, ycol, pcol) >= arr.shape[1]:
        raise ValueError(f"{path}: only {arr.shape[1]} columns (x={xcol},y={ycol},p={pcol})")
    return arr[:, xcol], arr[:, ycol], arr[:, pcol]


def feature_from_file(path, delimiter, skip_header, xcol, ycol, pcol, seen=None):
    """One file -> features; empty and all-NaN files are skipped; with seen (a set), exact duplicates of (X, Y, P) are dropped."""
    raw = _raw_xyp(path, delimiter, skip_header, xcol, ycol, pcol)
    if raw is None:
        return None
    X, Y, P = raw
    ok = ~(np.isnan(X) | np.isnan(Y) | np.isnan(P))
    if not ok.any():
        return None
    x, y, p = X[ok], Y[ok], P[ok]
    if seen is not None:
        h = hashlib.blake2b(digest_size=16)
        h.update(x.tobytes()); h.update(y.tobytes()); h.update(p.tobytes())
        dig = h.digest()
        if dig in seen:
            return None
        seen.add(dig)
    return SV.feature_from_xyp(x, y, p)


def strokes_from_file(path, args):
    """The same file -> (strokes packed by SV.pack_strokes, duration, signature number). Column 2 equal to 0 = pen in the air (the pressure in SigComp, Btn in
    SignEEG); without a time column a fixed 200 Hz is assumed."""
    a = np.genfromtxt(path, delimiter=None if args.delimiter == "whitespace" else args.delimiter, skip_header=args.skip_header,
                      dtype=np.float64, comments=None, ndmin=2)
    t = np.arange(len(a)) * 5.0 if args.tcol is None else a[:, args.tcol]
    return SV.pack_strokes(a[:, args.xcol], a[:, args.ycol], a[:, args.pcol], t, a[:, 2] == 0, 15), len(a), SV.sign_no(path)


def collect(args, strokes=None):
    """-> (features, labels); if strokes is a list, the strokes_from_file result of every signature is appended to it in the same order."""
    uid_re = re.compile(args.uid_re)
    gen_re = re.compile(args.gen_pat) if args.gen_pat else None
    frg_re = re.compile(args.frg_pat) if args.frg_pat else None
    files = sorted(glob.glob(os.path.join(args.src, args.file_glob), recursive=True))
    if not files:
        raise SystemExit(f"[error] {args.src}/{args.file_glob} matches no file")
    # paths are matched with '/', so that the preset patterns also work with Windows backslashes
    keys = [p.replace("\\", "/") if args.match_path else os.path.basename(p) for p in files]
    rank = ({v: i + 1 for i, v in enumerate(sorted({_raw_uid(m) for m in map(uid_re.search, keys) if m}))}
            if args.uid_rank else None)

    Xa, ya, n_skip = [], [], 0
    seen_uids, seen_raw = set(), set()
    for p, key in zip(files, keys):
        m = uid_re.search(key)
        if not m:
            n_skip += 1
            continue
        raw_uid = _raw_uid(m)
        uid = args.uid_base + (rank[raw_uid] if rank else raw_uid)
        is_fake = bool(frg_re.search(key)) if (frg_re and frg_re.search(key)) else (
            not bool(gen_re.search(key)) if gen_re else False)
        try:
            feat = feature_from_file(p, args.delimiter, args.skip_header,
                                     args.xcol, args.ycol, args.pcol, seen_raw)
        except Exception as e:
            print(f"  [skip] {os.path.basename(p)}: {e}")
            n_skip += 1
            continue
        if feat is None:
            n_skip += 1
            continue
        if strokes is not None:
            strokes.append(strokes_from_file(p, args))
        Xa.append(feat.astype(np.float32, copy=False))
        ya.append(f"fake_U{uid}" if is_fake else f"U{uid}")
        seen_uids.add(uid)

    if not Xa:
        raise SystemExit("[error] no valid sample after parsing - check the column indices, skip_header and the patterns")
    print(f"[collect] files {len(files)} | valid {len(Xa)} | skipped {n_skip} | writers {len(seen_uids)}")
    return np.stack(Xa), np.array(ya, dtype=object)


def inspect(path):
    print(f"=== inspect {path} ===")
    with open(path, "r", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= 6:
                break
            print(f"  line{i}: {line.rstrip()[:120]}")
    for deli, nm in [(None, "whitespace"), (",", "comma"), ("\t", "tab")]:
        try:
            a = np.genfromtxt(path, delimiter=deli, skip_header=1, dtype=np.float64, comments=None)
            if a.ndim == 2:
                print(f"  [{nm}] skip_header=1 → shape {a.shape} (columns={a.shape[1]})")
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inspect", metavar="FILE", help="show the format of one file")
    ap.add_argument("--src", help="root folder of the dataset")
    ap.add_argument("--out", default="derived/data_extra_256")
    ap.add_argument("--dataset", choices=sorted(DATASET_PRESETS),
                    help=f"use a preset ({'/'.join(sorted(DATASET_PRESETS))}); explicit flags take precedence")
    ap.add_argument("--file_glob", default=None)
    ap.add_argument("--delimiter", default=None)
    ap.add_argument("--skip_header", type=int, default=None)
    ap.add_argument("--xcol", type=int, default=None)
    ap.add_argument("--ycol", type=int, default=None)
    ap.add_argument("--pcol", type=int, default=None)
    ap.add_argument("--uid_re", default=None)
    ap.add_argument("--uid_rank", action="store_true", default=None)
    ap.add_argument("--gen_pat", default=None)
    ap.add_argument("--frg_pat", default=None)
    ap.add_argument("--match_path", action="store_true", default=None)
    ap.add_argument("--uid_base", type=int, default=None)
    ap.add_argument("--tcol", type=int, default=None, help="time column (ms); empty = a fixed 200 Hz")
    ap.add_argument("--strokes", action="store_true", help="only add strokes.npz (used by the habit branch) to an --out folder that is already built; the features are not rewritten")
    ap.add_argument("--kin", action="store_true")
    ap.add_argument("--arclen", action="store_true")
    ap.add_argument("--smooth", action="store_true")
    ap.add_argument("--smooth_win", type=int, default=SV.SMOOTH_WIN)
    ap.add_argument("--zero_pdp", action="store_true")
    ap.add_argument("--presnorm", action="store_true")
    ap.add_argument("--xy_center_scale", action="store_true",
                    help="scale X and Y by their standard deviation after centring each signature (SigComp stores whole-page coordinates; otherwise the shape would be only about 0.1 sigma)")
    args = ap.parse_args()

    if args.inspect:
        inspect(args.inspect)
        return
    if not args.src:
        ap.error("--src is required (or --inspect FILE)")

    resolve_dataset_flags(args)
    SV.USE_KIN, SV.USE_ARCLEN, SV.USE_SMOOTH, SV.SMOOTH_WIN = args.kin, args.arclen, args.smooth, args.smooth_win
    SV.ZERO_PDP, SV.PRESNORM = args.zero_pdp, args.presnorm

    if args.strokes:
        rows = []
        _, y = collect(args, rows)
        assert (y == np.load(os.path.join(args.out, "ytr_all_str.npy"), allow_pickle=True)).all(), "the order differs from the features already built"
        SV.save_strokes(args.out, rows)
        return
    Xall, yall = collect(args)
    real_mask = np.array([not str(l).startswith("fake_") for l in yall])
    n_users = len({str(l) for l in yall[real_mask]})
    print(f"[{os.path.basename(args.out)}] users {n_users} | genuine {int(real_mask.sum())} "
          f"| forgery {int((~real_mask).sum())} | seq {Xall.shape}")

    # the statistics are accumulated in float64 and the data standardised in place, to avoid extra copies
    mean_ = Xall[real_mask].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    scale_ = Xall[real_mask].std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    if args.xy_center_scale:
        xy = Xall[real_mask][:, :, :2]
        scale_[:2] = (xy - xy.mean(axis=1, keepdims=True)).std(axis=(0, 1), dtype=np.float64)
    scale_[scale_ == 0] = 1.0
    Xall -= mean_
    Xall /= scale_

    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "scaler_extra.npz"), mean_=mean_, scale_=scale_)
    np.save(os.path.join(args.out, "Xtr_all.npy"), Xall)
    np.save(os.path.join(args.out, "ytr_all_str.npy"), yall)
    np.save(os.path.join(args.out, "Xtr.npy"), Xall[real_mask])
    np.save(os.path.join(args.out, "ytr_str.npy"), yall[real_mask])
    meta = {
        "TARGET_TIMESTEPS": SV.STEPS,
        "SOURCE": os.path.basename(args.src.rstrip("/\\")),
        "DIM": int(Xall.shape[2]),
        "N_USERS": int(n_users),
        "UID_BASE": args.uid_base,
    }
    with open(os.path.join(args.out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[done] -> {args.out}  dim={Xall.shape[2]}  mean={np.round(mean_, 2)}")


if __name__ == "__main__":
    main()
