# -*- coding: utf-8 -*-
"""sig_dual.py - reference implementation of the dual-branch online signature verification model
(alignment branch + habit branch). Pure NumPy inference; TensorFlow is not needed.

Every step of the model is computed in float32. The code handles one user at a time: five enrolment
signatures (the templates) plus the signatures to verify.

One detail is fixed on purpose: when the pen retraces its path exactly (a turn of 180 degrees), whether the
turning angle is +pi or -pi would otherwise be decided by floating-point rounding and could differ between
machines or languages. Here it always takes the sign of the raw angle difference.

    m = Model("deploy_dual.npz")                  # trained weights
    tpl = [prepare(p) for p in enrolment]         # 5 signatures; points: [x, y, stroke start 0/1, pressure, time ms]
    scale = user_scale(tpl)                       # this user's own feature scale; kept fixed afterwards
    s, s_align, s_habit = m.score(tpl, prepare(query), scale)      # larger = more likely forged
"""
import os

import numpy as np

F = np.float32
STEPS, ENROLL = 256, 5
P_FULL = 4095.0                                   # full scale of the pressure reading (12 bits); only affects a very small constant in the global quantities
MIN_STROKE = 2                                    # strokes with fewer points are dropped: a single tap is recorded as an isolated point
DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "model", "deploy_dual.npz")


# ---- signature -> features ----
def feature13(x, y, p):
    """(points,) x 3 -> (256, 13) = [X, Y, P, dX, dY, dP, ddX, ddY, speed, acceleration, cos, sin, curvature]: resampled to 256 steps along the point sequence; pressure standardised per signature."""
    if len(x) < 2:
        x, y, p = (np.repeat(v, 2) for v in (x, y, p))
    old, new = np.linspace(0.0, 1.0, len(x)), np.linspace(0.0, 1.0, STEPS)
    xy = np.stack([np.interp(new, old, x), np.interp(new, old, y)], 1).astype(F)
    pr = np.interp(new, old, p)[:, None].astype(F)
    pr = ((pr - float(pr.mean())) / (float(pr.std()) + 1e-6)).astype(F)
    d1 = np.diff(xy, axis=0, prepend=xy[:1])
    d2 = np.diff(d1, axis=0, prepend=d1[:1])
    v, a = np.sqrt((d1 * d1).sum(1)), np.sqrt((d2 * d2).sum(1))
    kappa = np.clip((d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / (v ** 3 + 1e-6), -10.0, 10.0)
    kin = np.stack([v, a, d1[:, 0] / (v + 1e-6), d1[:, 1] / (v + 1e-6), kappa], 1)
    return np.concatenate([xy, pr, d1, np.diff(pr, axis=0, prepend=pr[:1]), d2, kin], 1).astype(F)


def _arc_axis(x, y):
    """Cumulative arc length along the trajectory (bounding-box diagonal = 1), plus a tiny increasing term so that points that stay in place can still be interpolated."""
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))] / (np.hypot(np.ptp(x), np.ptp(y)) + 1e-6)
    return s + np.arange(len(s)) * 1e-7


def _at_least_3(a):
    if len(a) >= 3:
        return a
    a = np.repeat(a if len(a) else np.zeros((1, 5)), 3, 0)
    a[:, 3] += np.arange(len(a)) * 10
    return a


def arc_feature(a):
    """(points, 5) = [x, y, pressure, time ms, stroke index] -> (256, 7) arc-length features: [sin theta, cos theta, turning angle, log step time, its change, pressure (standardised per signature), pen just lifted]."""
    a = _at_least_3(a)
    x, y, p, t, run = a.T
    s = _arc_axis(x, y)
    g = np.linspace(0, s[-1], STEPS + 1)
    X, Y, P, T = (np.interp(g, s, v) for v in (x, y, p, t))
    dx, dy = np.diff(X), np.diff(Y)
    step = np.hypot(dx, dy) + 1e-9
    th = np.arctan2(dy, dx)
    d = np.diff(th, prepend=th[0])
    turn = np.where(np.abs(np.abs(d) - np.pi) < 1e-6, np.copysign(np.pi, d), np.angle(np.exp(1j * d)))     # exact reversal: the sign follows d (see the module docstring)
    dt = np.maximum(np.diff(T), 1e-2)
    ldt = np.clip(np.log(dt / np.median(dt)), -3, 3)
    P = (P[1:] - P[1:].mean()) / (P[1:].std() + 1e-6)
    i = np.clip(np.searchsorted(s, g[1:]), 1, len(a) - 1)
    f = np.stack([dy / step, dx / step, turn, ldt, np.diff(ldt, prepend=ldt[0]), P, run[i] != run[i - 1]], 1)
    return f.clip(-6, 6).astype(F)


def global_feature(a):
    """(points, 5) -> 7 global quantities: log total time, mean and standard deviation of the log step time, log mean pressure, log standard deviation of pressure, log ink length, log coefficient of variation of pressure."""
    a = _at_least_3(a)
    x, y, p, t, _ = a.T
    s = _arc_axis(x, y)
    g = np.linspace(0, s[-1], STEPS + 1)
    ldt = np.log(np.maximum(np.diff(np.interp(g, s, t)), 1e-2))
    P = np.interp(g, s, p)[1:]
    m, d = P.mean(), P.std()
    return np.array([np.log(t[-1] - t[0] + 1), ldt.mean(), ldt.std(), np.log(m + 1e-3), np.log(d + 1e-3),
                     np.log(np.hypot(np.diff(x), np.diff(y)).sum() + 1e-6), np.log(d / (m + 1e-3) + 1e-3)], F)


def prepare(pts, min_stroke=MIN_STROKE):
    """One signature [[x, y, stroke start 0/1, pressure, time ms], ...] -> the four inputs of the model:
    x (256, 13) in raw units with X/Y centred | dur log total duration | arc (256, 7) | glob (7,). Strokes with fewer than min_stroke points are removed first (if that would remove everything, nothing is removed)."""
    a = np.asarray(pts, np.float64)
    run = np.cumsum(a[:, 2] > 0)
    keep = np.bincount(run)[run] >= min_stroke
    a = a[keep] if keep.any() else a
    x = feature13(a[:, 0].astype(F), a[:, 1].astype(F), a[:, 3].astype(F))
    x[:, :2] -= x[:, :2].mean(0)
    strokes = np.stack([a[:, 0], a[:, 1], a[:, 3] / P_FULL, a[:, 4] - a[0, 4], np.cumsum(a[:, 2] > 0)], 1)
    return {"x": x, "dur": F(np.log(max(a[-1, 4] - a[0, 4], 1.0))), "arc": arc_feature(strokes), "glob": global_feature(strokes)}


def user_scale(sigs):
    """The first 5 enrolment signatures (results of prepare) -> (mean, standard deviation) of the 13 features: the alignment branch uses them to express the features in this writer's own units, so a new device needs no recalibration."""
    v = np.stack([s["x"] for s in sigs])
    return v.mean((0, 1)), v.std((0, 1)) + F(1e-6)


# ---- model ----
def _relu(x):
    return np.maximum(x, 0)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _softplus(x):
    return np.logaddexp(x, 0)


def _softmax(x, axis):
    e = np.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


def _clip8(x):
    return np.clip(x, -8.0, 8.0)


def _nearest2(a):
    """Mean of the two smallest values along the last axis."""
    return np.sort(a, -1)[..., :2].mean(-1)


class Model:
    """The dual-branch model. z = path of an npz file, or a mapping {"align/name", "habit/name", "weight_align", "weight_habit": array}."""

    def __init__(self, z=DEFAULT):
        z = dict(np.load(z)) if isinstance(z, str) else z
        self.a = {k[6:]: np.asarray(v, F) for k, v in z.items() if k.startswith("align/")}
        self.h = {k[6:]: np.asarray(v, F) for k, v in z.items() if k.startswith("habit/")}
        self.weight = F(z["weight_align"]), F(z["weight_habit"])
        t = np.arange(128)[:, None]
        self.position = np.exp(-((t - ((np.arange(64) + 0.5) * 2 - 0.5)) / 2) ** 2 / 2).astype(F)     # 64 Gaussian bumps = "how far along the signature"
        box = (np.abs(t - np.arange(128)) <= 8).astype(F)
        self.box = box / box.sum(1, keepdims=True)                                                     # 17-step moving average

    @staticmethod
    def conv(p, name, x, k, stride=1, dilation=1, pad="constant"):
        """1-D convolution along the second-to-last axis (time): the k neighbours of each step are concatenated into one row, then multiplied by the weights."""
        r, n = dilation * (k // 2), x.shape[-2]
        q = np.pad(x, [(0, 0)] * (x.ndim - 2) + [(r, r), (0, 0)], mode=pad)
        y = np.concatenate([q[..., i * dilation:i * dilation + n:stride, :] for i in range(k)], -1) @ p[name]
        return y + p[name + "_b"] if name + "_b" in p else y

    def align(self, x, dur):
        """x (5+Q, 128, 13) standardised features (the first 5 are the templates), dur (5+Q,) log durations -> (Q,) scores."""
        p, J, T, n = self.a, len(x), x.shape[1], x.shape[2]
        t = np.arange(T, dtype=F) / T
        # steps 1-2: comparison features, then alignment attention (which query steps each template step is matched to)
        e = self.conv(p, "phi", x, 7, pad="symmetric")
        eq = e[:ENROLL]
        dist = (eq * eq).sum(-1)[None, :, :, None] + (e * e).sum(-1)[:, None, None, :] - 2 * np.einsum("jsd,itd->jits", e, eq)
        att = _softmax(-dist * np.exp(p["sharp"]) - ((t[None] - t[:, None]) / np.exp(p["window"])) ** 2, -1)
        ts = np.broadcast_to(t[:, None], (J, T, 1))
        al = np.einsum("jits,jsc->jitc", att, np.concatenate([x, x * x, ts, ts * ts], -1))
        m1, m2, pos, pos2 = al[..., :n], al[..., n:2 * n], al[..., -2], al[..., -1]
        q = x[None, :ENROLL]
        signed = np.clip(m1 - q, -4, 4)
        rms = np.clip(np.sqrt(_relu(m2 - 2 * q * m1 + q * q) + F(1e-4)), 0, 4)
        h = T // 16                                                                                    # local speed is measured over 8 steps on each side
        hi, lo = np.minimum(np.arange(T) + h, T - 1), np.maximum(np.arange(T) - h, 0)
        rate = (pos[..., hi] - pos[..., lo]) / ((hi - lo) / T).astype(F)
        slow = np.clip(np.log(np.clip(rate, 0.1, 10)) + (dur[:, None] - dur[None, :ENROLL])[..., None], -2.5, 2.5)
        blur, shift = 10 * np.sqrt(_relu(pos2 - pos * pos) + F(1e-6)), 5 * (pos - t)
        f = np.concatenate([signed, rms, np.stack([np.abs(slow), _relu(slow), blur, np.abs(shift), slow], -1)], -1)
        f = f.reshape(J, ENROLL, 32, T // 32, -1).mean(3)                                              # step 3, the difference map: averaged over 4 steps, 32 segments
        # step 4, local personalisation: the difference in a segment / how much this template usually differs from the other enrolment signatures there
        a = f[..., n:2 * n + 4]
        own = a[:ENROLL] * (1 - np.eye(ENROLL, dtype=F))[:, :, None, None]
        total = own.sum(0, keepdims=True)
        usual = np.concatenate([(total - own) / (ENROLL - 2), np.repeat(total / (ENROLL - 1), J - ENROLL, 0)], 0)
        f = np.concatenate([f, np.log((a + F(0.05)) / (usual + F(0.05)))], -1)
        # step 5: small CNN + unidirectional LSTM, then attention pooling into 8 kinds of evidence
        v = _relu(self.conv(p, "c2", _relu(self.conv(p, "c1", f.reshape(J * ENROLL, 32, -1), 3)), 3))
        zs, hid, cell, out = v @ p["lstm"] + p["lstm_b"], np.zeros((len(v), 24), F), np.zeros((len(v), 24), F), []
        for s in range(zs.shape[1]):
            i, fg, g, o = np.split(zs[:, s] + hid @ p["lstm_u"], 4, -1)
            cell = _sigmoid(fg) * cell + _sigmoid(i) * np.tanh(g)
            hid = _sigmoid(o) * np.tanh(cell)
            out.append(hid)
        v = np.stack(out, 1)
        ev = (_softmax(v @ p["att"] + p["att_b"], 1) * _softplus(v @ p["ev"] + p["ev_b"])).sum(1)
        # step 6, enrolment calibration: per kind of evidence take the 2 most similar templates, then compare with the mean and spread among the 5 enrolment signatures
        ev = ev.reshape(J, ENROLL, 8).transpose(0, 2, 1)
        own = _nearest2(ev[:ENROLL] + F(1e6) * np.eye(ENROLL, dtype=F)[:, None])
        d = _nearest2(ev[ENROLL:]) + F(0.02)
        mu, sd = own.mean(0, keepdims=True) + F(0.02), own.std(0, keepdims=True)
        one = np.ones_like(d)
        return np.concatenate([_relu(np.log(d / mu)), np.log(mu) * one, sd / mu * one], -1) @ p["out"] + p["bias"]

    def smooth(self, v):
        return np.einsum("ts,...sd->...td", self.box, v)

    def habit(self, arc, glob):
        """arc (5+Q, 256, 7) arc-length features, glob (5+Q, 7) global quantities (the first 5 are the templates) -> (Q,) scores."""
        p, c, E = self.h, self.conv, ENROLL
        shape, dyn = arc[..., :3], arc[..., 3:]
        s = _relu(c(p, "s1", shape, 7, stride=2))                                                      # shape trunk, 256 -> 128 steps
        s = c(p, "s4", _relu(c(p, "s3", _relu(c(p, "s2", s, 5)), 5, dilation=2)), 5, dilation=4)
        d = c(p, "d2", _relu(c(p, "d1", dyn, 5)), 5, stride=2)                                         # dynamics
        k = c(p, "c2", _relu(c(p, "c1", shape, 5)), 5, stride=2)                                       # shape code
        R = np.concatenate([np.ones_like(s[..., :1]), s, np.broadcast_to(self.position, (*s.shape[:-1], 64))], -1)   # 97 regressors
        # enrolment: closed-form ridge regression, how this writer differs from the average writer
        Re, Ye = R[:E].reshape(-1, R.shape[-1]), d[:E].reshape(-1, d.shape[-1])
        A = Re.T @ Re / F(len(Re)) + np.diag(np.repeat(np.exp(p["lam"]), (1, 32, 64)))
        L = np.linalg.cholesky(A)
        own = p["pop"] + np.linalg.solve(L.T, np.linalg.solve(L, Re.T @ (Ye - Re @ p["pop"]) / F(len(Re))))
        err = (Ye - Re @ own).reshape(E, -1, d.shape[-1])
        sd = np.sqrt(self.smooth((err * err).mean(0)) + np.exp(p["noise_own"]))
        km = k[:E].mean(0)
        kv = self.smooth(((k[:E] - km) ** 2).sum(0) / (E - 1)) + np.exp(p["noise_shape"])
        # verification: at each position, are the dynamics closer to the writer's own habit or to a copier?
        R, d, k = R[E:], d[E:], k[E:]
        y_own, y_cop, log_sc = R @ own, R @ p["copy"], p["noise_copy"] / 2
        z_own, z_cop = _clip8((d - y_own) / sd), _clip8((d - y_cop) * np.exp(-log_sc))
        llr = _clip8((z_cop ** 2 - z_own ** 2) / 2 + log_sc - np.log(sd))
        u = (y_own - y_cop) / sd
        num, den = ((d - y_cop) / sd * u).sum(-1, keepdims=True), (u * u).sum(-1, keepdims=True)
        ridge = _softplus(p["mix_ridge"])
        mix = np.clip(self.smooth(num) / (self.smooth(den) + ridge), -3, 3)
        z_shape = _clip8((k - km) / np.sqrt(kv))
        ev = [z_own, z_cop, llr, z_shape, np.log1p(z_shape ** 2), mix, np.log1p(self.smooth(den)), llr.mean(-1, keepdims=True),
              np.broadcast_to(np.log(sd).mean(-1, keepdims=True), (*d.shape[:-1], 1))]
        h = _relu(c(p, "r2", _relu(c(p, "r1", np.concatenate(ev, -1), 5)), 5))
        mu = glob[:E].mean(0, keepdims=True)
        sg = np.sqrt(((glob[:E] - mu) ** 2).sum(0, keepdims=True) / (E - 1) + F(0.0025))
        z = _clip8((glob[E:] - mu) / sg)
        x = [h.mean(1), h.max(1), mix.mean(1), mix.min(1), mix.max(1), np.sqrt(mix.var(1) + F(1e-6)),
             np.clip(num.mean(1) / (den.mean(1) + ridge), -3, 3), np.log1p(den.mean(1)),
             z, np.abs(z), np.broadcast_to(np.log(sg), z.shape), _clip8(glob[E:] - mu)]
        return (_relu(np.concatenate(x, -1) @ p["h1"] + p["h1_b"]) @ p["h2"] + p["h2_b"])[..., 0]

    def score(self, tpl, q, scale):
        """tpl = 5 templates, q = one signature to verify (both are results of prepare), scale = user_scale(first 5 enrolment signatures) -> (combined score, alignment, habit); larger = more likely forged."""
        sigs = [*tpl, q]
        x = np.clip((np.stack([s["x"] for s in sigs]) - scale[0]) / scale[1], -2, 2).reshape(len(sigs), STEPS // 2, 2, -1).mean(2)
        a = float(self.align(x, np.array([s["dur"] for s in sigs], F))[0])
        h = float(self.habit(np.stack([s["arc"] for s in sigs]), np.stack([s["glob"] for s in sigs]))[0])
        return float(self.weight[0]) * a + float(self.weight[1]) * h, a, h
