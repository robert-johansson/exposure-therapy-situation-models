#!/usr/bin/env python3
"""Goal-directed situation models: exact computation and alternative forms.

Two purposes (Supplementary Material, Section 8.5).

1. A check on gdsm.py. The posterior over groupings of occasions is computed
   exactly here instead of with a particle filter. When every learning occasion
   has the same setting and a harmless outcome, a grouping is summarised
   without loss by (occasions credited to the feared situation, sizes of the
   new situations), because every quantity the model needs depends only on
   these counts. The forward recursion merges groupings with the same summary.
   Groupings below 1e-10 are dropped (a few millionths of probability in
   total), so the results are deterministic and free of sampling noise.

2. The same simulations under alternative forms, to show which results depend
   on choices of form that the sketch leaves open.

Forms of the learning model (the defaults are the model of gdsm.py)
  setting="prototype"  a situation reproduces each typical feature with
                       probability r, fixed when the situation is founded.
  setting="counts"     each situation predicts features from its own counts
                       (Anderson, 1991; Garrett, Allan and Daw, 2023). A
                       situation with few occasions predicts settings broadly
                       and sharpens with experience. kappa = 20/3 gives the
                       feared situation r = 0.8 at N0 = 20, so that only new
                       situations differ from the default.
  expectancy="delta"   fixed learning rate eta.
  expectancy="beta"    each expectancy is a Beta count with forgetting lam per
                       credited occasion. Its learning rate falls with the
                       evidence behind it and tends to 1 - lam (= eta). n_old
                       is the evidence behind the feared expectancy.
  prior_new="fixed"    a situation that has just been founded expects harm
                       with probability p0.
  prior_new="learned"  it starts from the count-weighted mean expectancy of
                       the known situations, shrunk toward one half by alpha.

Forms of the readout under time pressure (learning is the default model)
  anchor       gdsm.py: anchoring and adjustment. Retrieval starts at a
               situation drawn in proportion to strength and takes a few
               Metropolis-Hastings steps toward the posterior, proposing in
               proportion to strength.
  anchor_cued  as anchor, but accessibility is strength times the likelihood
               of the present setting, so that the setting selects what comes
               to mind first.
  tilt         weights ~ posterior**tau * strength**(1 - tau), the form used in
               the first version of the sketch.
  cue_prior    strength replaces frequency in the prior and the evidence from
               the setting is kept: weights ~ N**tau * s**(1 - tau) * P(c | k).

    python3 gdsm_alt.py              # check against ../figures/data, then the alternatives
    python3 gdsm_alt.py --out DIR    # also writes the tables as .dat files to DIR

Requires only NumPy and runs in about fifteen seconds.
"""

import argparse
import os
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "figures", "data")

F = 6
FEARED = (1,) * F
MAX_STATES = 4000


def ctx(d):
    """A setting that differs from the feared one in its first d features."""
    return tuple([0] * d + [1] * (F - d))


@dataclass(frozen=True)
class Params:
    alpha: float = 1.0
    N0: float = 20.0
    r: float = 0.8
    eta: float = 0.2
    p0: float = 0.5
    beta: float = 5.0
    V: float = 10.0
    b: float = 1.0
    steps: int = 4          # adjustment steps under time pressure (anchor forms)
    tau: float = 0.3        # share of the inference completed (tilt and cue_prior)
    s0: float = 60.0
    s_min: float = 0.01
    setting: str = "prototype"
    kappa: float = 20.0 / 3.0
    expectancy: str = "delta"
    lam: float = 0.8
    n_old: float = 2.0
    n_new: float = 2.0
    prior_new: str = "fixed"


class Course:
    """Exact posterior over groupings for a run of harmless approaches."""

    def __init__(self, P, w_old, setting):
        self.P, self.w_old, self.c_course = P, w_old, tuple(setting)
        if P.prior_new == "learned":
            self.p_new = (P.N0 * w_old + P.alpha * 0.5) / (P.N0 + P.alpha)
        else:
            self.p_new = P.p0
        self.dist = {(0, ()): 1.0}
        self.n_trials = 0

    # -- expectancy after n credited harmless occasions ----------------------
    def _w(self, w0, n_prior, n):
        P = self.P
        if P.expectancy == "delta":
            return w0 * (1.0 - P.eta) ** n
        a0, b0 = w0 * n_prior, (1.0 - w0) * n_prior
        g = P.lam ** n
        extra = n if P.lam == 1.0 else (1.0 - g) / (1.0 - P.lam)
        a, b = g * a0, g * b0 + extra
        return a / (a + b)

    @lru_cache(maxsize=None)
    def w_old_after(self, n0):
        return self._w(self.w_old, self.P.n_old, n0)

    @lru_cache(maxsize=None)
    def w_new_after(self, m):
        return self._w(self.p_new, self.P.n_new, m)

    # -- likelihood of a setting ---------------------------------------------
    @lru_cache(maxsize=None)
    def lik_old(self, n0, c):
        P = self.P
        if P.setting == "prototype":
            k = sum(x == y for x, y in zip(FEARED, c))
            return P.r ** k * (1 - P.r) ** (F - k)
        tot = P.N0 + n0 + 2 * P.kappa
        L = 1.0
        for f in range(F):
            cnt = (P.N0 if c[f] == 1 else 0.0) + (n0 if c[f] == self.c_course[f] else 0.0)
            L *= (cnt + P.kappa) / tot
        return L

    @lru_cache(maxsize=None)
    def lik_new(self, m, c):
        P = self.P
        k = sum(x == y for x, y in zip(self.c_course, c))
        if P.setting == "prototype":
            return P.r ** k * (1 - P.r) ** (F - k)
        tot = m + 2 * P.kappa
        return ((m + P.kappa) / tot) ** k * (P.kappa / tot) ** (F - k)

    # -- one harmless approach in the course setting ---------------------------
    def step(self):
        P, c = self.P, self.c_course
        out = defaultdict(float)
        lik_brand = P.alpha * 0.5 ** F * (1.0 - self.p_new)
        for (n0, sizes), pr in self.dist.items():
            Z = P.N0 + n0 + sum(sizes) + P.alpha
            j0 = (P.N0 + n0) * self.lik_old(n0, c) * (1.0 - self.w_old_after(n0))
            out[(n0 + 1, sizes)] += pr * j0 / Z
            for j, m in enumerate(sizes):
                jm = m * self.lik_new(m, c) * (1.0 - self.w_new_after(m))
                ns = list(sizes)
                ns[j] += 1
                out[(n0, tuple(sorted(ns, reverse=True)))] += pr * jm / Z
            out[(n0, tuple(sorted(sizes + (1,), reverse=True)))] += pr * lik_brand / Z
        tot = sum(out.values())
        kept = sorted(((v / tot, k) for k, v in out.items() if v / tot > 1e-10), reverse=True)
        kept = kept[:MAX_STATES]
        z = sum(v for v, _ in kept)
        self.dist = {k: v / z for v, k in kept}
        self.n_trials += 1

    def run(self, n):
        for _ in range(n):
            self.step()
        return self

    # -- summaries ---------------------------------------------------------------
    def credited_share(self, n):
        return sum(pr * n0 for (n0, _), pr in self.dist.items()) / n

    def mean_w_old(self):
        return sum(pr * self.w_old_after(n0) for (n0, _), pr in self.dist.items())

    # -- readout at test (nothing is learned) ------------------------------------
    def readout(self, c, steps=(1, 2, 4, 8), s0=None):
        """Expectancy of harm in setting c: with time, and under time pressure
        in each form. Keys ("anchor", m) and ("anchor_cued", m) give the anchor
        forms after m adjustment steps."""
        P = self.P
        s0 = P.s0 if s0 is None else s0
        c = tuple(c)
        acc = defaultdict(float)
        for (n0, sizes), pr in self.dist.items():
            N = np.array([P.N0 + n0, *sizes, P.alpha], float)
            L = np.array([self.lik_old(n0, c), *[self.lik_new(m, c) for m in sizes], 0.5 ** F])
            w = np.array([self.w_old_after(n0), *[self.w_new_after(m) for m in sizes], self.p_new])
            s = np.array([s0 + n0, *sizes, P.s_min], float)
            post = N * L
            post /= post.sum()
            acc["leisure"] += pr * post @ w
            acc["post_old"] += pr * post[0]
            t = post ** P.tau * s ** (1 - P.tau)
            acc["tilt"] += pr * (t / t.sum()) @ w
            t = N ** P.tau * s ** (1 - P.tau) * L
            acc["cue_prior"] += pr * (t / t.sum()) @ w
            for m in steps:
                acc[("anchor", m)] += pr * anchor_adjust(post, s, m) @ w
                acc[("anchor_cued", m)] += pr * anchor_adjust(post, s * L, m) @ w
        return dict(acc)


def anchor_adjust(post, access, m):
    """Weights on the situations after m Metropolis-Hastings steps toward the
    posterior, started at, and proposing from, accessibility."""
    q = access / access.sum()
    K = len(q)
    T = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            if i != j:
                T[i, j] = q[j] * min(1.0, (post[j] * q[i]) / (post[i] * q[j]))
        T[i, i] = 1.0 - T[i].sum()
    d = q.copy()
    for _ in range(m):
        d = d @ T
    return d


def p_avoid(P, e, V=None):
    V = P.V if V is None else V
    return 1.0 / (1.0 + np.exp(P.beta * (P.b - V * e)))


W_GRID = np.round(np.concatenate([np.arange(0.05, 0.96, 0.05), [0.97, 0.99]]), 2)


def sweet_spot(P, ds=(0, 1, 2), n=16, grid=W_GRID):
    rows = []
    for w in grid:
        row = [w]
        for d in ds:
            C = Course(P, w, ctx(d)).run(n)
            row += [w - C.mean_w_old(), C.credited_share(n)]
        rows.append(row)
    return np.array(rows)


CLINIC = ctx(4)                                    # 000011
PATH = [(0, 0, 0, 0, 1, 1), (1, 0, 0, 0, 1, 1), (1, 1, 0, 0, 1, 1),
        (1, 1, 1, 0, 1, 1), FEARED]                # clinic -> feared, one feature at a time
NOVEL = (1, 1, 0, 0, 0, 0)                         # four features from both
FORMS = ("anchor", "tilt", "anchor_cued", "cue_prior")


def route2_states(P, w_old=0.9, n=16, n_practice=120):
    add = Course(P, w_old, CLINIC).run(n)
    prac = Course(P, w_old, CLINIC)
    prac.dist = dict(add.dist)
    prac.run(n_practice)
    rew = Course(P, w_old, FEARED).run(n)
    return add, prac, rew


def forms(P, r):
    """The expectancy under time pressure in each form, at the default number
    of adjustment steps."""
    return {"leisure": r["leisure"], "anchor": r[("anchor", P.steps)], "tilt": r["tilt"],
            "anchor_cued": r[("anchor_cued", P.steps)], "cue_prior": r["cue_prior"]}


def save(out, name, arr, header):
    if out:
        os.makedirs(out, exist_ok=True)
        np.savetxt(os.path.join(out, name), np.atleast_2d(arr), fmt="%.4f", header=header, comments="")


# ---------------------------------------------------------------------------
# Check: the default model, computed exactly, against the particle filter
# ---------------------------------------------------------------------------

def check(data=DATA):
    P = Params()
    print("== Check: the default model computed exactly, against gdsm.py ==")
    ss = sweet_spot(P, ds=(0, 1, 2))
    path = os.path.join(data, "revision.dat")
    if os.path.exists(path):
        d = np.abs(ss - np.loadtxt(path, skiprows=1))[:, 1:]
        print(f"  revision.dat (Figure 3A): largest difference {d.max():.4f}, mean {d.mean():.4f}")
    add, prac, rew = route2_states(P)
    exact = []
    for C, c in ((add, CLINIC), (add, FEARED), (prac, CLINIC), (prac, FEARED), (rew, FEARED)):
        r = forms(P, C.readout(c))
        exact.append([p_avoid(P, r["leisure"]), p_avoid(P, r["anchor"]), r["leisure"], r["anchor"]])
    exact = np.array(exact)
    path = os.path.join(data, "routes.dat")
    if os.path.exists(path):
        d = np.abs(exact - np.loadtxt(path, skiprows=1)[:, 1:5])
        print(f"  routes.dat (Figure 3C, Table S5): largest difference {d.max():.4f}, mean {d.mean():.4f}")
    labels = ("adding, treatment setting", "adding, feared setting", "adding, treatment, practice",
              "adding, feared, practice", "rewriting, feared setting")
    print("                               avoidance        expectancy   (with time / under pressure)")
    for label, row in zip(labels, exact):
        print(f"  {label:28s} {row[0]:.2f} / {row[1]:.2f}      {row[2]:.2f} / {row[3]:.2f}")


# ---------------------------------------------------------------------------
# Which exposures rewrite, under alternative forms of the learning model
# ---------------------------------------------------------------------------

def alternatives_learning(out=None):
    P = Params()
    DS = (0, 1, 2, 3)
    variants = {
        "default": P,
        "counts": replace(P, setting="counts"),
        "beta_little": replace(P, expectancy="beta", n_old=2.0),
        "beta_much": replace(P, expectancy="beta", n_old=20.0),
        "learned_prior": replace(P, prior_new="learned"),
        "counts_learned": replace(P, setting="counts", prior_new="learned"),
    }
    show = (0.5, 0.9, 0.99)
    idx = [int(np.where(np.isclose(W_GRID, w))[0][0]) for w in show]
    hdr = "w_old " + " ".join(f"rev_d{d} cred_d{d}" for d in DS)
    print("\n== Share of 16 harmless trials credited to the feared situation ==")
    print("   columns: violated expectancy 0.5, 0.9, 0.99, for a setting that differs in 1, 2, 3 features;")
    print("   then, per setting, the violated expectancy at which revision peaks")
    for name, Q in variants.items():
        a = sweet_spot(Q, ds=DS)
        save(out, f"alt_credit_{name}.dat", a, hdr)
        cells, peaks = [], []
        for k, d in enumerate(DS):
            cred, rev = a[:, 2 + 2 * k], a[:, 1 + 2 * k]
            if d > 0:
                cells.append(" ".join(f"{cred[i]:4.2f}" for i in idx))
                peaks.append(f"{W_GRID[int(np.argmax(rev))]:.2f}")
        print(f"   {name:15s} " + "  | ".join(cells) + "   peaks " + ", ".join(peaks))

    print("\n== In the feared setting itself: share credited, by the count N0 of the feared situation ==")
    print("                                        N0:   20     3     1   0.3")
    rows = []
    for name, Q in (("default", P), ("beta, much evidence", replace(P, expectancy="beta", n_old=20.0))):
        for w in (0.9, 0.99):
            row = [Course(replace(Q, N0=n0), w, ctx(0)).run(16).credited_share(16)
                   for n0 in (20.0, 3.0, 1.0, 0.3)]
            rows.append([0 if name == "default" else 1, w] + row)
            print(f"   {name:20s} violated expectancy {w:.2f}: " + " ".join(f"{v:5.2f}" for v in row))
    save(out, "alt_feared_setting.dat", np.array(rows), "model w_old N0_20 N0_3 N0_1 N0_0.3")


# ---------------------------------------------------------------------------
# The second route to relapse, under alternative readouts
# ---------------------------------------------------------------------------

def alternatives_readout(out=None):
    P = Params()
    steps = (1, 2, 4, 8)
    add, prac, rew = route2_states(P)
    strengths = (5.0, 16.0, 60.0, 200.0)

    print("\n== Avoidance under time pressure after a course that added a situation ==")
    print("   columns 1-4: treatment setting, strength of the old content 5, 16, 60, 200 (new content: 16)")
    print("   column 5: one feature toward the feared setting (with time: "
          f"{p_avoid(P, add.readout(PATH[1], steps=steps)['leisure']):.2f})")
    print("   column 6: treatment setting after 120 further practice trials")
    print("   column 7: expectancy in the feared setting after practice (with time: "
          f"{prac.readout(FEARED, steps=steps)['leisure']:.2f})")
    rows = []
    for k, form in enumerate(FORMS):
        row = [p_avoid(P, forms(P, add.readout(CLINIC, steps=steps, s0=s))[form]) for s in strengths]
        row.append(p_avoid(P, forms(P, add.readout(PATH[1], steps=steps))[form]))
        row.append(p_avoid(P, forms(P, prac.readout(CLINIC, steps=steps))[form]))
        row.append(forms(P, prac.readout(FEARED, steps=steps))[form])
        rows.append([k] + row)
        print(f"   {form:12s} " + " ".join(f"{v:5.2f}" for v in row[:4]) + "  | "
              + " ".join(f"{v:5.2f}" for v in row[4:]))
    save(out, "alt_readout.dat", np.array(rows),
         "form s5 s16 s60 s200 one_step after_practice exp_feared_after_practice")

    r = forms(P, rew.readout(FEARED, steps=steps))
    print("\n== After a course that rewrote the feared situation (feared setting) ==")
    print("   avoidance: with time " + f"{p_avoid(P, r['leisure']):.2f}; under pressure "
          + ", ".join(f"{k} {p_avoid(P, r[k]):.2f}" for k in FORMS))

    print("\n== Value at stake: avoidance under time pressure as V is lowered from 10 to 0 ==")
    rc = forms(P, add.readout(CLINIC, steps=steps))
    r1 = forms(P, add.readout(PATH[1], steps=steps))
    Vs = np.round(np.arange(0, 10.01, 0.5), 2)
    for form, r, where in (("anchor", rc, "treatment setting"), ("tilt", rc, "treatment setting"),
                           ("cue_prior", r1, "one feature out")):
        pa = np.array([p_avoid(P, r[form], V) for V in Vs])
        above = pa > 0.5
        cross = f"{Vs[np.argmax(above)]:.1f}" if above.any() else "never"
        print(f"   {form:12s} ({where}): {pa[-1]:.2f} at V = 10, {pa[0]:.2f} at V = 0, above one half from V = {cross}")

    print("\n== A novel setting (four features from the feared and the treatment setting), with time ==")
    for label, Q in (("default", P), ("learned prior", replace(P, prior_new="learned"))):
        a, _, w = route2_states(Q)
        ea, er = a.readout(NOVEL, steps=steps)["leisure"], w.readout(NOVEL, steps=steps)["leisure"]
        print(f"   {label:14s} after adding: expectancy {ea:.2f}, avoidance {p_avoid(Q, ea):.2f};  "
              f"after rewriting: expectancy {er:.2f}, avoidance {p_avoid(Q, er):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="folder for .dat files (none are written by default)")
    args = ap.parse_args()
    check()
    alternatives_learning(args.out)
    alternatives_readout(args.out)


if __name__ == "__main__":
    main()
