#!/usr/bin/env python3
"""Goal-directed situation models: minimal simulations.

Implements the formal sketch of the main text (Section 4.5; Supplementary
Material, Sections 7 and 8) and produces the data behind Figure 3 and
Supplementary Tables S4 and S5.

    python3 gdsm.py            # writes ../figures/data/*.dat and prints a summary
    python3 gdsm.py --check    # also runs the sensitivity analysis

The model in one paragraph. A person holds situation models k = 0, 1, ...
Situation 0 is the feared situation. Each situation has a count N_k, a set of
typical context features, an expectancy w_k that unprotected approach leads to
harm, and a strength s_k that grows with use. Occasions are simply counted:
N_k is not discounted for elapsed time, and recency enters only through the
starting value N0 of the feared situation.
On each occasion the person observes a context c, acts, and observes an
outcome. Which situation the occasion belongs to is inferred under a Chinese
restaurant process prior. The posterior over groupings is approximated with a
particle filter (Sanborn, Griffiths and Navarro, 2010): every particle assigns
the occasion to one situation and applies the error-driven rule to that
situation, so that, averaged over particles, revision is weighted by the
posterior probability of the assignment.

Time pressure is modeled as anchoring and adjustment (a discrete analogue of
Lieder, Griffiths, Huys and Goodman, 2018). Retrieval starts at a situation
drawn in proportion to the strength of its content and takes a few
Metropolis-Hastings steps toward the posterior, proposing in proportion to
strength. With no steps the weights follow strength alone; with many they
equal the posterior. gdsm_alt.py computes the same model exactly, as a check,
and reruns the simulations under alternative forms.

Nothing here is fitted to data. The parameter values are illustrative, and the
sensitivity analysis shows which results depend on them.
"""

import argparse
import os
from dataclasses import dataclass, replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures", "data")


@dataclass(frozen=True)
class Params:
    alpha: float = 1.0      # readiness to infer a new situation (CRP concentration)
    N0: float = 20.0        # count of the feared situation before treatment
    F: int = 6              # number of binary context features
    r: float = 0.8          # probability that a feature takes its typical value
    eta: float = 0.2        # learning rate (how much one experience counts)
    p0: float = 0.5         # harm expectancy for approach in a brand-new situation
    beta: float = 5.0       # how fully outcomes are weighed in choice
    V: float = 10.0         # value at stake if harm occurs
    b: float = 1.0          # value of what approach secures for competing goals
    steps: int = 4          # adjustment steps completed under time pressure
    s_old: float = 60.0     # strength (use) of the feared situation's content
    s_min: float = 0.01     # strength of a situation that has no stored content yet
    M: int = 20000          # particles
    K: int = 10             # maximum number of situations per particle
    seed: int = 1


# ---------------------------------------------------------------------------
# Particle filter over situations
# ---------------------------------------------------------------------------

class Learner:
    """A population of particles, each one grouping of past occasions."""

    def __init__(self, P: Params, w_old: float, home):
        self.P = P
        self.rng = np.random.default_rng(P.seed)
        M, K, F = P.M, P.K, P.F
        self.N = np.zeros((M, K))
        self.w = np.full((M, K), P.p0)
        self.s = np.zeros((M, K))
        self.proto = np.zeros((M, K, F), dtype=np.int8)
        self.active = np.zeros((M, K), dtype=bool)
        self.logw = np.zeros(M)
        # the feared situation
        self.N[:, 0] = P.N0
        self.w[:, 0] = w_old
        self.s[:, 0] = P.s_old
        self.proto[:, 0, :] = np.asarray(home, dtype=np.int8)
        self.active[:, 0] = True

    # -- likelihood of the context under each existing situation and a new one
    def _context(self, c):
        P = self.P
        match = (self.proto == np.asarray(c, dtype=np.int8)).sum(axis=2)
        lik = P.r ** match * (1.0 - P.r) ** (P.F - match)
        lik = np.where(self.active, lik, 0.0)
        return lik, 0.5 ** P.F

    def weights(self):
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    # -- one learning occasion: context c, action, outcome (harm 0/1)
    def step(self, c, action, harm):
        P = self.P
        M, K = P.M, P.K
        lik_c, lik_c_new = self._context(c)
        prior = np.where(self.active, self.N, 0.0)
        if action == "approach":
            lik_o = self.w if harm else 1.0 - self.w
            lik_o_new = P.p0 if harm else 1.0 - P.p0
        elif action == "avoid":          # avoidance prevents harm in every situation
            lik_o, lik_o_new = np.ones((M, K)), 1.0
        else:
            raise ValueError(action)
        joint = prior * lik_c * lik_o                        # existing situations
        joint_new = np.full(M, P.alpha * lik_c_new * lik_o_new)
        total = joint.sum(axis=1) + joint_new
        self.logw += np.log(total / (prior.sum(axis=1) + P.alpha))
        # sample an assignment for every particle
        u = self.rng.random(M) * total
        cum = np.cumsum(joint, axis=1)
        z = (u[:, None] > cum).sum(axis=1)                   # == K means "new"
        new = z >= K
        slot = np.argmin(self.active, axis=1)                # first free slot
        full = self.active.all(axis=1)
        if (new & full).any():
            raise RuntimeError("increase Params.K")
        z = np.where(new, slot, z)
        idx = np.arange(M)
        self.proto[idx[new], z[new], :] = np.asarray(c, dtype=np.int8)
        self.w[idx[new], z[new]] = P.p0
        self.N[idx[new], z[new]] = 0.0
        self.s[idx[new], z[new]] = 0.0
        self.active[idx[new], z[new]] = True
        self.N[idx, z] += 1.0
        self.s[idx, z] += 1.0
        if action == "approach":
            self.w[idx, z] += P.eta * (float(harm) - self.w[idx, z])
        self._resample()
        return z

    def _resample(self):
        w = self.weights()
        if 1.0 / np.sum(w ** 2) > 0.5 * self.P.M:
            return
        M = self.P.M
        pos = (self.rng.random() + np.arange(M)) / M
        idx = np.minimum(np.searchsorted(np.cumsum(w), pos), M - 1)
        for name in ("N", "w", "s", "proto", "active"):
            setattr(self, name, getattr(self, name)[idx].copy())
        self.logw = np.zeros(M)

    def practice(self, c, n, harm=0):
        for _ in range(n):
            self.step(c, "approach", harm)

    # -- readout at test: no learning
    def readout(self, c, steps=None, V=None):
        """Return what the person expects and does in context c.

        steps=None is the full inference. An integer is time pressure: the
        weights given to the situation models are those reached after that
        many adjustment steps from an anchor drawn by strength.
        """
        P = self.P
        V = P.V if V is None else V
        pw = self.weights()
        lik_c, lik_c_new = self._context(c)
        post = np.where(self.active, self.N, 0.0) * lik_c
        post = np.concatenate([post, np.full((P.M, 1), P.alpha * lik_c_new)], axis=1)
        post /= post.sum(axis=1, keepdims=True)              # last column: a new situation
        w = np.concatenate([self.w, np.full((P.M, 1), P.p0)], axis=1)
        # ample time: posterior-weighted expectancy
        e_full = (post * w).sum(axis=1)
        # time pressure: anchoring and adjustment
        s = np.where(self.active, np.maximum(self.s, P.s_min), 0.0)
        s = np.concatenate([s, np.full((P.M, 1), P.s_min)], axis=1)
        fast = anchor_adjust(post, s, P.steps if steps is None else steps)
        e_fast = (fast * w).sum(axis=1)
        exp_full = float(pw @ e_full)
        exp_fast = float(pw @ e_fast)
        e_used = exp_full if steps is None else exp_fast
        eu_approach = P.b - V * e_used                       # EU(avoid) = 0
        return {
            "post_old": float(pw @ post[:, 0]),
            "w_old": float(pw @ self.w[:, 0]),
            "exp_leisure": exp_full,
            "exp_speeded": exp_fast,
            "p_avoid": float(1.0 / (1.0 + np.exp(P.beta * eu_approach))),
            "eu_approach": float(eu_approach),
            "n_situations": float(pw @ self.active.sum(axis=1)),
        }


def anchor_adjust(post, strength, m):
    """Weights on the situations after m adjustment steps, for every particle.

    post and strength have one row per particle and one column per situation.
    Retrieval starts at a situation drawn in proportion to strength. Each step
    proposes a situation in proportion to strength and moves to it with the
    Metropolis-Hastings probability, so that the weights tend to the posterior.
    Situations with zero strength are never retrieved.
    """
    q = strength / strength.sum(axis=1, keepdims=True)
    num = post[:, None, :] * q[:, :, None]                   # post_j * q_i
    den = post[:, :, None] * q[:, None, :]                   # post_i * q_j
    accept = np.minimum(1.0, np.divide(num, den, out=np.zeros_like(num), where=den > 0))
    T = q[:, None, :] * accept                               # move from i to j
    K = q.shape[1]
    T[:, np.arange(K), np.arange(K)] = 0.0
    T[:, np.arange(K), np.arange(K)] = 1.0 - T.sum(axis=2)   # stay
    d = q.copy()
    for _ in range(int(m)):
        d = np.einsum("pi,pij->pj", d, T)
    return d


def context(F, d):
    """A context that differs from the feared one (all ones) in d features."""
    c = np.ones(F, dtype=np.int8)
    c[:d] = 0
    return c


def exposure_course(P, w_old, d, n=16, harm_trials=()):
    """n approach trials in a context d features away from the feared one."""
    home = context(P.F, 0)
    L = Learner(P, w_old, home)
    c = context(P.F, d)
    credited = np.zeros(P.M)
    for t in range(n):
        z = L.step(c, "approach", 1 if t in harm_trials else 0)
        # particles may be resampled after the step, so credit is read from N
    credited = (L.N[:, 0] - P.N0) / n
    return L, float(L.weights() @ credited)


# ---------------------------------------------------------------------------
# Simulation 1: revision of the old model as a function of departure size
# ---------------------------------------------------------------------------

def sim_revision(P, ds=(0, 1, 2), n=16):
    xs = np.round(np.concatenate([np.arange(0.05, 0.96, 0.05), [0.97, 0.99]]), 2)
    rows = []
    for w_old in xs:
        row = [w_old]
        for d in ds:
            L, credited = exposure_course(P, w_old, d, n)
            r = L.readout(context(P.F, 0))
            row += [w_old - r["w_old"], credited]
        rows.append(row)
    header = "w_old " + " ".join(f"rev_d{d} cred_d{d}" for d in ds)
    return header, np.array(rows)


# ---------------------------------------------------------------------------
# Simulation 2: credit given to a safety behavior (exact, one situation)
# ---------------------------------------------------------------------------

def beta_grid(mean, kappa, grid):
    a, b = mean * kappa, (1.0 - mean) * kappa
    logp = (a - 1.0) * np.log(grid) + (b - 1.0) * np.log(1.0 - grid)
    p = np.exp(logp - logp.max())
    return p / p.sum()


def credit_posterior(u_mean, n, w_mean=0.8, kappa_w=4.0, kappa_u=8.0, G=400):
    """n harmless trials of protected approach; harm prob = w * (1 - u)."""
    g = (np.arange(G) + 0.5) / G
    pw_, pu_ = beta_grid(w_mean, kappa_w, g), beta_grid(u_mean, kappa_u, g)
    W, U = np.meshgrid(g, g, indexing="ij")
    post = pw_[:, None] * pu_[None, :] * (1.0 - W * (1.0 - U)) ** n
    post /= post.sum()
    return float((post * W).sum()), float((post * U).sum())


def credit_revaluation(u_mean=0.5, n=20, w_mean=0.8, kappa_w=4.0, kappa_u=8.0, G=400):
    """After n harmless protected trials: mean of w, correlation of w and u in
    the posterior, and the mean of w once the behavior is known to do nothing
    (u = 0), with no further trial. The last is exact: with u = 0 every
    harmless trial counts fully against the cue."""
    g = (np.arange(G) + 0.5) / G
    pw_, pu_ = beta_grid(w_mean, kappa_w, g), beta_grid(u_mean, kappa_u, g)
    W, U = np.meshgrid(g, g, indexing="ij")
    post = pw_[:, None] * pu_[None, :] * (1.0 - W * (1.0 - U)) ** n
    post /= post.sum()
    ew, eu = (post * W).sum(), (post * U).sum()
    cov = (post * W * U).sum() - ew * eu
    sd = np.sqrt(((post * W ** 2).sum() - ew ** 2) * ((post * U ** 2).sum() - eu ** 2))
    a, b = w_mean * kappa_w, (1.0 - w_mean) * kappa_w
    return float(ew), float(cov / sd), float(a / (a + b + n))


def sim_credit(ns=(1, 5, 20), w_mean=0.8):
    us = np.round(np.arange(0.02, 0.99, 0.04), 2)
    rows = []
    for u in us:
        row = [u]
        for n in ns:
            ew, eu = credit_posterior(u, n, w_mean)
            row += [ew, eu]
        rows.append(row)
    header = "u_mean " + " ".join(f"w_n{n} u_n{n}" for n in ns)
    return header, np.array(rows)


# ---------------------------------------------------------------------------
# Simulation 3: two routes to relapse, after adding and after rewriting
# ---------------------------------------------------------------------------

def sim_routes(P, w_old=0.9, n=16, d_add=4, d_rew=0, n_practice=120):
    """What the person expects and does after a course that added a new
    situation and after a course that rewrote the feared one.

    Each state is read out twice, at leisure and under time pressure, and for
    two measures: the probability of avoiding and the reported expectancy of
    harm.
    """
    def read(L, c):
        slow, fast = L.readout(c), L.readout(c, steps=P.steps)
        return {"avoid_leisure": slow["p_avoid"], "avoid_pressure": fast["p_avoid"],
                "exp_leisure": slow["exp_leisure"], "exp_pressure": fast["exp_speeded"],
                "post_feared": slow["post_old"]}

    home = context(P.F, 0)
    states = []
    La, cred_a = exposure_course(P, w_old, d_add, n)
    states.append(("adding: treatment setting", read(La, context(P.F, d_add))))
    states.append(("adding: feared setting", read(La, home)))
    La.practice(context(P.F, d_add), n_practice)
    states.append(("adding: treatment setting, after practice", read(La, context(P.F, d_add))))
    states.append(("adding: feared setting, after practice", read(La, home)))
    Lr, cred_r = exposure_course(P, w_old, d_rew, n)
    states.append(("rewriting: feared setting", read(Lr, home)))
    return states, cred_a, cred_r


def sim_novel(P, w_old=0.9, n=16, d_add=4):
    """A setting that differs in four features of six from the feared setting
    and from the treatment setting alike. A situation that has just been
    founded starts at p0, so the expectancy rated with time is itself raised."""
    novel = np.array([1, 1, 0, 0, 0, 0], dtype=np.int8)
    rows = []
    for label, d in (("adding", d_add), ("rewriting", 0)):
        L, _ = exposure_course(P, w_old, d, n)
        slow, fast = L.readout(novel), L.readout(novel, steps=P.steps)
        rows.append((label, slow["exp_leisure"], slow["p_avoid"], fast["exp_speeded"], fast["p_avoid"]))
    return rows


# ---------------------------------------------------------------------------
# Simulation 4: avoidance under time pressure as the value at stake is lowered
# ---------------------------------------------------------------------------

def sim_devaluation(P, w_old=0.9, n=16, d_add=4, d_rew=0):
    Vs = np.round(np.concatenate([[0.0, 0.5], np.arange(1.0, 10.01, 0.5)]), 2)
    La, _ = exposure_course(P, w_old, d_add, n)
    Lr, _ = exposure_course(P, w_old, d_rew, n)
    ca, cr = context(P.F, d_add), context(P.F, d_rew)
    rows = []
    for V in Vs:
        a = La.readout(ca, steps=P.steps, V=V)["p_avoid"]
        r = Lr.readout(cr, steps=P.steps, V=V)["p_avoid"]
        # Response-strength alternative: outcomes are weighed from the leisurely
        # expectancy, less fully under pressure (0.3 * beta), and the response
        # is biased by how often each option has been taken.
        e = La.readout(ca, V=V)["exp_leisure"]
        bias = P.s_old / n
        k = bias / (bias + np.exp(0.3 * P.beta * (P.b - V * e)))
        rows.append([V, a, r, k])
    return "V adding rewriting kernel", np.array(rows)


# ---------------------------------------------------------------------------
# Check: gradual versus standard extinction (Gershman et al., 2013)
# ---------------------------------------------------------------------------

def sim_gradual(P, N0, n_acq, n_ext=24):
    """Pavlovian case: one context, no choice, harm = the aversive outcome.

    N0 is the count of the acquisition cause at the start of extinction.
    Counts are not discounted for elapsed time in this code; a small N0
    stands in for acquisition on an earlier day.
    """
    schedules = {
        "standard": (),
        "gradual": (0, 2, 5, 9, 14),          # shocks on trials 1, 3, 6, 10, 15
        "gradual_reverse": (0, 5, 9, 12, 14),  # shocks on trials 1, 6, 10, 13, 15
    }
    Q = replace(P, N0=float(N0), s_old=float(n_acq))
    res = {}
    for name, sched in schedules.items():
        w_acq = 1.0 - (1.0 - Q.p0) * (1.0 - Q.eta) ** n_acq
        L = Learner(Q, w_acq, context(Q.F, 0))
        for t in range(n_ext):
            L.step(context(Q.F, 0), "approach", 1 if t in sched else 0)
        pw = L.weights()
        r = L.readout(context(Q.F, 0))
        res[name] = {
            "credited": float(pw @ (L.N[:, 0] - Q.N0)) / n_ext,
            "w_acq_cause": r["w_old"],
            "w_start": w_acq,
        }
    return res


# ---------------------------------------------------------------------------

def save(name, header, arr):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    np.savetxt(path, arr, header=header, comments="", fmt="%.4f")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run sensitivity analysis")
    ap.add_argument("--particles", type=int, default=None)
    args = ap.parse_args()
    P = Params() if args.particles is None else replace(Params(), M=args.particles)

    print("Parameters:", P)

    h, a = sim_revision(P)
    save("revision.dat", h, a)
    print("\nSimulation 1: revision of the feared situation's expectancy after 16 "
          "harmless approach trials")
    print(h)
    for row in a:
        print(" ".join(f"{v:6.3f}" for v in row))

    h, a = sim_credit()
    save("credit.dat", h, a)
    print("\nSimulation 2: harm expectancy for unprotected approach after n harmless "
          "protected trials (prior mean 0.8)")
    print(h)
    for row in a[::3]:
        print(" ".join(f"{v:6.3f}" for v in row))
    one = credit_posterior(0.5, 1)
    print("single trial, attributed power 0.5: E[w] =", round(one[0], 4))
    ew, corr, ew0 = credit_revaluation()
    print(f"retrospective revaluation (attributed power 0.5, 20 trials): E[w] = {ew:.2f}, "
          f"correlation of w and u = {corr:+.2f}, E[w] once the behavior is known to do "
          f"nothing = {ew0:.2f}")

    states, cred_a, cred_r = sim_routes(P)
    print("\nSimulation 3: two routes to relapse")
    print(f"  share of the course credited to the feared situation: "
          f"adding {cred_a:.2f}, rewriting {cred_r:.2f}")
    cols = ("avoid_leisure", "avoid_pressure", "exp_leisure", "exp_pressure", "post_feared")
    print("  " + " " * 44 + " ".join(f"{c:>14s}" for c in cols))
    rows = []
    for i, (name, r) in enumerate(states):
        print(f"  {name:44s}" + " ".join(f"{r[c]:14.2f}" for c in cols))
        rows.append([i + 1] + [r[c] for c in cols])
    save("routes.dat", "state " + " ".join(cols), np.array(rows))
    print("  a novel setting (four features from the feared and the treatment setting):")
    novel = sim_novel(P)
    for label, e_slow, a_slow, e_fast, a_fast in novel:
        print(f"    after {label:10s} expectancy {e_slow:.2f} with time, {e_fast:.2f} under pressure; "
              f"avoidance {a_slow:.2f} with time, {a_fast:.2f} under pressure")
    save("novel.dat", "course exp_leisure avoid_leisure exp_pressure avoid_pressure",
         np.array([[i + 1, *r[1:]] for i, r in enumerate(novel)]))

    h, a = sim_devaluation(P)
    save("devaluation.dat", h, a)
    print("\nSimulation 4: probability of avoidance under time pressure by value at stake")
    print(h)
    for row in a[::2]:
        print(" ".join(f"{v:6.3f}" for v in row))

    print("\nCheck: gradual versus standard extinction (Gershman et al., 2013)")
    rows = []
    for N0, n_acq in ((0.3, 8), (3.0, 8)):
        print(f"  acquisition cause: count {N0}, {n_acq} reinforced trials")
        for i, (name, r) in enumerate(sim_gradual(P, N0, n_acq).items()):
            print(f"    {name:16s}", {k: round(v, 3) for k, v in r.items()})
            rows.append([N0, i, r["credited"], r["w_acq_cause"], r["w_start"]])
    save("gradual.dat", "N0 schedule credited w_acq_cause w_start", np.array(rows))

    if args.check:
        sensitivity(P)


def sensitivity(P):
    """One parameter changed at a time (Supplementary Table S4)."""
    print("\nSensitivity: share of a 16-trial course credited to the feared situation")
    print("  columns 1-4: setting shares 5 of 6 features, w_old = 0.5, 0.8, 0.9, 0.97")
    print("  columns 5-7: w_old = 0.8, setting shares 6, 5, 4 of 6 features")
    variants = [("baseline", P)]
    for name, vals in (("alpha", (0.3, 3.0)), ("N0", (5.0, 80.0)), ("r", (0.7, 0.9)),
                       ("eta", (0.1, 0.4)), ("p0", (0.2, 0.8))):
        for v in vals:
            variants.append((f"{name}={v}", replace(P, **{name: v})))
    rows = []
    for label, Q in variants:
        by_w = [exposure_course(Q, w, 1)[1] for w in (0.5, 0.8, 0.9, 0.97)]
        by_d = [exposure_course(Q, 0.8, d)[1] for d in (0, 1, 2)]
        print(f"  {label:12s}", " ".join(f"{v:5.2f}" for v in by_w), "  |",
              " ".join(f"{v:5.2f}" for v in by_d))
        rows.append(by_w + by_d)
    save("sensitivity.dat", "w50 w80 w90 w97 d0 d1 d2", np.array(rows))
    print("\nSensitivity: avoidance under time pressure after adding (treatment setting)")
    print("  rows: adjustment steps; columns: strength of the old content s_old = 5, 16, 60, 200")
    print("  (the new content has strength 16)")
    L, _ = exposure_course(P, 0.9, 4)
    rows = []
    for steps in (0, 1, 2, 4, 8, 16):
        row = []
        for s_old in (5.0, 16.0, 60.0, 200.0):
            L.s[:, 0] = s_old                                # nothing was credited to it
            row.append(L.readout(context(P.F, 4), steps=steps)["p_avoid"])
        print(f"  steps={steps:2d}", " ".join(f"{v:5.2f}" for v in row))
        rows.append([steps] + row)
    save("pressure.dat", "steps s5 s16 s60 s200", np.array(rows))


if __name__ == "__main__":
    main()
