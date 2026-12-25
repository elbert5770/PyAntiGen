"""Random-walk Metropolis over the optimizer's space, and the diagnostics of the chains it writes.

Nothing here knows about the model: a chain is driven by ``evaluate(x) -> (f, {target: value}) | None``, where *f* is the objective the fit minimised (so the target density is
``exp(-f)`` times the prior, flat in the optimizer's own coordinates inside the bounds unless a parameter says otherwise) and None is a step that could not be evaluated. That keeps the sampler testable against a density whose answer is
known, and leaves the model to :mod:`pyantigen.engine.Sampling_run`, which builds *evaluate* from the AMICI provider of the profile stage.

The kernel is ``x' = x + exp(log_s) L z`` with ``z`` standard normal: *L* is a square root of the proposal covariance, from the Fisher information at the optimum
(:func:`proposal_from_fisher`) for a first run, or from the draws of a finished one (:func:`pooled_proposal`) for a second. ``log_s`` adapts toward acceptance 0.234 over the first
*burn* steps and is fixed afterwards; those steps are the burn-in and are discarded by every diagnostic here. A proposal outside the bounds, or one the evaluation rejects, is
rejected and enters the adaptation as an acceptance probability of zero, so a chain that keeps proposing where the model cannot be integrated shortens its step instead of
holding it.

The prior is flat in the optimizer's coordinates inside the bounds unless :func:`measure_log_prior` says otherwise for some parameter, which matters for one whose likelihood
does not vanish as the parameter goes to zero: see that function.

**Resumable, and identical when resumed.** The random numbers of step *n* of chain *c* come from ``default_rng([seed, c, n])`` alone, so a chain that is preempted and requeued
repeats the steps it had already written, and a chain extended with more steps continues the same sequence. Each step is one JSON line, flushed; a line cut in the middle by a
preemption is skipped when the chain is read back, and that step is made again, identically. Only the accepted steps carry ``x`` and ``f``: the state after a rejected step is the
state before it (:func:`states`).

The diagnostics are the rank-normalised split R-hat and the bulk and tail ESS of Vehtari, Gelman, Simpson, Carpenter and Buerkner (2021), computed over the post-burn states of
every chain of a run, for each parameter and for each recorded target.
"""
import json
import math
import os
import time

import numpy as np

TARGET_ACCEPT = 0.234          # Roberts, Gelman and Gilks: the optimal acceptance of a random-walk Metropolis in high dimension
BURN = 500
MEASURES = ("log", "linear")   # the prior a parameter is flat in: the optimizer's own coordinate, or the natural variable (see measure_log_prior)


# ----------------------------------------------------------------------------------------------------------------------------------------------
# The chain
# ----------------------------------------------------------------------------------------------------------------------------------------------

def read_chain(path):
    """The records of steps -1, 0, 1, ... as far as they are contiguous: a line cut by a preemption is skipped, and that step is made again, identically."""
    recs = {}
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:                       # a cut line, or the blank line that closes one
                    continue
                recs[rec["step"]] = rec
    out, n = [], -1
    while n in recs:
        out.append(recs[n])
        n += 1
    return out


def states(recs):
    """The record in force after each of steps 0, 1, ...: the last accepted one, which carries ``x``, ``f`` and ``g``."""
    cur, out = None, []
    for r in recs:
        if r["accepted"]:
            cur = r
        if r["step"] >= 0:
            out.append(cur)
    return out


def run_chain(evaluate, path, chain, x0, L, lb, ub, steps, burn=BURN, seed=0, log=print, report_every=50, log_prior=None):
    """Sample until the chain in *path* has *steps* steps, appending one line per step. Returns the number of steps it added.

    *evaluate* returns ``(f, {target: value})`` or None (a step that could not be evaluated: rejected, with ``alpha = 0`` in the adaptation, so that a chain which keeps leaving
    the region the model can integrate shortens its step rather than keeping it). *x0* is used only when the file does not exist yet. *L* is the proposal's square root, *lb* and
    *ub* the bounds (a proposal outside them is rejected without an evaluation, which is what makes the prior zero outside them). *log_prior* is ``None`` for a prior flat in the
    optimizer's coordinates inside the bounds, or a callable adding ``log p(x)`` to the log-posterior (:func:`measure_log_prior`); the records carry the objective ``f`` alone, so
    a run's bands and target values do not depend on which it was. Call it again with a larger *steps* to extend a finished chain: the sequence continues rather than
    restarting."""
    x0, lb, ub = np.asarray(x0, float), np.asarray(lb, float), np.asarray(ub, float)
    L = np.asarray(L, float)
    done = read_chain(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as fh:
        fh.write("\n")                                             # closes a line cut by a preemption, if there is one
        fh.flush()

        def write(rec):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()                                             # a preempted task must lose at most the step it was making

        if not done:
            res = evaluate(x0)
            if res is None:
                raise RuntimeError(f"chain {chain}: the starting point cannot be evaluated")
            rec = {"step": -1, "accepted": True, "outcome": "start", "x": [float(v) for v in x0], "f": float(res[0]), "g": _g(res),
                   "log_s": math.log(2.38 / math.sqrt(len(x0)))}
            write(rec)
            done = [rec]
        state = [r for r in done if r["accepted"]][-1]
        x, f, log_s = np.array(state["x"], float), float(state["f"]), float(done[-1]["log_s"])
        lp = 0.0 if log_prior is None else float(log_prior(x))      # a function of x alone, so a resumed chain finds it again without having stored it
        n_acc, added = sum(r["accepted"] for r in done[1:]), 0
        for n in range(len(done) - 1, steps):
            rng = np.random.default_rng([seed, chain, n])
            y = x + math.exp(log_s) * (L @ rng.standard_normal(len(x)))
            logu = math.log(rng.random())                          # drawn whether or not it is needed, so the stream does not depend on the path taken
            t = time.time()
            res, outcome = None, "outside"
            if not (np.any(y < lb) or np.any(y > ub)):
                res = evaluate(y)
                outcome = "failed" if res is None or not math.isfinite(res[0]) else "ok"
            lp_y = 0.0 if outcome != "ok" or log_prior is None else float(log_prior(y))
            dlog = (f - float(res[0])) + (lp_y - lp) if outcome == "ok" else -math.inf
            accept = logu < dlog
            if n < burn:
                alpha = math.exp(min(0.0, dlog)) if outcome == "ok" else 0.0
                log_s += (alpha - TARGET_ACCEPT) / (n + 10) ** 0.6  # Robbins-Monro: the steps sum to infinity and their squares do not, so log_s settles
            rec = {"step": n, "accepted": bool(accept), "outcome": outcome, "log_s": log_s, "seconds": time.time() - t}
            if accept:
                x, f, lp = y, float(res[0]), lp_y
                n_acc += 1
                rec.update(x=y.tolist(), f=f, g=_g(res))
            write(rec)
            added += 1
            if report_every and n % report_every == 0:
                log(f"[mcmc] chain {chain} step {n}: f {f:.3f}, acceptance so far {n_acc / (n + 1):.3f}, scale {math.exp(log_s):.3f}")
    return added


def _g(res):
    return {str(k): float(v) for k, v in (res[1] or {}).items()}


# ----------------------------------------------------------------------------------------------------------------------------------------------
# Proposals and starts
# ----------------------------------------------------------------------------------------------------------------------------------------------

def measure_log_prior(scales, measures, log_ten=math.log(10.0)):
    """``log_prior(x)``, the prior's log-density in the optimizer's coordinates, for the per-parameter *measures*; None when every one of them is the default.

    ``log`` (the default) is flat in the coordinate the optimizer uses, so it contributes nothing. ``linear`` is flat in the natural variable instead: a parameter the optimizer
    holds as ``x = log10(v)`` then has density ``10**x ln 10`` in *x*, which is ``ln(10) * x`` in the log-posterior and nothing more.

    **When the difference matters.** For a parameter whose likelihood does not vanish as ``v -> 0`` -- a fraction, a ratio, a rate whose zero the model admits -- ``integral L
    d log10 v`` diverges at zero, so a prior flat in ``log10 v`` leaves the posterior improper: the chain fills whatever the lower bound of the box allows, and the credible band
    is the one that bound drew rather than one the data settled. Flat in *v* is proper there, at the price of saying that the orders of magnitude of *v* are not equally likely.
    Where the likelihood does vanish at zero the two agree to the width of the data's own constraint, and ``log`` is the one to keep."""
    scales, measures = [str(s) for s in scales], ["log" if m in (None, "") else str(m) for m in measures]
    if len(measures) != len(scales):
        raise ValueError(f"{len(measures)} measure(s) for {len(scales)} parameter(s)")
    unknown = sorted({m for m in measures if m not in MEASURES})
    if unknown:
        raise ValueError(f"unknown prior measure(s) {unknown}: one of {', '.join(MEASURES)}")
    idx = np.array([i for i, (s, m) in enumerate(zip(scales, measures)) if m == "linear" and s == "log10"], int)
    if not len(idx):                                               # a parameter the optimizer already holds linearly is flat in its natural variable as it is
        return None

    def log_prior(x):
        return float(log_ten * np.sum(np.asarray(x, float)[idx]))
    return log_prior


def proposal_from_fisher(F, floor=1e-10):
    """A square root of the inverse of the Fisher information *F* (``J'J`` in the optimizer's space, :mod:`pyantigen.engine.Fim`), for a first run's proposal.

    ``L = V / sqrt(s)`` from the eigendecomposition, so ``L L' = F^-1``: the proposal has the curvature's shape, which a diagonal one would not. An eigenvalue at or below
    *floor* times the largest is a direction the data do not bound; it is set to the floor, which keeps the move finite (the bounds then contain it) instead of infinite."""
    F = np.asarray(F, float)
    s, V = np.linalg.eigh(0.5 * (F + F.T))
    small = s <= floor * max(float(s.max()), floor)
    if small.any():
        s = np.where(small, floor * max(float(s.max()), floor), s)
    return V / np.sqrt(s)


def pooled_proposal(X):
    """A square root of the covariance of the draws *X* ``(draws, d)``, for a second run whose proposal is the shape the first one found."""
    cov = np.cov(np.asarray(X, float).T)
    return np.linalg.cholesky(np.atleast_2d(cov))


def starts_from_draws(last, pool, chains, seed):
    """*chains* starting points for a run that continues another: the last state of each of that run's chains, and, when more are asked for, draws of its post-burn *pool*.

    Those draws are of the earlier run's posterior, so they are spread over it rather than gathered at the optimum, which is what R-hat needs; a run asking for fewer chains than
    the earlier one keeps them all, since a chain already paid for is not worth throwing away."""
    last = np.atleast_2d(np.asarray(last, float))
    pool = np.asarray(pool, float).reshape(-1, last.shape[1])
    if chains <= len(last):
        return last
    take = np.random.default_rng([seed, len(last)]).choice(len(pool), chains - len(last), replace=False)
    return np.concatenate([last, pool[take]])


def starts_from_proposal(x_hat, L, n, lb, ub, seed, spread=2.0, tries=1000):
    """*n* starting points around *x_hat*, drawn as ``x_hat + spread * L z`` and kept inside the bounds.

    Overdispersed on purpose (*spread* > 1): R-hat compares the chains with each other, and chains that all start at the optimum would agree long before they had explored
    anything. A draw outside the bounds is redrawn."""
    x_hat, lb, ub = np.asarray(x_hat, float), np.asarray(lb, float), np.asarray(ub, float)
    rng, out = np.random.default_rng(seed), []
    for _ in range(tries):
        y = x_hat + spread * (np.asarray(L, float) @ rng.standard_normal(len(x_hat)))
        if not (np.any(y < lb) or np.any(y > ub)):
            out.append(y)
            if len(out) == n:
                return np.array(out)
    raise RuntimeError(f"only {len(out)} of {n} starts landed inside the bounds in {tries} draws: the proposal is far wider than the bounds")


# ----------------------------------------------------------------------------------------------------------------------------------------------
# Diagnostics: arrays are (chains, draws)
# ----------------------------------------------------------------------------------------------------------------------------------------------

def _split(a):
    """Each chain halved, so a chain that has not settled disagrees with itself and R-hat sees it."""
    h = a.shape[1] // 2
    return np.concatenate([a[:, :h], a[:, a.shape[1] - h:]])


def _rank_normal(a):
    from scipy.special import ndtri
    from scipy.stats import rankdata
    return ndtri((rankdata(a).reshape(a.shape) - 0.375) / (a.size + 0.25))


def _rhat_plain(a):
    n = a.shape[1]
    W = a.var(axis=1, ddof=1).mean()
    return math.sqrt(((n - 1) / n * W + a.mean(axis=1).var(ddof=1)) / W) if W > 0 else math.nan


def rhat(a):
    """Rank-normalised split R-hat, the larger of the one on the draws and the one on their distance from the median (which catches chains that differ in spread alone)."""
    s = _split(np.asarray(a, float))
    return max(_rhat_plain(_rank_normal(s)), _rhat_plain(_rank_normal(np.abs(s - np.median(s)))))


def _ess_plain(a):
    m, n = a.shape
    c = a - a.mean(axis=1, keepdims=True)
    size = 1 << int(math.ceil(math.log2(2 * n)))
    ft = np.fft.rfft(c, size, axis=1)
    acov = np.fft.irfft(ft * np.conj(ft), size, axis=1)[:, :n] / n
    W = acov[:, 0].mean() * n / (n - 1)
    var_plus = W * (n - 1) / n + (a.mean(axis=1).var(ddof=1) if m > 1 else 0.0)
    if not var_plus > 0:
        return math.nan
    rho = 1 - (W - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    total, previous = 0.0, math.inf
    for t in range(0, n - 1, 2):                                   # Geyer's initial monotone sequence: sums of pairs, positive and non-increasing
        pair = rho[t] + rho[t + 1]
        if pair < 0:
            break
        previous = min(previous, pair)
        total += previous
    return m * n / max(-1 + 2 * total, 1 / math.log10(m * n))


def ess_bulk(a):
    """The effective sample size for the bulk of the distribution (rank-normalised, split)."""
    return _ess_plain(_rank_normal(_split(np.asarray(a, float))))


def ess_tail(a):
    """The smaller of the effective sample sizes of the 5 % and 95 % indicator, which is what a 2.5/97.5 percentile band rests on."""
    a = np.asarray(a, float)
    q5, q95 = np.quantile(a, 0.05), np.quantile(a, 0.95)
    return min(_ess_plain(_split((a <= q5).astype(float))), _ess_plain(_split((a <= q95).astype(float))))


def draws(chain_files, burn=BURN, upto=None):
    """``(X, G, steps)``: the post-burn states of every chain as ``X`` ``(chains, draws, d)``, their recorded targets as ``G`` ``{name: (chains, draws)}``, and the number of
    steps the shortest chain has. Every chain is cut to the same length, so the diagnostics compare like with like."""
    chains = [states(read_chain(p)) for p in chain_files]
    if not chains or min(len(c) for c in chains) <= burn:
        raise ValueError(f"every chain must be past its {burn}-step burn-in; the shortest has {min((len(c) for c in chains), default=0)}")
    n = min(len(c) for c in chains) if upto is None else min(upto, min(len(c) for c in chains))
    X = np.array([[s["x"] for s in c[burn:n]] for c in chains], float)
    names = sorted({k for c in chains for s in c[burn:n] for k in (s.get("g") or {})})
    G = {k: np.array([[float(s["g"][k]) for s in c[burn:n]] for c in chains], float) for k in names
         if all(k in (s.get("g") or {}) for c in chains for s in c[burn:n])}
    return X, G, n


def summarize(chain_files, names, burn=BURN, upto=None):
    """The run's summary: acceptance, the share of steps that fell outside the bounds or failed, and R-hat, bulk ESS and tail ESS for every parameter and every recorded target."""
    recs = [read_chain(p) for p in chain_files]
    X, G, n = draws(chain_files, burn=burn, upto=upto)
    after = [[r for r in c if r["step"] >= burn] for c in recs]
    kept = sum(len(c) for c in after)
    out = {"chains": len(chain_files), "steps_per_chain": n, "burn": burn, "draws_kept": int(X.shape[0] * X.shape[1]),
           "acceptance_after_burn": (sum(r["accepted"] for c in after for r in c) / kept) if kept else math.nan,
           "outside": sum(r["outcome"] == "outside" for c in after for r in c),
           "failed": sum(r["outcome"] == "failed" for c in after for r in c),
           "scale": [round(math.exp(float(c[-1]["log_s"])), 4) for c in recs]}
    def stats(a):
        # a target the draws never move -- one normalised to itself at a reference time, say -- has no variance to split between the chains, and one whose quantiles coincide has
        # none in the tail: those diagnostics are not numbers, and 'constant' below lists the quantity rather than letting a nan stand for a diagnosis
        return {"rhat": float(rhat(a)), "ess_bulk": float(ess_bulk(a)), "ess_tail": float(ess_tail(a)),
                "mean": float(a.mean()), "q2.5": float(np.quantile(a, 0.025)), "q97.5": float(np.quantile(a, 0.975))}
    out["parameters"] = {str(nm): stats(X[:, :, i]) for i, nm in enumerate(names)}
    out["targets"] = {k: stats(v) for k, v in G.items()}
    worst = [v["rhat"] for v in list(out["parameters"].values()) + list(out["targets"].values()) if math.isfinite(v["rhat"])]
    out["rhat_max"] = max(worst) if worst else math.nan
    out["constant"] = sorted(k for k, v in list(out["parameters"].items()) + list(out["targets"].items())
                             if not all(math.isfinite(v[q]) for q in ("rhat", "ess_bulk", "ess_tail")))
    return out
