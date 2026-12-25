"""Cut posteriors: an upstream block of parameters is held at a draw from its own posterior, and the downstream block is refitted and then sampled at that draw.

A model fitted in stages (here: SILK/APP, then aggregation, then plaque clearance) gives each stage a posterior conditional on the stages before it. Joining the stages by a joint
posterior would let the later data move the earlier parameters; a *cut* (modular Bayes: Plummer 2015, Jacob et al. 2017) forbids that, so the earlier block keeps the posterior its own
data gave it and the later block's uncertainty is the conditional uncertainty averaged over it. In practice: draw *k* of the upstream block, hold it, refit the downstream block at that
draw, sample the downstream block from the refit with an ordinary chain, and pool the chains of all draws.

Nothing in this module knows a model. The project supplies a *joint problem* whose parameters are the downstream block and the upstream ones, so a draw is installed by setting
parameters instead of recompiling; the engine decides which of them are held (the ones a draw names, and any the project declares fixed in ``Modules.Predict_hooks.sample_cut``),
which are sampled (all the rest), and what a draw is:

``draws.json`` -- ``{"seed", "blocks": [{"name", "source"}], "draws": [{"task", "control", "blocks": {block: {"chain", "step", "values": {name: value}}}}]}``, values in natural
units. A block is the post-burn states of a finished run (draw *k* takes chain ``k mod C`` and a uniformly random post-burn state of it, from ``default_rng([seed, k])`` alone), or a
copy of a block of an earlier draws file (``like``), which is how the second cut takes the SILK values the first one drew. The last draw, ``control``, holds every block at the optimum
of its run: it is the check that the joint problem reproduces the stage fitted on its own.
"""
import json
import math
import os

import numpy as np

from pyantigen.engine import Sampling as S


def coordinate(value, scale):
    """The optimizer's coordinate of a natural value."""
    return math.log10(value) if scale == "log10" else float(value)


def natural(x, scale):
    return float(10.0 ** x) if scale == "log10" else float(x)


def load_init(folder):
    """A finished (or started) run's ``init.npz``, with names and scales as plain lists."""
    z = dict(np.load(os.path.join(folder, "init.npz"), allow_pickle=False))
    z["names"], z["scales"] = [str(n) for n in z["names"]], [str(s) for s in z["scales"]]
    return z


# ----------------------------------------------------------------------------------------------------------------------------------------------
# The draws
# ----------------------------------------------------------------------------------------------------------------------------------------------

def pick_state(folder, k, seed, burn=None):
    """Draw *k* of the finished run in *folder*: ``(chain, step, f, x)`` -- chain ``k mod C``, and a post-burn state of it drawn uniformly by ``default_rng([seed, k])``."""
    I = load_init(folder)
    chains = int(I["chains"])
    burn = int(I["burn"]) if burn is None else int(burn)
    c = k % chains
    st = S.states(S.read_chain(os.path.join(folder, f"chain_{c}.jsonl")))
    if len(st) <= burn:
        raise RuntimeError(f"{folder}: chain {c} has {len(st)} steps, not past its {burn}-step burn-in")
    i = int(np.random.default_rng([seed, k]).integers(burn, len(st)))
    return c, i, float(st[i]["f"]), np.asarray(st[i]["x"], float)


def make_draws(blocks, n, seed):
    """The draws file: *n* draws and the control. *blocks* is a list of ``{"name": b, "run": folder}`` or ``{"name": b, "like": draws.json, "block": b0}`` (default the same name)."""
    out = {"seed": int(seed), "blocks": [], "draws": []}
    likes = {}
    for b in blocks:
        if "like" in b:
            likes[b["name"]] = (json.load(open(b["like"])), b.get("block", b["name"]))
            if len(likes[b["name"]][0]["draws"]) < n + 1:
                raise RuntimeError(f"{b['like']} has {len(likes[b['name']][0]['draws']) - 1} draws, fewer than the {n} asked for")
            out["blocks"].append({"name": b["name"], "source": f"draws of {os.path.basename(os.path.dirname(os.path.abspath(b['like'])))}/{os.path.basename(b['like'])}, block {likes[b['name']][1]}"})
        else:
            out["blocks"].append({"name": b["name"], "source": os.path.relpath(os.path.abspath(b["run"]))})
    for k in range(n + 1):
        control = k == n
        draw = {"task": k, "control": control, "blocks": {}}
        for b in blocks:
            name = b["name"]
            if "like" in b:
                D, src = likes[name]
                rec = D["draws"][k if not control else len(D["draws"]) - 1]
                if bool(rec["control"]) != control:
                    raise RuntimeError(f"{b['like']}: draw {rec['task']} is not the {'control' if control else 'draw'} this one lines up with")
                draw["blocks"][name] = dict(rec["blocks"][src])
                continue
            I = load_init(b["run"])
            if control:
                values = {nm: natural(v, sc) for nm, v, sc in zip(I["names"], I["x_hat"], I["scales"])}
                draw["blocks"][name] = {"chain": None, "step": None, "f_excess": 0.0, "values": values}
            else:
                c, i, f, x = pick_state(b["run"], k, seed)
                draw["blocks"][name] = {"chain": c, "step": i, "f_excess": f - float(I["f0"]),
                                        "values": {nm: natural(v, sc) for nm, v, sc in zip(I["names"], x, I["scales"])}}
        out["draws"].append(draw)
    return out


def held_values(draw):
    """``{name: natural value}`` of every parameter a draw holds. The same name in two blocks is an error: one of them would silently win."""
    out = {}
    for block, rec in draw["blocks"].items():
        for nm, v in rec["values"].items():
            if nm in out:
                raise RuntimeError(f"{nm} is held by two blocks of the draw ({block} and an earlier one)")
            out[nm] = float(v)
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------------
# The split of a joint problem's parameters
# ----------------------------------------------------------------------------------------------------------------------------------------------

def own_index(names, held, fixed=()):
    """Indices of the parameters that are sampled: every one of the joint problem that is neither held at a draw nor declared fixed. A held or fixed name the problem does not have is
    an error, because the value would be dropped without a word."""
    missing = [n for n in list(held) + list(fixed) if n not in names]
    if missing:
        raise RuntimeError(f"the joint problem has no parameter {', '.join(missing)}: it cannot be held at the draw")
    return [i for i, n in enumerate(names) if n not in held and n not in fixed]


def held_vector(names, scales, x, held):
    """*x* with every held parameter set to the draw's value, in the optimizer's coordinates."""
    out = np.array(x, float)
    for i, n in enumerate(names):
        if n in held:
            out[i] = coordinate(held[n], scales[i])
    return out


def own_sensitivities(sims, names, scales, x, own):
    """The model parameters each simulation is sensitive to through the *own* parameters alone: ``{id(sim): set}``. A refit moves only those, so the sensitivities with respect to
    the held ones (a few dozen, here) need not be integrated; with 9 sampled of 29 that is most of the cost. A simulation without the replay to say is left out (full sensitivities)."""
    lin = np.array([natural(v, s) for v, s in zip(x, scales)], float)
    out = {}
    for sim in sims:
        replay = getattr(sim, "replay", None)
        if replay is None or not hasattr(replay, "jacobian"):
            continue
        _v, J = replay.jacobian(lin)
        out[id(sim)] = {p for i, p in enumerate(replay.plain) if np.any(J[i, own] != 0)}
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------------
# What a cut run looks like from the chains
# ----------------------------------------------------------------------------------------------------------------------------------------------

def per_draw_diagnostics(files, names, burn, upto=None):
    """What a cut run's chains can say about themselves. Each chain samples a different conditional posterior, so R-hat *across* chains compares different things and is not a
    diagnostic; within a chain, the split R-hat (the two halves) and the bulk ESS are. Returns ``{name: {"rhat_worst", "ess_bulk_min", "ess_bulk_median"}}`` over the draws."""
    X, _G, _n = S.draws(files, burn=burn, upto=upto)
    out = {}
    for j, nm in enumerate(names):
        r = np.array([S.rhat(X[c:c + 1, :, j]) for c in range(X.shape[0])], float)
        e = np.array([S.ess_bulk(X[c:c + 1, :, j]) for c in range(X.shape[0])], float)
        r, e = r[np.isfinite(r)], e[np.isfinite(e)]
        out[str(nm)] = {"rhat_worst": float(r.max()) if len(r) else math.nan, "ess_bulk_min": float(e.min()) if len(e) else math.nan,
                        "ess_bulk_median": float(np.median(e)) if len(e) else math.nan}
    return out
