"""``Model_run.py --predict exact``: the exact prediction profile likelihood (PPL) of a model output at one time, seeded by the prediction ensemble.

For a model output z = g(theta) the exact pointwise 95% interval is {z : PPL(z) <= 1.9207} with PPL(z) = min{ NLL(theta) - NLL_min : g(theta) = z } (Kreutz, Raue and Timmer,
BMC Systems Biology 2012; check the reference before you cite it). ``--predict ensemble`` approximates it from inside: its members are feasible points, so every member's g lies
in the exact interval, and the exact interval can only be wider. This module finds the interval's endpoints: for each target and each side it solves the constrained fit g = z at a few
z and finds where the profile crosses the level.

How a point is solved (one process, one side, one target)
    The constraint is a quadratic penalty: one pseudo-residual (u - u_target) / sigma_p is appended to the engine's residuals and Jacobian (u = log g for a positive target, else g),
    sigma_p = rho * w with one stage rho = 1e-2 (w: the delta-method standard error of u, floored at a quarter of the ensemble's extent where g is not differentiable), and the engine's bounded LM (``Profile_lm.minimize``) solves it. The data objective
    ``f`` without the pseudo-row gives dnll = f - f0; the multiplier lam_u = d dnll / d u is the least-squares fit of the data gradient to du. Convergence is the Newton decrement only
    (``PRED_LM``): the penalty makes the projected gradient a poor test. A solve that ends because the LM step finds no model decrease at the tolerance floor, with the constraint met
    (|u - ut| / w <= 1e-3 and a predicted decrease <= 1e-8 nats), is *usable* (``floor_stall``): it is at the integration noise, and the multiplier check (``multiplier_check``) is the
    test of it.

How the crossing is found
    With an ensemble (``--predict-members``, ``--predict-out`` the folder of its member files) the extreme member on the side is the inside end of the bracket and the warm start: the
    first target is 10 % of the ensemble's extent (its distance from the optimum in u) beyond it, then Newton steps on the solved multipliers (1.25 (level - dnll) / lam, kept within
    [0.5 tol w, 0.5 extent]), then Hermite refinement of the bracket. A solved end within 2e-3 nats of the level closes the bracket. A solve that fails far beyond the level (dnll > 2 level)
    is bisected back, not retried. Without an ensemble (or with ``--predict-method walk``) the walk from the optimum by doubling steps from 1.96 w is used: slower, and it does not need
    members. A side's solves are written to ``exact_<target>_<side>.json`` as they finish and a relaunch resumes from them.

What is certified
    The inside end is a proof (a feasible point lies inside). The outside end is only as good as the optimizer: a solve that stalls above the constrained minimum gives an upper bound on the
    profile and so can look outside when it is not. The multiplier check, and restarting from other members, are the practical safeguards. The result reports ``contains_ensemble``: an
    exact endpoint inside the ensemble's edge is a mismatch between the evaluations (AMICI against the solver the members were drawn with), not a result.

Interface
    The command is the profile stage's, with ``--predict exact``:

        Model_run.py --optimize PROBLEM --backend amici --diagnostics PROFILE_ONLY --predict exact --predict-stage solve \\
            --predict-target NAME --predict-side up --predict-members members.json --predict-out member_files --predict-exact-dir DIR

    Stages: ``audit`` (the checks V4: dnll at the optimum and the extra output rows; V3: g against member 0's recorded line; V2: the analytic gradient of g against central differences),
    ``solve`` (one side of one target), ``collect`` (``python -m pyantigen.engine.Prediction_exact collect DIR``: the table of every finished side; needs no model).
    A project declares its targets in ``Modules/Predict_hooks.py``::

        def exact_targets(problem):
            return [{"name": "tracer_25h", "replicate": "Tracer_IV", "func": "peaknorm", "columns": ["[Tracer_Central]"], "times_h": [t_star],
                     "peak_rows": "data", "positive": True, "figure_key": "M5.2", "plot_t": 25.345}, ...]

    ``func`` is "column" (the first column at the row), "ratio" (the first column over the second, the second floored at ``floor`` of the target, default 1e-10, in the table's units; ``"floor": None`` for no floor), "peaknorm" (the column at the first row over its maximum
    at the replicate's data times, ``peak_rows`` "data"), or a callable ``h(table, target) -> float`` of a ``SimTable`` whose row i is ``times_h[i]``. dg/dtable is taken by central differences in
    column space, so any smooth function of the columns works. A quantity of several replicates (a drug arm minus its vehicle) names ``replicates`` = {name: times_h} in place of
    ``replicate`` / ``times_h``, and its func is a callable ``h({name: table}, target)``. A column may be a reaction id (that reaction's rate), and a replicate may be an arm outside
    the objective that ``exact_simulations(problem)`` declares in the same hooks module; either is integrated as a *side simulation*, which leaves the objective's own simulations and
    compiled models as they are. Any other quantity AMICI does not return is not a target. ``figure_key`` / ``plot_t`` name the ensemble line (a key of the member files) and its time, in the figure's own units, the member's g is read at.

    The store is the profile's own with a tag: ``PYANTIGEN_PROFILE_STORE_TAG`` defaults to ``exact`` here, the frozen sigma floors are taken from the untagged store (never calibrated afresh:
    that would be another likelihood), and the exact PPL anchors on the optimum of the fit it was started from.
"""
import json
import math
import os
import re
import shutil
import time

import numpy as np

from pyantigen.engine.Profile_record import DNLL_95 as LEVEL

ENV_OPTIONS = "PYANTIGEN_PREDICT_EXACT"      # the options of the stage, JSON, set by Prediction.check_arguments for the profile stage to read
DEFAULT_TAG = "exact"


# --------------------------------------------------------------------------------------------------------------------------------------------
# Pure logic (unit tested without a model)
# --------------------------------------------------------------------------------------------------------------------------------------------

def hermite_value(s, s0, d0, l0, s1, d1, l1):
    """Cubic Hermite interpolant of a curve with values d0, d1 and slopes l0, l1 at s0, s1."""
    h = s1 - s0
    t = (s - s0) / h
    return ((2 * t**3 - 3 * t**2 + 1) * d0 + (t**3 - 2 * t**2 + t) * h * l0 + (-2 * t**3 + 3 * t**2) * d1 + (t**3 - t**2) * h * l1)


def hermite_root(s0, d0, l0, s1, d1, l1, level=LEVEL):
    """The s in [s0, s1] where the Hermite interpolant equals *level*, by bisection; needs d0 <= level < d1."""
    if not (d0 <= level < d1):
        raise ValueError(f"no bracket: d0 {d0}, d1 {d1}, level {level}")
    a, b = s0, s1
    for _ in range(100):
        m = 0.5 * (a + b)
        if hermite_value(m, s0, d0, l0, s1, d1, l1) - level <= 0:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


def propose(points, w, level=LEVEL, tol_w=0.05, seed=1.96, grow=2.0, max_s=None, dtol=0.0):
    """What to solve next on one side of the prediction profile.

    *points* are the solved points of the side in outward coordinates s = direction * (u - u_hat) (u the constrained quantity, log g for a positive one):
    ``{"s", "d" (dnll), "l" (d dnll / d s), "usable"}``; the optimum (s = 0, d = 0, l = 0) is added here. *w* is the width scale (the delta standard error of u).
    Returns ``{"status": "extend" | "refine" | "done" | "open", "next": [s...], "root": s or None, "s_in", "s_out"}``.
    *dtol* (seeded path; 0 keeps the walk's rule): the side is also done when a solved (not seed) end of the bracket is within *dtol* nats of the level, the root error is then dtol / slope.
    """
    pts = sorted([p for p in points if p.get("usable")] + [{"s": 0.0, "d": 0.0, "l": 0.0}], key=lambda p: p["s"])
    inside = [p for p in pts if p["d"] <= level]
    p_in = max(inside, key=lambda p: p["s"])
    outs = [p for p in pts if p["d"] > level and p["s"] > p_in["s"]]
    if not outs:
        smax = max(p["s"] for p in pts)
        if max_s is not None and smax >= max_s:
            return {"status": "open", "next": [], "root": None, "s_in": p_in["s"], "s_out": None}
        nxt = max(smax * grow, seed * w) if smax <= 0 else smax * grow
        if max_s is not None:
            nxt = min(nxt, max_s)
        return {"status": "extend", "next": [nxt], "root": None, "s_in": p_in["s"], "s_out": None}
    p_out = min(outs, key=lambda p: p["s"])
    root = hermite_root(p_in["s"], p_in["d"], p_in["l"], p_out["s"], p_out["d"], p_out["l"], level)
    gap = p_out["s"] - p_in["s"]
    close = bool(dtol) and ((not p_in.get("seed") and p_in["s"] > 0 and level - p_in["d"] <= dtol) or (not p_out.get("seed") and p_out["d"] - level <= dtol))
    if gap <= tol_w * w or close:
        return {"status": "done", "next": [], "root": root, "s_in": p_in["s"], "s_out": p_out["s"]}
    nxt = min(max(root, p_in["s"] + 0.05 * gap), p_out["s"] - 0.05 * gap)
    return {"status": "refine", "next": [nxt], "root": root, "s_in": p_in["s"], "s_out": p_out["s"]}


def propose_seeded(points, scale, seeded, w, level=LEVEL, tol_w=0.05, max_s=None, dtol=2e-3):
    """The seeded path's proposal (``pred``): the ensemble's extreme member is the inside end of the bracket (a feasible point, ``seed`` True) and *scale* is its distance from
    the optimum in u (the width of the ensemble on this side; 1.96 w when there is no member). The first target is 10 % of *scale* beyond the seed; after that a solved inside
    point is extended by the Newton step on its own multiplier, 1.25 (level - dnll) / lam, kept within [0.5 tol_w w, 0.5 scale] so a bad slope never makes a long step.
    Once a solved point is outside the level the bracket is refined as in ``propose``. The seed's own dnll is an upper bound of the profile there and is not used for a step."""
    pts = sorted([p for p in points if p.get("usable")] + [{"s": 0.0, "d": 0.0, "l": 0.0}], key=lambda p: p["s"])
    p_in = max([p for p in pts if p["d"] <= level], key=lambda p: p["s"])
    if any(p["d"] > level and p["s"] > p_in["s"] for p in pts):
        return propose(points, w, level, tol_w, max_s=max_s, dtol=dtol)
    if max_s is not None and p_in["s"] >= max_s:
        return {"status": "open", "next": [], "root": None, "s_in": p_in["s"], "s_out": None}
    if p_in.get("seed") or p_in["s"] <= 0:
        nxt = 1.1 * scale if seeded else scale
    else:
        step = 1.25 * (level - p_in["d"]) / p_in["l"] if p_in["l"] > 0 else 0.25 * scale
        nxt = p_in["s"] + min(max(step, 0.5 * tol_w * w), 0.5 * scale)
    if max_s is not None:
        nxt = min(nxt, max_s)
    return {"status": "extend", "next": [nxt], "root": None, "s_in": p_in["s"], "s_out": None}


FLOOR_PRED = 1e-8      # a solve that stopped with no model decrease available, a predicted decrease below this many nats ...


FLOOR_CERR = 1e-3      # ... and the constraint met to this |u - ut| / w (one penalty stage at rho 1e-2 leaves about 1.5e-4), is at the solver's tolerance floor: usable (the multiplier check below is the test of it)


def floor_stall(verdict, reason, cerr):
    """True for a solve that is not 'converged' only because the LM step finds no model decrease at the tolerance floor (integration noise), with the constraint met."""
    if verdict == "converged" or cerr is None or not cerr <= FLOOR_CERR:
        return False
    m = re.search(r"no model decrease available \(pred ([0-9.eE+-]+)", reason or "")
    return bool(m) and float(m.group(1)) <= FLOOR_PRED


def reassess(rec):
    """A solve record under the current usability rule (an older file's floor-stalled solves become usable)."""
    if not rec.get("usable") and floor_stall(rec.get("verdict"), rec.get("reason"), rec.get("cerr")) and math.isfinite(rec.get("dnll", float("inf"))):
        return dict(rec, usable=True, floor_stall=True)
    return rec


def multiplier_check(points):
    """d dnll against the trapezoid of the multiplier between consecutive usable solved points (outward coordinates; the optimum is the first): a stalled solve that is not at
    the constrained optimum shows as a gap between the two. Returns ``[(s_a, s_b, delta dnll, trapezoid)]``; the trapezoid of a convex profile exceeds the change (by 20 % from the optimum, a few % between solved points on the model it was tried on); it is a diagnostic, not a gate."""
    pts = sorted([p for p in points if p.get("usable") and not p.get("seed")] + [{"s": 0.0, "d": 0.0, "l": 0.0}], key=lambda p: p["s"])
    return [(a["s"], b["s"], b["d"] - a["d"], 0.5 * (a["l"] + b["l"]) * (b["s"] - a["s"])) for a, b in zip(pts, pts[1:])]


FAR = 2.0     # an unconverged solve whose dnll is beyond FAR * level (or not finite) is a failed far step: bisected back, not continued


def _far_failed(p, level):
    return (not p["usable"]) and not (math.isfinite(p["d"]) and p["d"] <= FAR * level)


def point_from_records(recs, u_hat, direction):
    """A serial_crossing point from the solve records of one target (the first solve, then its warm restarts): the last record counts, ``tries`` is their number."""
    r = recs[-1]
    u = r.get("u", r["u_target"])
    return {"s": direction * (u - u_hat), "d": r.get("dnll", float("inf")), "l": direction * r.get("lam_u", 0.0), "usable": bool(r.get("usable")), "x": r.get("x"), "u": u,
            "s_target": direction * (r["u_target"] - u_hat), "tries": len(recs)}


def restore_points(solved, u_hat, direction):
    """The points of an interrupted side from the solve records written so far (one point per distinct target, in the order first solved)."""
    groups = {}
    for r in solved:
        groups.setdefault(r["u_target"], []).append(reassess(r))
    return [point_from_records(g, u_hat, direction) for g in groups.values()]


def serial_crossing(solve, u_hat, w, direction, level=LEVEL, rounds=8, tol_w=0.05, max_s=None, log=None, retries=2, retry_kw=None, points=None, proposer=None):
    """One side, one solve per round. *solve(u_target, start)* -> ``{"u", "dnll", "lam_u", "usable", "x"}`` with u the attained constrained quantity and
    lam_u = d dnll / d u. Returns ``(result of the last propose, list of points)``; a point is ``{"s", "d", "l", "usable", "x", "u", "s_target", "tries"}``.

    A solve that does not converge is continued from its last iterate (*retries* times) unless it ended far beyond the level (dnll > FAR * level): that was a step
    too long for the penalty continuation, and the next proposal is bisected between the last usable point and the failed target instead.
    *points* resumes an interrupted side (restore_points); points that still owe warm restarts get them first. *proposer(points)* replaces ``propose`` (the seeded path)."""
    say = log or (lambda *_: None)
    pts, res = [dict(p) for p in (points or [])], None
    prop = proposer or (lambda ps: propose(ps, w, level, tol_w, max_s=max_s))
    for p in pts:
        p["far"] = _far_failed(p, level)
        while not p["usable"] and not p["far"] and p.get("x") and p["tries"] <= retries:
            say(f"resume: warm restart of the unconverged point s = {p['s_target']}")
            rec = solve(u_hat + direction * p["s_target"], p["x"], **(retry_kw or {}))
            p.update(s=direction * (rec["u"] - u_hat), d=rec["dnll"], l=direction * rec["lam_u"], usable=bool(rec["usable"]), x=rec["x"], u=rec["u"], tries=p["tries"] + 1)
            p["far"] = _far_failed(p, level)
    for k in range(rounds):
        res = prop(pts)
        say(f"round {k}: {res['status']} next {res['next']} root {res['root']}")
        if res["status"] in ("done", "open") or not res["next"]:
            break
        fails = [p["s_target"] for p in pts if p["far"] and p["s_target"] > res["s_in"]]
        if fails and res["next"][0] >= min(fails):             # the proposal is at or beyond a step that already failed far: bisect between the bracket's inner end and it
            f = min(fails)
            if f - res["s_in"] <= tol_w * w:
                res = dict(res, status="stuck")
                say(f"round {k}: stuck: the failed step s = {f} is within {tol_w} w of the last usable point s = {res['s_in']}")
                break
            res = dict(res, next=[0.5 * (res["s_in"] + f)])
            say(f"round {k}: the step to s = {f} failed far beyond the level; bisecting to s = {res['next'][0]}")
        if any((not p["usable"]) and not p["far"] and abs(p["s_target"] - res["next"][0]) <= 1e-9 * max(w, 1.0) + 1e-6 * w for p in pts):   # the targets, not the attained s: they differ by the constraint error
            res = dict(res, status="stuck")                    # the proposal repeats a point that did not converge after its warm-started retries
            say(f"round {k}: stuck at s = {res['next'][0]}: unconverged after {retries} warm restarts")
            break
        for s in res["next"]:
            usable_pts = [p for p in pts if p["usable"] and p["s"] <= s]
            start = max(usable_pts, key=lambda p: p["s"])["x"] if usable_pts else None
            rec = solve(u_hat + direction * s, start)
            tries = 1
            while not rec["usable"] and rec.get("x") and tries <= retries and math.isfinite(rec["dnll"]) and rec["dnll"] <= FAR * level:
                rec = solve(u_hat + direction * s, rec["x"], **(retry_kw or {}))        # an unconverged solve is continued from where it stopped, never repeated from the same start
                tries += 1
            p = {"s": direction * (rec["u"] - u_hat), "d": rec["dnll"], "l": direction * rec["lam_u"], "usable": bool(rec["usable"]), "x": rec["x"], "u": rec["u"],
                 "s_target": s, "tries": tries}
            p["far"] = _far_failed(p, level)
            pts.append(p)
    else:
        res = prop(pts)
    return res, pts


PRED_RETRY_EVALS = 150


# ONE penalty stage (the prototype's traces of 2026-12-02/03, on a model with 18 fitted parameters): the second stage (rho 1e-3) changed the data dnll by 2e-4 nats, below the bracket's
# 2e-3 closing tolerance, and cost 33 to 41 % of a solve (about 160 s per AMICI evaluation); the (u, dnll) pair a solve reports is a true point of the profile whatever its small constraint miss
# (about 1e-5 in u), and ``dnll_at_target`` adds the multiplier's correction to the target. The Newton test is 1e-4 nats in the last stage too: at 1e-5, the noise floor, passing it was a coin
# flip, and a failing solve spent 6 to 12 more evaluations on rejected steps and ended as a floor stall. The old settings were rhos (1e-2, 1e-3) and strict_newton_tol 1e-5.
PRED_RHOS = (1e-2,)                                                        # a stage 1e-4 made the penalty gradient exceed the solver's noise


PRED_LM = {"pg_loose": 1e12, "strict_pg_loose": 1e12, "newton_tol": 1e-4, "strict_newton_tol": 1e-4}   # convergence = the Newton decrement only (see solve_point)


def floor_w(w, extent):
    """The scale w of the penalty and the step clamps: the delta standard error, but not under a quarter of the ensemble's extent on the side. Where g is not differentiable (a tie of the
    normalization's maximum at the optimum) the delta sd is about 1e-12 and sigma_p = rho w and the step limits would be 1e-14: no solve is made. w only scales the penalty and the steps."""
    return max(w, 0.25 * extent)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Ensemble seeds
# ---------------------------------------------------------------------------------------------------------------------------------------------

def ensemble_seeds(target, members_json, member_dir, names, scales, level=LEVEL):
    """The members of the ensemble (``members_json``, its member files in ``member_dir``) inside the level, each as ``{"id", "g", "dnll", "x"}``: g from the member's recorded line
    ``target['figure_key']`` at ``target['plot_t']`` (the figure's own units), x its parameters in optimizer space. A member is a feasible point, so its g lies inside the exact interval."""
    from pyantigen.engine import Prediction_members as PM
    meta = PM.read(members_json)
    PM.need(meta, "the seeded exact prediction profile", PM.DNLL_KINDS)      # a chain's states are not points of this objective's profile
    if list(meta["names"]) != list(names) or list(meta["scales"]) != list(scales):
        raise RuntimeError(f"{members_json} was made for other parameters or scales than this problem")
    from pyantigen.engine import Prediction_stamp as PS
    out = []
    for r in meta["members"]:
        vals, f = r.get("values"), os.path.join(member_dir, f"member_{r['id']}.npz")
        if not vals or r.get("dnll") is None or not r["dnll"] <= level or not os.path.exists(f):
            continue
        stamp = PS.read(f)
        if stamp is not None and stamp["member"] != PS.values_digest(vals):
            raise RuntimeError(f"{f} was made with other parameter values than {members_json} has for member {r['id']}")
        with np.load(f, allow_pickle=True) as d:
            t, y = np.asarray(d[target["figure_key"] + ":t"], float), np.asarray(d[target["figure_key"] + ":y"], float)
        if not (t.min() <= target["plot_t"] <= t.max()):
            continue
        x = [math.log10(vals[n]) if sc == "log10" else float(vals[n]) for n, sc in zip(names, scales)]
        out.append({"id": r["id"], "g": float(np.interp(target["plot_t"], t, y)), "dnll": float(r["dnll"]), "x": x})
    return out


def seed_point(seeds, u_hat, direction, positive):
    """The extreme member on one side as a bracket point (``seed`` True); None when no member lies beyond the optimum. Its slope is the quadratic one, 2 d / s."""
    best = None
    for m in seeds:
        u = math.log(m["g"]) if positive and m["g"] > 0 else m["g"]
        s = direction * (u - u_hat)
        if s > 0 and (best is None or s > best[0]):
            best = (s, m, u)
    if best is None:
        return None
    s, m, u = best
    d = min(max(m["dnll"], 0.0), LEVEL)
    return {"s": s, "d": d, "l": 2.0 * d / s, "usable": True, "x": m["x"], "u": u, "s_target": s, "tries": 0, "far": False, "seed": m["id"], "g": m["g"]}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Targets: g = h(simulation table rows at given times)
# ---------------------------------------------------------------------------------------------------------------------------------------------

FUNCS = {"column": None, "ratio": None, "peaknorm": None}      # filled below, after the functions


def _func(func):
    return func if callable(func) else FUNCS[func]


def _rows(table, times_h):
    T = np.asarray(table["time"], float)
    rows = [int(np.argmin(np.abs(T - t))) for t in times_h]
    for t, i in zip(times_h, rows):
        if abs(T[i] - t) > 1e-6 * max(abs(t), 1.0):
            raise RuntimeError(f"the table has no row at t = {t} h (nearest {T[i]}): the replicate's extra_times were not applied")
    return rows


def h_column(tbl, tg):
    return float(tbl[tg["columns"][0]][0])


RATIO_FLOOR = 1e-10      # the default floor of a ratio's denominator, in the units of the table (the figure's np.maximum(den, 1e-10))


def h_ratio(tbl, tg):
    """The first column over the second, the second taken as no less than the target's ``floor`` (default :data:`RATIO_FLOOR`). A model in smaller units than the default
    assumes sets its own floor, or ``"floor": None`` for none, and then a denominator of exactly 0 has no ratio and raises."""
    a, b = tg["columns"]
    den = float(tbl[b][0])
    floor = tg["floor"] if "floor" in tg else RATIO_FLOOR
    if floor is not None:
        den = max(den, float(floor))
    if den == 0:
        raise RuntimeError(f"target {tg.get('name')}: {b} is 0 at t = {tg['times_h'][0]} h and the target has no floor, so the ratio {a} / {b} has no value there")
    return float(tbl[a][0]) / den


def h_peaknorm(tbl, tg):
    """Row 0 is t*, the other rows are the data times: the column at t* over its maximum at the data times (Loss_config.normalize_to_peak; the figure's panel f draws it so,
    and the curve passes 1.0 between samples)."""
    y = np.asarray(tbl[tg["columns"][0]], float)
    peak = float(np.max(y[1:]))
    return float(y[0] / peak) if peak > 0 else 0.0


def _g_and_grad(H, parts, columns, p_lin, scales):
    """``(g, dg/dx)`` of g = H({key: SimTable of the rows}) over ``parts`` = {key: (table, D, times_h)}, D = d(table)/d(p_lin) of shape (rows, columns, K).

    dg/dtable by central differences in column space (no integration), contracted with that table's D, then the chain factor to the optimizer space (ln10 * p for log10)."""
    from pyantigen.engine.Analytic_gradient import SimTable
    rows = {k: _rows(table, times) for k, (table, _D, times) in parts.items()}
    subs = {k: np.array(table.data[rows[k]], float) for k, (table, _D, _times) in parts.items()}

    def value(changed):
        """g with the rows of *changed* = {key: perturbed rows} in place of the table's."""
        return H({k: SimTable(parts[k][0].colnames, changed.get(k, subs[k])) for k in parts})
    g0 = value({})
    dgp = np.zeros(next(iter(parts.values()))[1].shape[2])
    for key, (table, D, _times) in parts.items():
        for i, r in enumerate(rows[key]):
            for c in (table.colnames.index(c) for c in columns):
                v = subs[key][i, c]
                scale = float(np.max(np.abs(table.data[:, c])))
                h = 1e-6 * max(abs(v), 1e-9 * scale, 1e-300)
                up, dn = subs[key].copy(), subs[key].copy()
                up[i, c] += h
                dn[i, c] -= h
                dgp += (value({key: up}) - value({key: dn})) / (2.0 * h) * D[r, c, :]
    chain = np.array([math.log(10.0) * p if s == "log10" else 1.0 for p, s in zip(np.asarray(p_lin, float), scales)])
    return g0, dgp * chain


def g_and_grad(tg, table, D, p_lin, scales):
    """``(g, dg/dx)`` for a target *tg* of one replicate, from its simulation table (SimTable) and D = d(table)/d(p_lin)."""
    H = _func(tg["func"])
    return _g_and_grad(lambda tbls: H(tbls[None], tg), {None: (table, D, tg["times_h"])}, tg["columns"], p_lin, scales)


def g_and_grad_multi(tg, stash, p_lin, scales):
    """``(g, dg/dx)`` for a target of several replicates (``tg["replicates"]`` = {name: times_h}): ``tg["func"]`` is a callable h({name: SimTable}, target) whose table *name* has
    row i at ``times_h[i]``; *stash* is {name: (table, D)}."""
    parts = {name: (stash[name][0], stash[name][1], times) for name, times in tg["replicates"].items()}
    return _g_and_grad(lambda tbls: tg["func"](tbls, tg), parts, tg["columns"], p_lin, scales)


def _needs_side(provider, rep, tg):
    sim = provider.sims.get(rep)
    columns = getattr(sim, "columns", None)
    return sim is None or (columns is not None and not set(tg["columns"]) <= set(columns))


def side_columns(provider, targets):
    """``{replicate: columns}`` of the simulations outside the objective that *targets* need: every column any target reads from that replicate that way, in a fixed order, so
    that all runs (the audit, each side of each target) compile and use the same model."""
    out = {}
    for t in targets:
        if t["func"] == "param":
            continue
        for rep, _times in _target_times(t):
            if _needs_side(provider, rep, t):
                out.setdefault(rep, set()).update(t["columns"])
    return {rep: sorted(cols) for rep, cols in out.items()}


def side_simulations(provider, columns, extra, log=None):
    """Build the side simulations ``{replicate: columns}``. A replicate of the objective is used as the fit built it; any other comes from *extra* (the project's
    ``exact_simulations``), its model built here the way the fit builds an arm's."""
    out = {}
    for name, cols in columns.items():
        if name in provider.replicates:
            replicate, model = provider.replicates[name], provider.models[name]
        elif name in extra:
            replicate, model = _build_arm(provider, extra[name])
        else:
            raise RuntimeError(f"a target reads replicate {name!r}, which is neither in the objective nor in the project's exact_simulations")
        if log:
            log(f"[exact] side simulation {name}: {len(cols)} output(s)")
        out[name] = provider.side_simulation(name, replicate, model, cols)
    return out


def _build_arm(provider, replicate):
    """``(replicate, model)`` of an arm that is not in the objective, built as ``Optimize`` builds the fit's arms."""
    from pyantigen.engine.Event_times import attach_event_times
    from pyantigen.engine.Optimize import OptRoadRunnerProxy, remember_parameter_baseline
    from pyantigen.generate.TelluriumGen import TelluriumGen
    replicate = dict(replicate)                 # the hooks below write into it
    df_dict = replicate["Data"](replicate, provider.paths["data_path"])
    try:
        events = replicate["Events"](replicate, df_dict, r_ic=None)
    except TypeError:
        events = replicate["Events"](replicate, df_dict)
    r = TelluriumGen(provider.model_text + "\n" + events, provider.paths)
    replicate["Update_parameters"](OptRoadRunnerProxy(r, provider.param_names), replicate)
    remember_parameter_baseline(r)
    attach_event_times(replicate, r)
    return replicate, {"r_ic": None, "r": r, "df_dict": df_dict, "events": events}


def _target_times(tg):
    """[(replicate, times_h)]: the rows a target reads."""
    return list(tg["replicates"].items()) if "replicates" in tg else [(tg["replicate"], tg["times_h"])]


class PPLEvaluator:
    """One AMICI pass per call: the engine's (f, r, J) and g and dg/dx for the named targets from the same simulation tables."""

    def __init__(self, provider, scales, targets, log=None, side=None):
        """*side*: ``{replicate: simulation outside the objective}`` (:func:`side_simulations`); a target reads a replicate from it when the objective has no such simulation or that
        simulation lacks one of the target's columns."""
        from pyantigen.engine import Profile_lm as LM
        self.provider, self.scales = provider, list(scales)
        self.targets = {t["name"]: t for t in targets}
        self.base = LM.amici_evaluate(provider, scales, log=log)
        self.stash, self.side, self.side_stash = {}, dict(side or {}), {}
        self.from_side = {(t["name"], rep) for t in self.targets.values() if t["func"] != "param" for rep, _times in _target_times(t) if _needs_side(provider, rep, t)}
        missing = sorted({rep for _n, rep in self.from_side} - set(self.side))
        if missing:
            raise ValueError(f"no simulation gives the targets' columns of {missing}: a replicate outside the objective is declared in exact_simulations, a reaction rate needs a side simulation")
        from pyantigen.engine.Analytic_gradient import _data_times
        for tg in self.targets.values():
            if "replicates" in tg and (not callable(tg["func"]) or tg.get("peak_rows")):
                raise ValueError(f"target {tg['name']!r}: a target of several replicates needs a callable func h({{name: table}}, target) and no peak_rows")
            if tg.get("peak_rows") == "data":               # the rows the peak is taken over: the replicate's data times; row 0 stays t*
                sim = provider.sims[tg["replicate"]]
                dt = sorted(float(t) for t in _data_times(provider.groups, provider.replicates, provider.models, tg["replicate"], sim.t_first, sim.t_last))
                tg["times_h"] = [tg["times_h"][0]] + dt
        for name, sim in provider.sims.items():
            orig = sim.tables

            def tables(*a, _orig=orig, _name=name, **k):
                out = _orig(*a, **k)
                self.stash[_name] = out
                return out
            sim.tables = tables

    def add_times(self):
        """Ask each replicate for the rows its targets need (``extra_times`` is read at every call, inside the tracked window)."""
        for tg in self.targets.values():
            if tg["func"] == "param":
                continue
            for name, times in _target_times(tg):
                sim = self.side[name] if (tg["name"], name) in self.from_side else self.provider.sims[name]
                sim.extra_times = sorted(set(sim.extra_times) | {float(t) for t in times})

    def full(self, x, names=None):
        from pyantigen.engine.Optimize import _to_linear
        x = np.asarray(x, float)
        self.stash.clear()
        out = self.base(x)
        if out is None:
            return None
        f, r, J = out
        p_lin = np.asarray(_to_linear(x, self.scales), float)
        gs = {}
        names = list(self.targets) if names is None else list(names)       # None: every target; []: none (a fit needs the objective, not the targets)
        if not self._run_side(p_lin, sorted({rep for n, rep in self.from_side if n in names})):
            return None
        for name in names:
            tg = self.targets[name]
            if tg["func"] == "param":
                dg = np.zeros(len(x))
                dg[tg["index"]] = 1.0
                gs[name] = (float(x[tg["index"]]), dg)
            elif "replicates" in tg:
                gs[name] = g_and_grad_multi(tg, {rep: self._read(name, rep) for rep in tg["replicates"]}, p_lin, self.scales)
            else:
                table, D = self._read(name, tg["replicate"])
                gs[name] = g_and_grad(tg, table, D, p_lin, self.scales)
        return f, r, J, gs

    def _run_side(self, p_lin, reps):
        """Integrate the side simulations *reps* at *p_lin*; False when one fails (a rejected step, as a failed evaluation of the objective is)."""
        from pyantigen.engine.Analytic_gradient import AnalyticGradientError
        self.side_stash.clear()
        for rep in reps:
            try:
                p = self.provider
                self.side_stash[rep] = self.side[rep].tables(p_lin, p.groups, p.replicates, p.models)
            except (AnalyticGradientError, RuntimeError, FloatingPointError):
                return False
        return True

    def _read(self, name, rep):
        return self.side_stash[rep] if (name, rep) in self.from_side else self.stash[rep]

    def augmented(self, name, z, sigma_p):
        """``(evaluate, store)``: evaluate(x) -> (f_aug, r_aug, J_aug) | None for the LM, store[x.tobytes()] -> the data f, g and the pseudo-residual."""
        tg = self.targets[name]
        positive = bool(tg.get("positive"))
        ut = math.log(z) if positive else z
        store = {}

        def evaluate(x):
            out = self.full(x, [name])
            if out is None:
                return None
            f, r, J, gs = out
            g, dg = gs[name]
            if positive:
                if not g > 0:
                    return None
                u, du = math.log(g), dg / g
            else:
                u, du = g, dg
            rps = (u - ut) / sigma_p
            store[np.asarray(x, float).tobytes()] = {"f": float(f), "g": float(g), "u": float(u), "rps": float(rps), "sigma_p": sigma_p,
                                                     "grad_f": np.asarray(J, float).T @ np.asarray(r, float), "du": np.asarray(du, float)}
            return f + 0.5 * rps * rps, np.append(r, rps), np.vstack([J, du / sigma_p]),
        return evaluate, store


def solve_point(ev, name, x_start, lb, ub, z, w_u, f0, rhos=(1e-2, 1e-3, 1e-4), max_evals=40, deadline=None, log=None, lm=None):
    """One constrained solve g = z by continuation in sigma_p = rho * w_u. Returns a record with the data dnll, the attained g and u, lam_u = d dnll / d u.

    *lm*: extra LmSettings fields. The penalty makes the projected gradient a poor test of convergence: it carries a term (u - ut) / sigma_p^2 * du that a constraint
    error of 1e-8 turns into 1e2..1e4 nats per decade, and the solver cannot move g by less than its own integration noise. PRED_LM below tests the Newton decrement
    (the nats a full step would still gain on the penalised objective) alone."""
    from pyantigen.engine.Profile_lm import LmSettings, minimize
    x = np.array(x_start, float)
    evals, res, store, sp = 0, None, None, None
    t0 = time.time()
    for i, rho in enumerate(rhos):
        sp = rho * w_u
        evaluate, store = ev.augmented(name, z, sp)
        res = minimize(evaluate, np.clip(x, lb, ub), lb, ub, np.arange(len(x)), LmSettings(**{"max_evals": max_evals, **(lm or {})}), strict=(i == len(rhos) - 1),
                       deadline=deadline, log=log)
        evals += res.evals
        if not math.isfinite(res.f):
            return {"usable": False, "verdict": "failed", "x": x.tolist(), "evals": evals, "seconds": time.time() - t0}
        x = np.array(res.x, float)
    rec = store.get(x.tobytes())
    if rec is None:
        return {"usable": False, "verdict": "no record", "x": x.tolist(), "evals": evals, "seconds": time.time() - t0}
    cerr = abs(rec["rps"]) * sp / w_u                      # |u - ut| / w_u
    lam_pen = -rec["rps"] / sp                             # d dnll / d u from the penalty term: its error grows as 1 / sigma_p when the stationarity is only converged to a tolerance
    free = ~((x <= lb + 1e-12) | (x >= ub - 1e-12))
    du, gf = rec["du"][free], rec["grad_f"][free]
    lam_u = float(du @ gf / (du @ du)) if du @ du > 0 else lam_pen   # least-squares multiplier from the data gradient: grad f = lam * du at a constrained optimum
    stall = floor_stall(res.verdict, res.reason, cerr)
    usable = (res.verdict == "converged" and cerr <= 1e-2) or stall
    ut = math.log(z) if ev.targets[name].get("positive") else z
    return {"usable": bool(usable), "floor_stall": bool(stall), "dnll_at_target": rec["f"] - f0 + lam_u * (ut - rec["u"]), "verdict": res.verdict, "pg": res.pg, "reason": res.reason, "x": x.tolist(), "f": rec["f"], "dnll": rec["f"] - f0, "g": rec["g"], "u": rec["u"],
            "lam_u": lam_u, "lam_penalty": lam_pen, "cerr": cerr, "evals": evals, "seconds": time.time() - t0, "bound_active": [bool(a) for a in ((x <= lb + 1e-12) | (x >= ub - 1e-12))]}


def share_floors(store_dir, log):
    """A tagged store (PYANTIGEN_PROFILE_STORE_TAG) is a second store of the same problem: it takes the frozen sigma floors of the untagged one, as the ridge re-walks do, so the
    likelihood is the profile's. Refuses when there are none to take: floors calibrated afresh at another point would be another likelihood."""
    import shutil
    tag = (os.environ.get("PYANTIGEN_PROFILE_STORE_TAG") or "").strip()
    dst = os.path.join(store_dir, "floors.pkl")
    if not tag or os.path.exists(dst):
        return
    run_dir, leaf = os.path.split(os.path.normpath(store_dir))
    if not run_dir.endswith("_" + tag):
        raise RuntimeError(f"store {store_dir} does not end in _{tag}/{leaf}: cannot find the untagged store to take floors from")
    src = os.path.join(run_dir[: -len(tag) - 1], leaf, "floors.pkl")
    if not os.path.exists(src):
        raise RuntimeError(f"no floors.pkl at {src}: refusing to calibrate new floors (a different likelihood from the profile's)")
    os.makedirs(store_dir, exist_ok=True)
    tmp = f"{dst}.{os.getpid()}.tmp"
    shutil.copyfile(src, tmp)
    try:
        os.link(tmp, dst)                                  # another task may have got there first; theirs wins
    except FileExistsError:
        pass
    finally:
        os.remove(tmp)
    log(f"[exact] floors.pkl copied from {src}")


def write_meta(store_dir, names, scales, lb, ub, xb, stamp, fit_method):
    """What Profile_amici.run writes on a fresh store (the anchor optimum the later checks compare with), from the same fields."""
    mp = os.path.join(store_dir, "meta.json")
    if os.path.exists(mp):
        return
    meta = {"names": list(names), "scales": list(scales), "x": [float(v) for v in xb], "lb": [None if not math.isfinite(v) else float(v) for v in lb],
            "ub": [None if not math.isfinite(v) else float(v) for v in ub], "floors": stamp, "fit_method": fit_method}
    tmp = f"{mp}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(meta, fh)
    os.replace(tmp, mp)


FUNCS.update(column=h_column, ratio=h_ratio, peaknorm=h_peaknorm)


def _bounds(bounds):
    lb = np.array([(-math.inf if b is None or b[0] is None else b[0]) for b in bounds], float)
    ub = np.array([(math.inf if b is None or b[1] is None else b[1]) for b in bounds], float)
    return lb, ub


def _dump(path, obj):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------------------------------------------------------------

def read_options():
    raw = os.environ.get(ENV_OPTIONS)
    if not raw:
        raise RuntimeError(f"--predict exact: {ENV_OPTIONS} is not set (Prediction.check_arguments sets it)")
    return json.loads(raw)


def project_targets(problem):
    """The targets the project declares (``Modules.Predict_hooks.exact_targets(problem)``), as fresh dicts."""
    from pyantigen.engine import Prediction
    hooks = Prediction.project_hooks()
    fn = getattr(hooks, "exact_targets", None) if hooks is not None else None
    if fn is None:
        raise RuntimeError("--predict exact needs Modules/Predict_hooks.py to define exact_targets(problem) (see pyantigen.engine.Prediction_exact)")
    return [dict(t) for t in fn(problem)]


def project_simulations(problem):
    """The arms outside the objective the project's targets read (``Modules.Predict_hooks.exact_simulations(problem)``, ``{name: replicate}``); none when it is not defined."""
    from pyantigen.engine import Prediction
    hooks = Prediction.project_hooks()
    fn = getattr(hooks, "exact_simulations", None) if hooks is not None else None
    return dict(fn(problem)) if fn else {}


def make_evaluator(opt, provider, scales, targets, log=None):
    """The :class:`PPLEvaluator` of *targets*, with the side simulations they need (their columns taken over all the project's targets, see :func:`side_columns`)."""
    wanted = side_columns(provider, targets)
    side = {}
    if wanted:                      # the project's targets are read only when one of *targets* needs a side simulation: a run without targets needs no hook
        columns = side_columns(provider, project_targets(opt.get("problem")))
        side = side_simulations(provider, {rep: columns[rep] for rep in wanted}, project_simulations(opt.get("problem")), log=log)
    return PPLEvaluator(provider, scales, targets, side=side)


def _out_dir(opt):
    d = opt.get("exact_dir") or os.path.join("results", "predict_exact", opt.get("problem") or "problem")
    os.makedirs(d, exist_ok=True)
    return d


def stage_audit(opt, provider, names, lb, ub, scales, xb, store_dir, meta, log):
    """V4: f at the optimum, with and without the extra output rows (they must not change it); V3: g against member 0's recorded line (needs figure_key, --predict-out);
    V2: the analytic dg/dx against central differences, 3 parameters of the largest |dg| (step ``audit_step`` decades, default 0.01; a mismatch that goes away at a smaller step is a
    kink of g, such as the switch of a peak row, not an error of the gradient). ``target`` limits the audit to the targets whose name starts with it (the three parameters of V2 are
    then picked from the first of them, and the file is audit_<prefix>.json)."""
    prefix = opt.get("target") or ""
    targets = [t for t in project_targets(opt.get("problem")) if t["name"].startswith(prefix)]
    if not targets:
        raise RuntimeError(f"no exact target name starts with {prefix!r}")
    ev = make_evaluator(opt, provider, scales, targets, log=log)
    rep = {"problem": opt.get("problem"), "x": xb.tolist(), "names": list(names)}
    t0 = time.time()
    f_a = ev.base(xb)[0]
    rep["f_without_extra_times"], rep["f_store_anchor"], rep["seconds_one_eval"] = float(f_a), meta.get("f"), time.time() - t0
    ev.add_times()
    f_b, r, J, gs = ev.full(xb)
    rep["f_with_extra_times"] = float(f_b)
    rep["V4"] = {"f_minus_store_anchor": None if meta.get("f") is None else float(f_b - meta["f"]), "extra_times_change_f": float(f_b - f_a)}
    log(f"[exact] audit V4: f {f_b:.9f}; store anchor {meta.get('f')}; with extra rows minus without {f_b - f_a:+.3e}")
    rep["V3"] = {}
    for name, (g, dg) in gs.items():
        tg = ev.targets[name]
        f0 = os.path.join(opt["files"], "member_0.npz") if opt.get("files") else None
        if tg.get("figure_key") and f0 and os.path.exists(f0):
            with np.load(f0, allow_pickle=True) as d:
                t, y = np.asarray(d[tg["figure_key"] + ":t"], float), np.asarray(d[tg["figure_key"] + ":y"], float)
            v = float(np.interp(tg["plot_t"], t, y))
            rep["V3"][name] = {"g": float(g), "line_value": v, "rel_diff": abs(g - v) / max(abs(v), 1e-300)}
            log(f"[exact] audit V3 {name}: g {g:.6g}; line {tg['figure_key']} at {tg['plot_t']} = {v:.6g}; rel diff {rep['V3'][name]['rel_diff']:.2e}")
    pick = np.argsort(-np.abs(gs[next(iter(gs))][1]))[:3]
    h = float(opt.get("audit_step") or 0.01)
    rep["V2"], rep["V2_step"] = {}, h
    for k in pick:
        up, dn = xb.copy(), xb.copy()
        up[k] += h
        dn[k] -= h
        fu, fd = ev.full(up), ev.full(dn)
        if fu is None or fd is None:
            rep["V2"][names[k]] = "an evaluation failed"
            continue
        row = {}
        for name in gs:
            fdv = (fu[3][name][0] - fd[3][name][0]) / (2 * h)
            an = gs[name][1][k]
            row[name] = {"analytic": float(an), "fd": float(fdv), "rel_err": float(abs(an - fdv) / max(abs(fdv), 1e-12 * abs(gs[name][0]) + 1e-300))}
        rep["V2"][names[k]] = row
        log(f"[exact] audit V2 {names[k]}: max rel err over targets {max(v['rel_err'] for v in row.values()):.2e}")
    rep["f0"], rep["seconds"] = float(f_b), time.time() - t0
    fname = "audit" + (f"_{prefix.rstrip('_')}" if prefix else "") + ("" if h == 0.01 else f"_step{h:g}") + ".json"
    _dump(os.path.join(_out_dir(opt), fname), rep)
    log(f"[exact] audit written to {os.path.join(_out_dir(opt), fname)}")
    return {"f0": float(f_b)}


def stage_solve(opt, provider, names, lb, ub, scales, xb, store_dir, meta, log):
    """The exact PPL endpoint of one target on one side (options ``target``, ``side``; with an ensemble the seeded path, else the walk); written to exact_<target>_<side>.json."""
    tname, direction = opt["target"], (1 if opt.get("side", "up") == "up" else -1)
    targets = [t for t in project_targets(opt.get("problem")) if t["name"] == tname]
    if not targets:
        raise RuntimeError(f"the project declares no exact target named {tname!r}")
    ev = make_evaluator(opt, provider, scales, targets, log=log)
    ev.add_times()
    f0, _r, J, gs = ev.full(xb)
    g_hat, dg = gs[tname]
    tg = ev.targets[tname]
    positive = bool(tg.get("positive"))
    u_hat, du = (math.log(g_hat), dg / g_hat) if positive else (g_hat, dg)
    w = float(np.sqrt(max(du @ np.linalg.pinv(J.T @ J) @ du, 0.0)))
    side = "up" if direction > 0 else "down"
    method = opt.get("method") or ("seeded" if opt.get("members") else "walk")
    seeded = method == "seeded"
    if seeded and not (opt.get("members") and opt.get("files")):
        raise RuntimeError("the seeded path needs --predict-members and --predict-out (the ensemble's members file and member files); use --predict-method walk without one")
    if seeded and not (tg.get("figure_key") and tg.get("plot_t") is not None):
        raise RuntimeError(f"target {tname!r} has no figure_key / plot_t: the ensemble line its members' g is read from")
    log(f"[exact] {tname} {side} ({'seeded by the ensemble' if seeded else 'walk from the optimum'}): g_hat {g_hat:.6g}, u_hat {u_hat:.6g}, delta sd {w:.4g} ({'log' if positive else 'linear'}), f0 {f0:.6f}")
    seed = None
    if seeded:
        seed = seed_point(ensemble_seeds(tg, opt["members"], opt["files"], names, scales, float(opt.get("level") or LEVEL)), u_hat, direction, positive)
        log("[exact] no ensemble member beyond the optimum on this side: the first target is 1.96 w" if seed is None else
            f"[exact] ensemble edge: member {seed['seed']} g {seed['g']:.6g} (s {seed['s']:.5g}, dnll {seed['d']:.4g}); first target s {1.1 * seed['s']:.5g}, delta endpoint s {1.96 * w:.5g}")
    if seed is not None and floor_w(w, seed["s"]) > w:
        log(f"[exact] delta sd {w:.3g} is under a quarter of the ensemble extent {seed['s']:.4g}: w set to {floor_w(w, seed['s']):.4g} (it only scales the penalty and the step limits)")
        w = floor_w(w, seed["s"])
    path = os.path.join(_out_dir(opt), f"exact_{tname}_{side}.json")

    def same(old):
        return (old.get("target") == tname and old.get("direction") == direction and abs(old.get("f0", math.inf) - f0) <= 1e-6 * max(1.0, abs(f0))
                and abs(old.get("u_hat", math.inf) - u_hat) <= 1e-9 and abs(old.get("w", math.inf) - w) <= 1e-9 * max(1.0, abs(w)))
    solved = []
    if os.path.exists(path):                                   # an interrupted side resumes from the solves already written
        with open(path) as fh:
            old = json.load(fh)
        if same(old) and old.get("solved"):
            solved = old["solved"]
            log(f"[exact] resuming {side} with {len(solved)} solve records from {path}" + (f" (previous status {old['result']['status']})" if old.get("result") else ""))
        else:
            os.replace(path, path + ".stale")
            log(f"[exact] {path} belongs to another optimum or target: moved to {path}.stale, starting this side again")
    points = ([seed] if seed else []) + (restore_points(solved, u_hat, direction) if solved else [])
    head = {"target": tname, "direction": direction, "g_hat": g_hat, "u_hat": u_hat, "w": w, "f0": f0, "method": method, "level": LEVEL,
            "seed": None if seed is None else {k: v for k, v in seed.items() if k != "x"}}

    def solve(u_target, start, retry=False):
        z = math.exp(u_target) if positive else u_target
        # a retry continues from the last iterate: only the last penalty stage, with a larger budget (the first stage is spent on moving g, which is done)
        rec = solve_point(ev, tname, xb if start is None else np.array(start), lb, ub, z, w, f0, rhos=PRED_RHOS[-1:] if retry else PRED_RHOS,
                          max_evals=PRED_RETRY_EVALS if retry else 40, lm=PRED_LM, log=None)
        solved.append({"u_target": u_target, **rec})
        _dump(path, {**head, "solved": solved})
        log(f"[exact] u {u_target:.5f}: dnll {rec.get('dnll')} g {rec.get('g')} lam {rec.get('lam_u')} cerr {rec.get('cerr')} {rec['verdict']} ({rec.get('reason')})"
            f"{' FLOOR-STALL, usable' if rec.get('floor_stall') else ''} evals {rec['evals']} {rec['seconds']:.0f} s")
        return {"u": rec.get("u", u_target), "dnll": rec.get("dnll", float("inf")), "lam_u": rec.get("lam_u", 0.0), "usable": rec["usable"], "x": rec.get("x")}

    max_s = 4.0 * 1.96 * w * 5
    kw = {"proposer": (lambda pts: propose_seeded(pts, seed["s"] if seed else 1.96 * w, seed is not None, w, max_s=max_s))} if seeded else {}
    res, pts = serial_crossing(solve, u_hat, w, direction, max_s=max_s, log=log, retry_kw={"retry": True}, points=points, rounds=12, **kw)
    root_u = None if res["root"] is None else u_hat + direction * res["root"]
    root_g = None if root_u is None else (math.exp(root_u) if positive else root_u)
    delta_u = u_hat + direction * 1.9600 * w
    verdict = {"status": res["status"], "ppl_endpoint_u": root_u, "ppl_endpoint_g": root_g, "bracket_s": [res["s_in"], res["s_out"]], "delta_endpoint_g": math.exp(delta_u) if positive else delta_u}
    if seed is not None:
        verdict["ensemble_edge_g"] = seed["g"]
        verdict["contains_ensemble"] = None if res["root"] is None else bool(res["root"] >= seed["s"] - 1e-6)    # an endpoint inside the ensemble edge is a mismatch of evaluations, not a result
    verdict["multiplier_check"] = multiplier_check(pts)
    verdict["floor_stalled_targets"] = sorted({r["u_target"] for r in map(reassess, solved) if r.get("floor_stall")})
    log(f"[exact] {verdict}")
    _dump(path, {**head, "solved": solved, "result": verdict})
    return {"f0": f0}


STAGE_FUNCS = {"audit": stage_audit, "solve": stage_solve}


def run_in_profile_stage(provider, names, bounds, scales, res_x, store_dir, fit_method=None, log=print):
    """What ``Optimize._run_amici_profile_stage`` calls instead of ``Profile_amici.run`` under ``--predict exact``: the anchor and the frozen floors are the profile's, the stage is
    ``options['stage']``. Returns what ``Profile_amici.run`` returns (the anchor and floors stamp)."""
    from pyantigen.engine import Profile_amici as PA
    opt = read_options()
    lb, ub = _bounds(bounds)
    xb = np.asarray(res_x, float)
    share_floors(store_dir, log)
    stamp = PA.use_floors(store_dir, log)
    PA.check_anchor(store_dir, xb, fit_method=fit_method)
    write_meta(store_dir, names, scales, lb, ub, xb, stamp, fit_method)
    meta = PA.read_meta(store_dir) or {}
    out = STAGE_FUNCS[opt["stage"]](opt, provider, names, lb, ub, scales, xb, store_dir, meta, log)
    if "f" not in meta and out.get("f0") is not None and math.isfinite(out["f0"]):
        PA.record_anchor(store_dir, out["f0"])             # the objective at the optimum, once, as the engine does after its first evaluation
    return {"anchor": float(meta.get("f", out.get("f0", float("nan")))), "floors": stamp, "ran": []}


def collect(exact_dir, out=None):
    """The table of every finished side in *exact_dir* (``exact_<target>_<side>.json``): per target the best fit, the exact interval, the ensemble's edge and the delta interval, with the
    status of each side. Writes ``exact_table.json`` and ``exact_table.csv`` there (or to *out*) and returns the rows."""
    import csv
    import glob
    rows = {}
    for f in sorted(glob.glob(os.path.join(exact_dir, "exact_*_*.json"))):
        d = json.load(open(f))
        r = d.get("result") or {}
        row = rows.setdefault(d["target"], {"target": d["target"], "g_hat": d["g_hat"], "exact_lo": None, "exact_hi": None, "ensemble_lo": None, "ensemble_hi": None,
                                            "delta_lo": None, "delta_hi": None, "down_status": "not run", "up_status": "not run", "contains_ensemble": None})
        k = "hi" if d["direction"] > 0 else "lo"
        row[f"exact_{k}"], row[f"delta_{k}"], row[f"ensemble_{k}"] = r.get("ppl_endpoint_g"), r.get("delta_endpoint_g"), r.get("ensemble_edge_g")
        row["down_status" if d["direction"] < 0 else "up_status"] = r.get("status", "unfinished")
        c = r.get("contains_ensemble")
        row["contains_ensemble"] = c if row["contains_ensemble"] is None else (row["contains_ensemble"] and c if c is not None else row["contains_ensemble"])
    table = list(rows.values())
    out = out or exact_dir
    json.dump(table, open(os.path.join(out, "exact_table.json"), "w"), indent=1)
    if table:
        with open(os.path.join(out, "exact_table.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(table[0]))
            wr.writeheader()
            wr.writerows(table)
    return table


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2 or argv[0] != "collect":
        raise SystemExit("usage: python -m pyantigen.engine.Prediction_exact collect <exact dir>")
    f = lambda v: "     n/a" if v is None else f"{v:8.4f}"
    for r in collect(argv[1]):
        print(f"{r['target']:24s} best {f(r['g_hat'])}  exact [{f(r['exact_lo'])}, {f(r['exact_hi'])}]  ensemble [{f(r['ensemble_lo'])}, {f(r['ensemble_hi'])}]  "
              f"delta [{f(r['delta_lo'])}, {f(r['delta_hi'])}]  {r['down_status']}/{r['up_status']}  contains ensemble: {r['contains_ensemble']}")


if __name__ == "__main__":
    main()
