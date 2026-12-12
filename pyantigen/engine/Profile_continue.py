"""Continue the profile points that stopped on the evaluation cap, on every side, whatever pass made them.

Selected by ``PYANTIGEN_PROFILE_RECHECK=continue`` in ``Profile.recheck`` (one side per process, as the AMICI profile array tasks run).

A profile point whose nuisance fit stopped on ``point_max_evals`` is only an upper bound on the profile. The engine's own recheck refits the points of
the walk (the ``profile`` file) and leaves the points of the ``confirm``, ``fill`` and ``dense`` passes alone, and those are most of the capped ones and
the ones nearest the crossing. This pass visits every point whose best record (the lowest dnll at that value, as :func:`Profile_record.curve` takes it)
did not converge:

* it refits the point from its own best vector, with ``CONT_EVALS`` evaluations (default 200) and the strict convergence test, which continues where the
  ``point_max_evals`` budget ended, and repeats up to ``CONT_ROUNDS`` times (default 3) while the result still has not converged and is still going down
  by more than ``CONT_TOL`` nats (default 0.01);
* it writes each refit to the side's ``recheck`` file with the source ``recheck:cont<round>:<x_fixed>``, so a restart resumes and the collect measures how
  far each point moved below its earlier value (``warm_gain``, which the profile summary turns into a verdict);
* at the end it writes the side's ``recheck`` done flag, which a collect with ``PYANTIGEN_PROFILE_RECHECK`` set requires.

Nothing existing is edited: ``curve`` keeps the lowest record at each value, so the refits replace the capped points in the intervals. The engine's own
recheck must not be run afterwards on a side finished by this pass (it reads ``recheck:<index>:<start>`` sources); the done flag makes it return at once.

Moved from a project's ``tools/profile_continue.py`` into the engine; the records, sources, flag and settings are those of the script, so a store a script
run began is resumed by this pass.

    CONT_EVALS   evaluations per refit (200)    CONT_ROUNDS   refits per point (3)    CONT_TOL   nats a refit must gain to be repeated (0.01)
"""
import os

import numpy as np

FLAG = "recheck"
TAG = "recheck:cont"
KINDS = ("profile", "pins", "relax", "confirm", "fill", "dense", "backfill")      # the recheck file itself is the output, not an input


def settings():
    """``{"evals", "rounds", "tol"}`` from CONT_EVALS, CONT_ROUNDS and CONT_TOL (read at call time)."""
    return {"evals": int(os.environ.get("CONT_EVALS", "200")),
            "rounds": int(os.environ.get("CONT_ROUNDS", "3")),
            "tol": float(os.environ.get("CONT_TOL", "0.01"))}


def continue_capped(pr, k, direction, st=None, store=None, deadline=None, log=None, walk_kind="profile"):
    """Refit every point of the side whose best record did not converge; returns the side's ``recheck`` records (``Profile.recheck``'s signature)."""
    from pyantigen.engine import Profile as PR
    from pyantigen.engine.Profile_record import curve

    cfg = settings()
    store = store or PR.MemoryStore()
    say = log or (lambda *_: None)
    if store.done(FLAG):
        return store.read("recheck")
    done = {r.source: r for r in store.read("recheck")}
    try:
        records = [r for kind in KINDS for r in store.read(kind)]
        ordered = sorted(curve(records), key=lambda q: direction * q.x_fixed)
        todo = [q for q in ordered if q.source != "optimum" and q.verdict != "converged"]
        say(f"continue: {len(todo)} point(s) of {len(ordered)} did not converge")
        for q in todo:
            cur = q
            # the neighbour nearer the optimum is where an unevaluable start is pulled back toward
            nearer = [p for p in ordered if direction * p.x_fixed < direction * q.x_fixed]
            anchor = tuple(nearer[-1].x) if nearer else tuple(q.x)
            for rnd in range(cfg["rounds"]):
                src = f"{TAG}{rnd}:{q.x_fixed:.9g}"
                rec = done.get(src)
                if rec is None:
                    x0 = np.clip(np.array(cur.x, float), pr.lb, pr.ub)
                    x0[k] = q.x_fixed
                    req = pr.request(k, q.x_fixed, x0, direction, anchor_x=anchor, deadline=deadline, max_evals=cfg["evals"],
                                     strict=True, source=src)
                    rec = pr.solver.solve(req)
                    PR._check(req, rec)
                    store.append("recheck", rec)
                    done[src] = rec
                gain = (cur.dnll - rec.dnll) if (rec.usable and cur.usable) else float("nan")
                say(f"continue x = {q.x_fixed:.5g} round {rnd}: dnll {cur.dnll:.4f} -> "
                    f"{rec.dnll if rec.dnll is not None else float('nan'):.4f} ({rec.verdict}, gain {gain:.4g})")
                if rec.usable and (not cur.usable or rec.dnll <= cur.dnll):
                    cur = rec
                if rec.verdict == "converged" or not (gain > cfg["tol"]):
                    break
    except PR.OutOfTime:
        return store.read("recheck")
    store.finish(FLAG, f"{len(todo)} capped point(s) continued")
    return store.read("recheck")
