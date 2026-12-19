"""Re-solve the unconverged profile points from the nuisance vectors of their neighbours on the curve.

Selected by ``PYANTIGEN_PROFILE_RECHECK=polish`` in ``Profile.recheck`` (one side per process, as the AMICI profile array tasks run).

WHY. A profile point that is labelled ``not_converged`` is not always one that ran out of evaluations. On a silk profile (2026-11-14, round S1) all 17 points
that survived :mod:`Profile_continue` stopped with "no model decrease available" (predicted decrease 1e-14 to 3e-12, Levenberg-Marquardt damping 3e5 to 7e7) at a
projected gradient of 0.012 to 0.065, above the strict test. ``Profile_continue`` refits a point from its own best vector, which stalls at the same place, so it
reproduces the same dnll to four digits however many evaluations it is given. The engine's own recheck (``Profile.recheck``) tries other starts (the point itself, the
previous walk point, the next one) but only for the walk file's points. This pass does the same for every unconverged point of every file.

WHAT. For each point of the side whose best record (the lowest dnll at that value, as the curve takes it) did not converge, and which lies within
``POLISH_WINDOW`` nats of the level, it solves the point again, strictly, from each of these starts in turn, with the profiled parameter set to the point's own value:

  prev      the nuisance vector of the nearest usable neighbour on the optimum's side of the point (converged ones preferred);
  next      the same on the far side;
  mid       the mean of the two vectors above;
  extrap    the previous neighbour's vector moved along the slope between the previous neighbour and the one before it (the walk's own predictor);
  nudge     the point's own vector moved a quarter of the way toward the mean of the two neighbours' vectors (a stalled LM often needs only a different path in).

It stops at the first start that converges within ``POLISH_AGREE`` nats of the point's stalled dnll or lower, and records which start did. Every solve goes through the
engine's ``_solve_widening`` (a nuisance found on a bound is widened and the point solved again, as in the walk) and every record is kept.

WHERE. Records go to the side's ``recheck`` file with the source ``recheck:polish:<start>:<x_fixed>``; the engine's collect with ``PYANTIGEN_PROFILE_RECHECK`` set reads them with
the rest, and ``curve`` keeps the lowest dnll at each value (a converged record that ties the stalled one replaces it, because it is read later). The pass writes its own
``polish`` flag, not the ``recheck`` flag, so it can run before or after :mod:`Profile_continue` and :mod:`Profile_rewalk` on a side, but not at the same time. A summary of every point
(stalled dnll, best new record, which start, converged or not) is logged at the end and written to ``polish_<side>.txt`` in the profile store. A killed task is relaunched with
the same command: finished solves are not repeated.

A point that converges to a LOWER dnll than the stalled record has moved the crossing; check that side with :func:`Profile_rewalk.unresolved` afterwards.

(The engine's ``PYANTIGEN_PROFILE_POLISH`` setting, ``WalkSettings.polish_evals``, is a different, cheaper thing: a tighter-tolerance retry of a point from its own vector, inside the walk.)

Moved from a project's ``tools/profile_polish.py`` into the engine; the records, sources, flag and settings are those of the script.

    POLISH_EVALS   evaluations per solve (200)      POLISH_AGREE   nats within which a converged record counts as the stalled point's value (0.005)
    POLISH_STARTS  comma list of starts to try, in order (prev,next,mid,extrap,nudge)
    POLISH_WINDOW  only points whose dnll is within this many nats of the level are polished (1.5; "inf" for every unconverged point). A point at dnll 0.4 or 13 is
                   not part of any crossing, so polishing it only costs time.
"""
import os

import numpy as np

FLAG = "polish"
TAG = "recheck:polish:"
STARTS = ("prev", "next", "mid", "extrap", "nudge")
KINDS = ("profile", "pins", "relax", "confirm", "fill", "dense", "recheck", "backfill")


def settings():
    """``{"evals", "agree", "window", "starts"}`` from POLISH_EVALS, POLISH_AGREE, POLISH_WINDOW and POLISH_STARTS (read at call time)."""
    starts = tuple(v.strip() for v in os.environ.get("POLISH_STARTS", ",".join(STARTS)).split(",") if v.strip())
    return {"evals": int(os.environ.get("POLISH_EVALS", "200")),
            "agree": float(os.environ.get("POLISH_AGREE", "0.005")),
            "window": float(os.environ.get("POLISH_WINDOW", "1.5")),
            "starts": starts}


def _best(store, direction):
    from pyantigen.engine.Profile_record import curve
    records = [r for kind in KINDS for r in store.read(kind)]
    return sorted(curve(records), key=lambda q: direction * q.x_fixed)


def neighbours(best, i):
    """The nearest usable records before (towards the optimum) and after point *i* of the curve sorted outward; converged ones preferred, ``(prev, prev2, nxt)``."""
    def pick(indices):
        usable = [j for j in indices if best[j].x is not None]
        conv = [j for j in usable if best[j].verdict == "converged"]
        return best[(conv or usable)[0]] if (conv or usable) else None
    before = list(range(i - 1, -1, -1))
    after = list(range(i + 1, len(best)))
    prev = pick(before)
    prev2 = None
    if prev is not None:
        j = best.index(prev)
        prev2 = pick(list(range(j - 1, -1, -1)))
    return prev, prev2, pick(after)


def start_vectors(q, prev, prev2, nxt, order=STARTS):
    """``[(name, nuisance vector)]`` in *order*, for those starts that can be built from the neighbours there are."""
    own = np.array(q.x, float)
    out = []
    for name in order:
        if name == "prev" and prev is not None:
            out.append((name, np.array(prev.x, float)))
        elif name == "next" and nxt is not None:
            out.append((name, np.array(nxt.x, float)))
        elif name == "mid" and prev is not None and nxt is not None:
            out.append((name, 0.5 * (np.array(prev.x, float) + np.array(nxt.x, float))))
        elif name == "extrap" and prev is not None and prev2 is not None and abs(prev.x_fixed - prev2.x_fixed) > 0:
            slope = (np.array(prev.x, float) - np.array(prev2.x, float)) / (prev.x_fixed - prev2.x_fixed)
            out.append((name, np.array(prev.x, float) + slope * (q.x_fixed - prev.x_fixed)))
        elif name == "nudge" and prev is not None and nxt is not None:
            target = 0.5 * (np.array(prev.x, float) + np.array(nxt.x, float))
            out.append((name, own + 0.25 * (target - own)))
    return out


def polish(pr, k, direction, st=None, store=None, deadline=None, log=None, walk_kind="profile"):
    """Re-solve the unconverged points near the level from their neighbours' vectors; returns the side's ``recheck`` records (``Profile.recheck``'s signature)."""
    from pyantigen.engine import Profile as PR

    cfg = settings()
    st = st or PR.WalkSettings()
    store = store or PR.MemoryStore()
    say = log or (lambda *_: None)
    if store.done(FLAG):
        return store.read("recheck")
    base = pr
    cur = PR.side_problem(pr, store)
    done = {r.source: r for r in store.read("recheck")}
    summary = []

    def solve(q, name, x_init, anchor):
        nonlocal cur
        src = f"{TAG}{name}:{q.x_fixed:.9g}"
        rec = done.get(src)
        if rec is None:
            x0 = np.clip(np.array(x_init, float), cur.lb, cur.ub)
            x0[k] = q.x_fixed
            req = cur.request(k, q.x_fixed, x0, direction, anchor_x=tuple(anchor), deadline=deadline, max_evals=cfg["evals"], strict=True, source=src)
            rec, cur = PR._solve_widening(cur, base, req, store, st, say)
            PR._check(req, rec)
            store.append("recheck", rec)
            done[src] = rec
        return rec

    try:
        best = _best(store, direction)
        unconv = [q for q in best if q.source != "optimum" and q.verdict != "converged"]
        todo = [q for q in unconv if abs(q.dnll - st.level) <= cfg["window"]]
        say(f"polish: {len(unconv)} point(s) of {len(best)} did not converge, {len(todo)} within {cfg['window']:g} nats of the level; starts {', '.join(cfg['starts'])}")
        for q in todo:
            i = best.index(q)
            prev, prev2, nxt = neighbours(best, i)
            anchor = prev.x if prev is not None else q.x
            tried, win = [], None
            for name, vec in start_vectors(q, prev, prev2, nxt, cfg["starts"]):
                rec = solve(q, name, vec, anchor)
                tried.append((name, rec))
                gain = (q.dnll - rec.dnll) if rec.usable else float("nan")
                say(f"polish x = {q.x_fixed:.5g} from {name}: dnll {q.dnll:.4f} -> {rec.dnll if rec.usable else float('nan'):.4f} "
                    f"({rec.verdict}, pg {'-' if rec.pg is None else format(rec.pg, '.3g')}, gain {gain:.4g})")
                if rec.usable and rec.verdict == "converged" and rec.dnll <= q.dnll + cfg["agree"]:
                    win = (name, rec)
                    break
            conv = [(n, r) for n, r in tried if r.usable and r.verdict == "converged"]
            lowest = min((r for _, r in tried if r.usable), key=lambda r: r.dnll, default=None)
            summary.append((q.x_fixed, q.dnll, win[0] if win else "-", win[1].dnll if win else (min((r.dnll for _, r in conv), default=float("nan"))),
                            "converged" if win else ("converged, higher" if conv else "still not converged"),
                            lowest.dnll if lowest is not None else float("nan"), len(tried)))
    except PR.OutOfTime:
        say("polish: deadline reached; exiting to be continued")
        return store.read("recheck")
    lines = [f"{'x':>10} {'stalled dnll':>13} {'start':>7} {'new dnll':>10} {'lowest tried':>13}  result"]
    for x, d0, name, d1, res, low, n in summary:
        lines.append(f"{x:10.5f} {d0:13.4f} {name:>7} {d1:10.4f} {low:13.4f}  {res} ({n} start(s))")
    for ln in lines:
        say(ln)
    if hasattr(store, "dir"):                                   # a file store: keep the table beside the side's other files
        try:
            with open(os.path.join(store.dir, f"polish_{store.tag}.txt"), "w") as fh:
                fh.write("\n".join(lines) + "\n")
        except OSError:
            pass
    store.finish(FLAG, f"{len(summary)} point(s) polished, {sum(1 for s in summary if s[4] == 'converged')} converged")
    return store.read("recheck")
