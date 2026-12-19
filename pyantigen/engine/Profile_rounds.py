"""Which refinement round a finished profile side needs next: ``continue``, ``polish`` or ``rewalk``.

The rounds, in order, each one a mode of ``PYANTIGEN_PROFILE_RECHECK`` (``Profile.recheck``):

  continue   a point whose nuisance fit stopped on the evaluation cap (verdict not converged), and the side's ``recheck`` flag is not set      -> :mod:`Profile_continue`
  polish     the side's continue is done and a point within ``window`` (1.5 nats) of the level is still not converged, ``polish`` flag not set  -> :mod:`Profile_polish`
  rewalk     the side's crossing is not closely bracketed or sits on a bound (:func:`Profile_rewalk.unresolved`), ``rewalk2`` flag not set    -> :mod:`Profile_rewalk`

:func:`side_state` reads one side's files and returns the counts, the flags and the round it needs; :func:`scan` does it for every side of a store; :func:`decide` picks the
round to run (the earliest any side needs) and the sides that need it; :func:`table` prints the sides. Nothing here writes or edits a store. Moved from a project's
``tools/profile_next_round.py`` (which also submitted the round; submitting is the project's business).
"""
from pyantigen.engine.Profile_record import DNLL_95

ROUNDS = ("continue", "polish", "rewalk")
FLAGS = {"continue": "recheck", "polish": "polish", "rewalk": "rewalk2"}      # the .done file each round writes
KINDS = ("profile", "pins", "relax", "confirm", "fill", "dense", "recheck", "backfill")
POLISH_WINDOW = 1.5


def side_state(store, direction, level=DNLL_95, window=POLISH_WINDOW):
    """What one side's records say, as a dict: ``n`` points, ``unconverged``, ``near_level`` (unconverged within *window* nats of *level*), ``flags``,
    ``crossing`` (the side's verdict), ``unresolved`` (why a re-walk is due, or None), ``walk_done``, ``needs`` (a round or None) and ``unconverged_dnll``.
    *store* has ``read(kind)`` and ``done(kind)``."""
    from pyantigen.engine.Profile_record import curve, side_verdicts
    from pyantigen.engine.Profile_rewalk import unresolved
    records = [r for kind in KINDS for r in store.read(kind)]
    best = sorted(curve(records), key=lambda q: direction * q.x_fixed)
    optimum = next((q for q in best if q.source == "optimum"), None)
    bad = [q for q in best if q.source != "optimum" and q.verdict != "converged"]
    near = [q for q in bad if abs(q.dnll - level) <= window]
    flags = {r: bool(store.done(flag)) for r, flag in FLAGS.items()}
    open_ = unresolved(best, direction, level)
    verdict = None
    if optimum is not None:
        below, above = side_verdicts(records, optimum.x_fixed, level)
        verdict = above if direction > 0 else below
    needs = None
    if bad and not flags["continue"]:
        needs = "continue"
    elif near and flags["continue"] and not flags["polish"]:
        needs = "polish"
    elif open_ is not None and not flags["rewalk"]:
        needs = "rewalk"
    return {"n": len(best), "unconverged": len(bad), "near_level": len(near), "flags": flags, "crossing": verdict,
            "unresolved": open_[2] if open_ else None, "walk_done": bool(store.done("profile")), "needs": needs,
            "unconverged_dnll": sorted(round(q.dnll, 3) for q in bad)}


def scan(store_dir, names, level=DNLL_95, window=POLISH_WINDOW):
    """``[{task, param, direction, ...side_state}]`` for every side of the AMICI profile in *store_dir* (*names*: the parameters in order)."""
    from pyantigen.engine.Profile import JsonlStore
    from pyantigen.engine.Profile_amici import tag_of, task_of
    out = []
    for k, name in enumerate(names):
        for direction in (1, -1):
            store = JsonlStore(store_dir, tag_of(k, direction))
            out.append({"task": task_of(k, direction), "param": name, "direction": "up" if direction > 0 else "down",
                        **side_state(store, direction, level, window)})
    return out


def decide(sides, round_="auto"):
    """``(round, [tasks])``: the round to run and the sides that need it; ``(None, [])`` when no side needs anything.
    Refuses (SystemExit) while a side's walk is unfinished. *round_* ``"auto"`` takes the earliest round any side needs; a named round takes the sides that need that one."""
    pending = [s["task"] for s in sides if not s["walk_done"]]
    if pending:
        raise SystemExit(f"the profile is not finished: no 'profile' done flag for side(s) {pending}. Finish it first.")
    if round_ == "auto":
        for r in ROUNDS:
            tasks = [s["task"] for s in sides if s["needs"] == r]
            if tasks:
                return r, tasks
        return None, []
    if round_ not in ROUNDS:
        raise ValueError(f"round: one of auto, {', '.join(ROUNDS)}")
    return round_, [s["task"] for s in sides if s["needs"] == round_]


def table(sides):
    """The sides as text: points, unconverged, near the level, the crossing verdict, which rounds are done, and what is needed."""
    head = f"{'task':>4} {'parameter':<28}{'dir':<5}{'pts':>4}{'unconv':>7}{'near':>5}  {'crossing':<12}{'continue':<9}{'polish':<7}{'rewalk':<7} needs"
    lines = [head, "-" * len(head)]
    for s in sides:
        f = s["flags"]
        mark = lambda b: "done" if b else "-"
        lines.append(f"{s['task']:>4} {s['param']:<28}{s['direction']:<5}{s['n']:>4}{s['unconverged']:>7}{s['near_level']:>5}  "
                     f"{str(s['crossing']):<12}{mark(f['continue']):<9}{mark(f['polish']):<7}{mark(f['rewalk']):<7} {s['needs'] or ''}"
                     + (f"   [{s['unresolved']}]" if s["unresolved"] else ""))
    return "\n".join(lines)
