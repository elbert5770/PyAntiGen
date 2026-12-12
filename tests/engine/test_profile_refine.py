"""The refinement rounds of a finished profile: ``Profile_continue``, ``Profile_polish`` and ``Profile_rounds`` (``PYANTIGEN_PROFILE_RECHECK=continue|polish``).

The solver is a stand-in that returns scripted dnll values, so these test what each pass chooses to solve, from where, what it records and when it stops, not the
numerics of a fit.

Run from the repository root:
    python -m pytest tests/engine/test_profile_refine.py
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pyantigen.engine import Profile as PR                     # noqa: E402
from pyantigen.engine import Profile_continue as PC            # noqa: E402
from pyantigen.engine import Profile_polish as PP              # noqa: E402
from pyantigen.engine import Profile_rounds as RD              # noqa: E402
from pyantigen.engine.Profile_record import DNLL_95, PointRecord  # noqa: E402


def rec(x, dnll, verdict="converged", vec=None, source="walk", pg=None, reason=None, bound=None):
    return PointRecord(param="p", x_fixed=x, nll=dnll, dnll=dnll, verdict=verdict, x=list(vec if vec is not None else [x, 5.0]),
                       source=source, pg=pg, reason=reason, bound_active=list(bound or []), direction=1)


class FakeSolver:
    """``script[(round(x, 6), source prefix)] = (dnll, verdict)``; anything unscripted converges at the request's own start dnll."""

    def __init__(self, script):
        self.script, self.calls = script, []

    def solve(self, req):
        self.calls.append(req)
        for (x, prefix), (dnll, verdict) in self.script.items():
            if abs(x - req.x_fixed) < 1e-9 and req.source.startswith(prefix):
                return rec(req.x_fixed, dnll, verdict, vec=req.x0, source=req.source)
        return rec(req.x_fixed, 99.0, "not_converged", vec=req.x0, source=req.source)


class FakeProblem:
    def __init__(self, script):
        self.lb, self.ub = np.array([-9.0, -9.0]), np.array([9.0, 9.0])
        self.solver = FakeSolver(script)

    def request(self, k, x_fixed, x0, direction, anchor_x=None, deadline=None, max_evals=None, strict=False, source=""):
        return SimpleNamespace(k=k, x_fixed=x_fixed, x0=np.array(x0), direction=direction, anchor_x=anchor_x, max_evals=max_evals, strict=strict, source=source)


@pytest.fixture(autouse=True)
def no_contract_check(monkeypatch):
    monkeypatch.setattr(PR, "_check", lambda req, r: None)
    monkeypatch.setattr(PR, "_solve_widening", lambda cur, base, req, store, st, say: (cur.solver.solve(req), cur))
    for name in ("CONT_EVALS", "CONT_ROUNDS", "CONT_TOL", "POLISH_EVALS", "POLISH_AGREE", "POLISH_WINDOW", "POLISH_STARTS", "PYANTIGEN_PROFILE_RECHECK"):
        monkeypatch.delenv(name, raising=False)


def side(*points):
    """A store with the optimum and the given records; each is ``(kind, record)``."""
    store = PR.MemoryStore()
    store.append("profile", rec(0.0, 0.0, source="optimum"))
    for kind, r in points:
        store.append(kind, r)
    store.finish("profile", "walked")
    return store


# --- continue -------------------------------------------------------------------------------------------------------------------------------------------

def test_continue_refits_every_unconverged_point_of_every_file_and_leaves_converged_ones():
    store = side(("profile", rec(0.5, 0.4)), ("confirm", rec(1.0, 1.7, "not_converged")), ("fill", rec(1.1, 2.1)), ("dense", rec(0.8, 1.0, "not_converged")))
    pr = FakeProblem({(1.0, "recheck:cont0"): (1.69, "converged"), (0.8, "recheck:cont0"): (0.98, "converged")})
    out = PC.continue_capped(pr, 0, 1, store=store, log=lambda *_: None)
    assert sorted(round(r.x_fixed, 3) for r in out) == [0.8, 1.0]
    assert {r.source for r in out} == {"recheck:cont0:1", "recheck:cont0:0.8"}
    assert store.done("recheck") == "2 capped point(s) continued"
    assert all(c.max_evals == 200 and c.strict for c in pr.solver.calls)


def test_continue_repeats_while_the_gain_is_above_the_tolerance_and_stops_at_converged():
    store = side(("confirm", rec(1.0, 2.0, "not_converged")))
    pr = FakeProblem({(1.0, "recheck:cont0"): (1.5, "not_converged"), (1.0, "recheck:cont1"): (1.495, "not_converged")})   # 0.5 gain, then 0.005 < tol
    PC.continue_capped(pr, 0, 1, store=store, log=lambda *_: None)
    assert [c.source for c in pr.solver.calls] == ["recheck:cont0:1", "recheck:cont1:1"]
    store2 = side(("confirm", rec(1.0, 2.0, "not_converged")))
    pr2 = FakeProblem({(1.0, "recheck:cont0"): (1.5, "converged")})
    PC.continue_capped(pr2, 0, 1, store=store2, log=lambda *_: None)
    assert len(pr2.solver.calls) == 1


def test_continue_starts_the_next_round_from_the_better_vector_and_the_anchor_is_the_neighbour_nearer_the_optimum():
    store = side(("profile", rec(0.5, 0.4, vec=[0.5, 7.0])), ("confirm", rec(1.0, 2.0, "not_converged", vec=[1.0, 6.0])))
    pr = FakeProblem({(1.0, "recheck:cont0"): (1.5, "not_converged"), (1.0, "recheck:cont1"): (1.4, "converged")})
    PC.continue_capped(pr, 0, 1, store=store, log=lambda *_: None)
    first, second = pr.solver.calls
    assert list(first.x0) == [1.0, 6.0] and tuple(first.anchor_x) == (0.5, 7.0)
    assert list(second.x0) == [1.0, 6.0]                      # the refit returned the start vector it was given (the fake does)


def test_continue_down_side_uses_the_direction_for_the_anchor():
    store = PR.MemoryStore()
    store.append("profile", rec(0.0, 0.0, source="optimum"))
    store.append("profile", rec(-0.5, 0.4, vec=[-0.5, 7.0]))
    store.append("confirm", rec(-1.0, 2.0, "not_converged"))
    pr = FakeProblem({(-1.0, "recheck:cont0"): (1.9, "converged")})
    PC.continue_capped(pr, 0, -1, store=store, log=lambda *_: None)
    assert tuple(pr.solver.calls[0].anchor_x) == (-0.5, 7.0)


def test_continue_resumes_without_repeating_a_finished_solve_and_returns_at_once_when_flagged():
    store = side(("confirm", rec(1.0, 2.0, "not_converged")))
    store.append("recheck", rec(1.0, 1.5, "converged", source="recheck:cont0:1"))
    pr = FakeProblem({})
    PC.continue_capped(pr, 0, 1, store=store, log=lambda *_: None)
    assert pr.solver.calls == []                              # the saved refit stands in, and converged ends the point
    assert store.done("recheck")
    pr2 = FakeProblem({})
    PC.continue_capped(pr2, 0, 1, store=store, log=lambda *_: None)
    assert pr2.solver.calls == []


def test_continue_stops_cleanly_on_the_deadline_without_the_flag():
    store = side(("confirm", rec(1.0, 2.0, "not_converged")))
    pr = FakeProblem({})

    def boom(req):
        raise PR.OutOfTime()
    pr.solver.solve = boom
    PC.continue_capped(pr, 0, 1, store=store, log=lambda *_: None)
    assert store.done("recheck") is None


def test_continue_settings_are_read_at_call_time(monkeypatch):
    assert PC.settings() == {"evals": 200, "rounds": 3, "tol": 0.01}
    monkeypatch.setenv("CONT_ROUNDS", "5")
    assert PC.settings()["rounds"] == 5


# --- polish ---------------------------------------------------------------------------------------------------------------------------------------------

def three_point_side():
    return side(("profile", rec(0.5, 0.4, vec=[0.5, 1.0])), ("fill", rec(1.0, 1.8, "not_converged", vec=[1.0, 2.0], pg=0.03, reason="no model decrease available")),
                ("profile", rec(1.5, 3.0, vec=[1.5, 3.0])), ("dense", rec(2.0, 9.0, "not_converged")))


def test_polish_takes_only_points_within_the_window_and_stops_at_the_first_start_that_converges():
    store = three_point_side()
    pr = FakeProblem({(1.0, "recheck:polish:prev"): (1.8, "not_converged"), (1.0, "recheck:polish:next"): (1.79, "converged")})
    PP.polish(pr, 0, 1, store=store, log=lambda *_: None)
    assert [c.source for c in pr.solver.calls] == ["recheck:polish:prev:1", "recheck:polish:next:1"]      # 2.0 (dnll 9) is far outside the window
    assert store.done("polish") == "1 point(s) polished, 1 converged"
    assert store.done("recheck") is None                       # the polish flag is its own


def test_polish_start_vectors_come_from_the_neighbours():
    store = three_point_side()
    pr = FakeProblem({})
    PP.polish(pr, 0, 1, store=store, log=lambda *_: None)
    calls = {c.source.split(":")[2]: c for c in pr.solver.calls}
    assert list(calls["prev"].x0) == [1.0, 1.0]                                                       # neighbour at 0.5, with the profiled value set
    assert list(calls["next"].x0) == [1.0, 3.0]                                                       # neighbour at 1.5
    assert list(calls["mid"].x0) == [1.0, 2.0]
    assert tuple(calls["prev"].anchor_x) == (0.5, 1.0)
    assert list(calls) == ["prev", "next", "mid", "extrap", "nudge"]


def test_polish_writes_the_table_beside_a_file_stores_files(tmp_path):
    store = PR.JsonlStore(str(tmp_path), "0_up")
    for kind, r in [("profile", rec(0.0, 0.0, source="optimum")), ("profile", rec(0.5, 0.4)), ("fill", rec(1.0, 1.8, "not_converged"))]:
        store.append(kind, r)
    PP.polish(FakeProblem({(1.0, "recheck:polish:prev"): (1.79, "converged")}), 0, 1, store=store, log=lambda *_: None)
    assert "converged" in (tmp_path / "polish_0_up.txt").read_text()
    assert store.done("polish")


def test_polish_window_inf_takes_every_unconverged_point(monkeypatch):
    monkeypatch.setenv("POLISH_WINDOW", "inf")
    monkeypatch.setenv("POLISH_STARTS", "prev")
    store = three_point_side()
    pr = FakeProblem({})
    PP.polish(pr, 0, 1, store=store, log=lambda *_: None)
    assert sorted(c.x_fixed for c in pr.solver.calls) == [1.0, 2.0]


def test_polish_resumes_and_flag_short_circuits():
    store = three_point_side()
    store.append("recheck", rec(1.0, 1.79, "converged", source="recheck:polish:prev:1"))
    pr = FakeProblem({})
    PP.polish(pr, 0, 1, store=store, log=lambda *_: None)
    assert pr.solver.calls == []
    pr2 = FakeProblem({})
    PP.polish(pr2, 0, 1, store=store, log=lambda *_: None)
    assert pr2.solver.calls == []


def test_neighbours_prefer_converged_records():
    best = [rec(0.0, 0.0), rec(0.5, 0.4, "not_converged"), rec(1.0, 1.8, "not_converged"), rec(1.5, 3.0, "converged")]
    prev, prev2, nxt = PP.neighbours(best, 2)
    assert prev.x_fixed == 0.0 and nxt.x_fixed == 1.5 and prev2 is None


# --- dispatch -------------------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode,flag", [("continue", "recheck"), ("polish", "polish")])
def test_recheck_dispatches_on_the_environment(monkeypatch, mode, flag):
    monkeypatch.setenv("PYANTIGEN_PROFILE_RECHECK", mode)
    store = three_point_side()
    PR.recheck(FakeProblem({}), 0, 1, PR.WalkSettings(), store, None, lambda *_: None)
    assert store.done(flag)


# --- rounds ---------------------------------------------------------------------------------------------------------------------------------------------

def test_side_that_is_clean_needs_nothing():
    store = side(("profile", rec(1.0, 1.85)), ("profile", rec(1.1, 2.05)))
    s = RD.side_state(store, 1)
    assert s["needs"] is None and s["unconverged"] == 0 and s["walk_done"]


def test_rounds_follow_the_order_continue_polish_rewalk():
    store = three_point_side()
    s = RD.side_state(store, 1)
    assert s["needs"] == "continue" and s["unconverged"] == 2 and s["near_level"] == 1
    store.finish("recheck", "x")
    assert RD.side_state(store, 1)["needs"] == "polish"
    store.finish("polish", "x")
    assert RD.side_state(store, 1)["needs"] != "polish"        # past the polish; a loose crossing may still want a re-walk


def test_a_loose_crossing_wants_a_rewalk_once_the_points_converge():
    store = side(("profile", rec(0.5, 1.0)), ("profile", rec(1.5, 3.0)))
    s = RD.side_state(store, 1)
    assert s["needs"] == "rewalk" and "not closely bracketed" in s["unresolved"]
    store.finish("rewalk2", "x")
    assert RD.side_state(store, 1)["needs"] is None


def test_decide_takes_the_earliest_round_any_side_needs_and_refuses_an_unfinished_walk():
    a = {"task": 0, "walk_done": True, "needs": "polish"}
    b = {"task": 1, "walk_done": True, "needs": "continue"}
    c = {"task": 2, "walk_done": True, "needs": "continue"}
    assert RD.decide([a, b, c]) == ("continue", [1, 2])
    assert RD.decide([a, b, c], "polish") == ("polish", [0])
    assert RD.decide([{"task": 0, "walk_done": True, "needs": None}]) == (None, [])
    with pytest.raises(SystemExit):
        RD.decide([{"task": 0, "walk_done": False, "needs": None}])
    with pytest.raises(ValueError):
        RD.decide([a], "bogus")


def test_scan_reads_a_file_store_side_by_side(tmp_path):
    from pyantigen.engine.Profile_amici import tag_of
    store = PR.JsonlStore(str(tmp_path), tag_of(0, 1))
    store.append("profile", rec(0.0, 0.0, source="optimum"))
    store.append("fill", rec(1.0, 1.8, "not_converged"))
    store.finish("profile", "walked")
    sides = RD.scan(str(tmp_path), ["a", "b"])
    assert [s["task"] for s in sides] == [0, 1, 2, 3] and sides[0]["needs"] == "continue" and sides[0]["param"] == "a"
    assert not sides[1]["walk_done"]
    assert "continue" in RD.table(sides)
