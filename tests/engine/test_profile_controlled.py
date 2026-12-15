"""The controlled profile walk: a small first hop, a PID on the hop size, points kept going while they improve, a branch check.

Run from the repository root: python -m pytest tests/engine/test_profile_controlled.py

Motivation (Elbert_Esguerra_20261211, microglia profile, 2026-12-15): the default first hop is 4 Wald sd (a dnll of about 8 on a quadratic profile; the
cap of 0.5 decades bound on all nine parameters there), 3 of 18 first points converged, a point that did not settle was only ever halved, and one first hop
(AntibodyBound_multiplier down) landed on a branch of the nuisance fit a nat above the profile that every later point inherited.
"""
import math

import numpy as np
import pytest

from pyantigen.engine import Profile as PR
from pyantigen.engine import Profile_record as P
from test_profile_adaptive import problem, stall, TRUE_UP    # the plant: profile of a at v is 0.5 (v - 1)^2

CT = dict(controlled=True)


def run(alter=lambda req, rec: rec, sd=0.5, **kw):      # the plant is a linear parameter with a span of 18 "decades"; sd 0.5 gives a first hop of 0.1
    pr, solver = problem(alter, sd=sd)
    store = PR.MemoryStore()
    pts, why = PR.walk(pr, 0, +1, PR.WalkSettings(**CT, **kw), store)
    return pts, why, solver, store


def test_the_default_is_the_old_walk():
    assert PR.WalkSettings().controlled is False
    pr, solver = problem(lambda req, rec: rec)
    PR.walk(pr, 0, +1)
    assert solver.requests[0].x_fixed - 1.0 == pytest.approx(0.5)            # 4 sd = 2, capped at h_max


def test_first_hop_is_a_fifth_of_a_sd_capped_at_ctl_first_hop_units():
    _, _, solver, _ = run(sd=0.5)
    assert solver.requests[0].x_fixed - 1.0 == pytest.approx(0.1)
    _, _, solver, _ = run(sd=0.1)
    assert solver.requests[0].x_fixed - 1.0 == pytest.approx(0.02)
    _, _, solver, _ = run(sd=25.0, ctl_first_hop=0.01)                         # the cap: 0.01 x the span of 18, under 0.2 sd and h_max
    assert solver.requests[0].x_fixed - 1.0 == pytest.approx(0.18)


def test_the_controller_holds_the_gain_per_point_near_the_target_and_brackets_the_crossing():
    pts, why, solver, _ = run()
    assert "threshold crossed" in why and P.side_verdicts(pts, 1.0)[1] == "crossed"
    gains = np.diff([p.dnll for p in pts])
    hops = np.diff([p.x_fixed for p in pts])
    assert gains[0] == pytest.approx(0.5 * 0.1 ** 2)                          # 0.005 nats: far under the target, so the hop grows ...
    assert hops[1] / hops[0] <= 2.0 + 1e-9 and np.all(hops[1:] / hops[:-1] <= 2.0 + 1e-9)    # ... by at most the growth limit
    settled = gains[3:-1]
    assert np.all(settled > 0.4 * 0.5) and np.all(settled < 0.4 * 2.0), gains  # then within a factor 2 of the 0.4 target
    assert 8 <= len(pts) <= 20                                                # and the walk does not take dozens of points
    assert all(p.verdict == "converged" for p in pts)


def test_a_point_that_runs_out_of_evaluations_on_the_right_branch_is_kept_going():
    def alter(req, rec):                        # the probe (source walk) stops short, with a small projected gradient; the continuation converges
        return stall(rec, pg=0.2, scale=1.0) if str(req.source).startswith("walk") and req.x_fixed > 1.05 else rec
    pts, why, solver, store = run(alter)
    sources = [str(r.source) for r in solver.requests]
    assert any(s.startswith("cont:") for s in sources)
    first_cont = next(r for r in solver.requests if str(r.source).startswith("cont:"))
    assert first_cont.max_evals == 20 and first_cont.x_start[2] == pytest.approx(3.0) and first_cont.x_start[1] != 1.0      # from the stalled vector
    assert all(PR._settled(p, PR.WalkSettings(**CT)) for p in pts)            # every accepted point settled (the ones near the optimum by its bound) ...
    assert not any(r.anchor_x[0] != pytest.approx(1.0) and r.x_fixed < r.anchor_x[0] for r in solver.requests)
    assert not any(str(r.source).startswith("walk") and r.x_fixed - r.anchor_x[0] < 0.01 for r in solver.requests[1:])      # ... with no halving: the hops were not cut
    assert any(str(c.source).startswith("cont:") for c in store.read("confirm"))
    assert "threshold crossed" in why


def test_continuation_does_not_read_the_projected_gradient_as_a_branch_test():
    """Real wrong-branch points have a tiny projected gradient (microglia dwell-off points: median 0.016 nats, under the floor at which a point counts as settled), so the gradient cannot gate the continuation."""
    for pg in (0.2, 5.0, 20.0):
        def alter(req, rec, pg=pg):
            return stall(rec, pg=pg, scale=1.0) if str(req.source).startswith("walk") and req.x_fixed - req.anchor_x[0] > 0.2 else rec
        _, _, solver, _ = run(alter)
        assert any(str(r.source).startswith("cont:") for r in solver.requests), pg


def test_a_jump_to_another_branch_is_caught_by_the_displacement_not_the_gradient():
    """The signature in the stored profile: a converged point, tiny projected gradient, a nuisance far from its start, a nat too high."""
    def alter(req, rec):
        if str(req.source).startswith("walk") and req.x_fixed > 1.15:
            rec.x = [rec.x[0], rec.x[1], rec.x[2] - 5.0]
            rec.dnll += 1.0
            rec.nll = rec.dnll
            rec.pg = 0.01
        return rec
    pts, why, solver, store = run(alter, ctl_branch_jump=0.1)
    assert all(p.pg is None or p.pg < 0.1 for p in pts[1:])                    # no point of the walk looks any different by its gradient
    assert [r for r in solver.requests if str(r.source).startswith("branch:")]
    assert all(abs(p.x[2] - 3.0) < 1.8 for p in pts if p.source != "optimum")


def test_the_branch_check_runs_before_the_continuation():
    seen = []
    def alter(req, rec):
        seen.append(str(req.source).split(":")[0])
        if str(req.source).startswith("walk") and req.x_fixed - req.anchor_x[0] > 0.2:
            rec = stall(rec, pg=0.2, scale=1.0)
            rec.x = [rec.x[0], rec.x[1], rec.x[2] - 5.0]
        return rec
    run(alter, ctl_branch_jump=0.1)
    i = seen.index("walk")
    first_stall = next(j for j, s in enumerate(seen) if s == "branch")
    assert "cont" not in seen[:first_stall]


def test_a_probe_that_stopped_capped_is_not_continued():
    def alter(req, rec):
        return stall(rec, pg=0.2, why="no model decrease available", scale=1.0) if str(req.source).startswith("walk") and req.x_fixed - req.anchor_x[0] > 0.2 else rec
    _, _, solver, _ = run(alter)
    assert not any(str(r.source).startswith("cont:") for r in solver.requests)


def test_continuation_stops_at_the_total_budget_when_the_point_does_not_move():
    def alter(req, rec):
        return stall(rec, pg=0.2, scale=1.0) if req.x_fixed - req.anchor_x[0] > 0.2 else rec     # a stall that no continuation changes
    pts, why, solver, _ = run(alter, ctl_total_evals=60)
    conts = [r for r in solver.requests if str(r.source).startswith("cont:")]
    walks = [r for r in solver.requests if str(r.source).startswith("walk") and r.x_fixed - r.anchor_x[0] > 0.2]
    assert conts and len(conts) <= len(walks)                                 # one chunk per stalled hop, then it gave up on the point: no loop
    assert "threshold crossed" in why


def test_a_nuisance_that_jumps_far_is_refitted_inside_a_box_around_its_start():
    def alter(req, rec):                        # the fit lands on another branch (c far from its start, a nat higher) unless boxed
        if str(req.source).startswith("walk") and req.x_fixed > 1.15:        # (the plant's "decade" is 18 wide, so 5 is 0.28 decades: the jump limit is set under that)
            rec.x = [rec.x[0], rec.x[1], rec.x[2] - 5.0]
            rec.dnll += 1.0
            rec.nll = rec.dnll
        return rec
    pts, why, solver, store = run(alter, ctl_branch_jump=0.1)
    branch = [r for r in solver.requests if str(r.source).startswith("branch:")]
    assert branch
    assert all(abs(r.x_start[2] - 3.0) <= 1.8 + 1e-9 for r in branch)
    assert any(str(c.source).startswith("branch:") for c in store.read("confirm"))
    assert all(abs(p.x[2] - 3.0) < 1.8 for p in pts if p.source != "optimum")      # the accepted points are on the continuation
    pts_off, _, solver_off, _ = run(alter, ctl_branch_jump=0.0)
    assert not [r for r in solver_off.requests if str(r.source).startswith("branch:")]
    assert any(abs(p.x[2] - 3.0) > 1.8 for p in pts_off if p.source != "optimum")


def test_a_relaunch_continues_with_the_same_hops():
    pr, solver = problem(lambda req, rec: rec)
    store = PR.MemoryStore()
    st = PR.WalkSettings(**CT)
    full, _ = PR.walk(pr, 0, +1, st, PR.MemoryStore())
    pts, _ = PR.walk(pr, 0, +1, st, store)
    store.flags.clear()
    store.rows["profile"] = store.rows["profile"][:5]                         # killed after four points
    again, _ = PR.walk(pr, 0, +1, st, store)
    assert [round(p.x_fixed, 9) for p in again] == [round(p.x_fixed, 9) for p in full]


def test_a_relaunch_takes_the_settled_continuation_over_its_probe_and_asks_for_nothing_more():
    def alter(req, rec):                        # the probe stops short at the dnll the continuation then settles at
        return stall(rec, pg=0.2, scale=1.0) if str(req.source).startswith("walk") and req.x_fixed - req.anchor_x[0] > 0.2 else rec
    pr, solver = problem(alter)
    store = PR.MemoryStore()
    st = PR.WalkSettings(**CT)
    first, _ = PR.walk(pr, 0, +1, st, store)
    n = len(solver.requests)
    store.flags.clear()
    again, _ = PR.walk(pr, 0, +1, st, store)
    assert len(solver.requests) == n                                          # nothing was asked again: every stored point already settled or is a recorded halving
    assert [round(p.x_fixed, 9) for p in again] == [round(p.x_fixed, 9) for p in first]
    assert all(a.settled() == b.settled() for a, b in zip(first, again))


def test_a_point_within_the_noise_of_the_optimum_is_settled_whatever_its_gradient_and_one_further_out_is_not():
    """The profile is at least 0, so a point at dnll 0.01 is within 0.01 nats of it: the projected gradient (0.2 here) cannot make it unsettled."""
    def alter(req, rec):
        return stall(rec, pg=0.2, scale=1.0) if str(req.source).startswith("walk") else rec
    pts, _, solver, _ = run(alter)
    near = [p for p in pts if p.source != "optimum" and p.dnll <= 0.05]
    assert near and all(PR._settled(p, PR.WalkSettings(**CT)) and not p.settled(PR.WalkSettings().settle_pg) for p in near)
    assert not any(str(r.source).startswith("cont:") and r.x_fixed < 1.0 + 0.4 for r in solver.requests)      # nothing spent on them
    assert any(str(r.source).startswith("cont:") for r in solver.requests)                                    # further out the point is continued
    far = [p for p in pts if p.dnll > 0.05 and p.verdict == "not_converged"]
    assert not far or not any(PR._settled(p, PR.WalkSettings(**CT)) for p in far)
    off = PR.WalkSettings(**CT, ctl_optimum_bound=False)
    assert not any(PR._settled(p, off) for p in near)
    assert not PR._settled(near[0], PR.WalkSettings())                                                         # and the default walk is not changed
