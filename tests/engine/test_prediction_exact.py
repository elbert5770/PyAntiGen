"""``pyantigen.engine.Prediction_exact``: the pure logic (Hermite root, bracket proposals, the seeded path, the floor-stall rule, resume) and the constrained solve on a fake linear-Gaussian
problem with a known answer. No model is simulated.

For a linear residual r = A p - b and g = x_0 the prediction profile is exactly the Wald one: dnll(z) = 0.5 (z - z_hat)^2 / cov_00, the interval z_hat +- 1.96 sqrt(cov_00),
and the Lagrange multiplier of the penalty solution is d dnll / dz = (z - z_hat) / cov_00 (the check of the sign and scale on the fake).
"""
import math
import json
import os

import numpy as np
import pytest

pytest.importorskip("pyantigen.engine.Profile_lm")
from pyantigen.engine import Prediction_exact as PP  # noqa: E402
from pyantigen.engine.Analytic_gradient import SimTable  # noqa: E402

L = PP.LEVEL


def test_hermite_root_matches_the_quadratic():
    # dnll = s^2 / 2, slope s: the Hermite interpolant of a quadratic is exact
    root = PP.hermite_root(1.0, 0.5, 1.0, 3.0, 4.5, 3.0, L)
    assert root == pytest.approx(math.sqrt(2 * L), abs=1e-9)
    with pytest.raises(ValueError):
        PP.hermite_root(1.0, 5.0, 1.0, 3.0, 6.0, 3.0, L)       # no bracket


def fake_side(delta, slope):
    def solve(u, start):
        s = u
        return {"u": u, "dnll": delta(s), "lam_u": slope(s), "usable": True, "x": [u]}
    return solve


def test_crossing_of_a_quadratic_and_a_skewed_profile():
    a = 0.7
    res, pts = PP.serial_crossing(fake_side(lambda s: s * s / (2 * a * a), lambda s: s / (a * a)), 0.0, a, +1)
    assert res["status"] == "done"
    assert res["root"] == pytest.approx(math.sqrt(2 * L) * a, rel=1e-3)
    # skewed: dnll = 0.5 s^2 + 0.2 s^3 (up) has a root below the Wald one
    d, l = (lambda s: 0.5 * s * s + 0.2 * s ** 3), (lambda s: s + 0.6 * s * s)
    res, pts = PP.serial_crossing(fake_side(d, l), 0.0, 1.0, +1)
    s = np.linspace(0, 3, 300001)
    expected = s[np.argmax(d(s) > L)]
    assert res["status"] == "done"
    assert res["root"] == pytest.approx(expected, rel=2e-3)
    assert len(pts) <= 6                                          # a handful of solves, not a walk


def test_open_side_is_reported():
    res, pts = PP.serial_crossing(fake_side(lambda s: 0.05 * s, lambda s: 0.05), 0.0, 1.0, +1, max_s=20.0)
    assert res["status"] == "open"
    assert res["root"] is None


def test_unusable_points_do_not_set_the_bracket():
    pts = [{"s": 2.0, "d": 9.0, "l": 4.0, "usable": False}, {"s": 1.0, "d": 0.5, "l": 1.0, "usable": True}]
    r = PP.propose(pts, w=1.0)
    assert r["status"] in ("extend", "refine") and r["s_out"] is None


def test_g_and_grad_chain_rule_with_log10_scale():
    # table columns c1 = 3 p0, c2 = 2 + p1 at one row; D = d(table)/d(p_lin); g = c1 / c2 ("ratio")
    p = np.array([2.0, 5.0])
    data = np.array([[10.0, 3 * p[0], 2 + p[1]]])
    D = np.zeros((1, 3, 2))
    D[0, 1, 0], D[0, 2, 1] = 3.0, 1.0
    tg = {"func": "ratio", "columns": ["c1", "c2"], "times_h": [10.0]}
    g, dg = PP.g_and_grad(tg, SimTable(["time", "c1", "c2"], data), D, p, ["log10", "lin"])
    assert g == pytest.approx(6.0 / 7.0)
    dg_dp0, dg_dp1 = 3.0 / 7.0, -6.0 / 49.0
    assert dg[0] == pytest.approx(dg_dp0 * math.log(10.0) * p[0], rel=1e-6)       # log10 parameter: ln10 * p
    assert dg[1] == pytest.approx(dg_dp1, rel=1e-6)


class FakeProvider:
    """r = A p - b, so f = 0.5 |r|^2; sims is empty (the target is a parameter)."""
    sims = {}

    def __init__(self, A, b):
        self.A, self.b = np.asarray(A, float), np.asarray(b, float)

    def linear_residual_jacobian(self, p_lin):
        return self.A @ np.asarray(p_lin) - self.b, self.A.copy(), 0.0


def test_penalty_solve_reproduces_wald_and_the_multiplier():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(12, 3))
    p_hat = np.array([0.4, -0.2, 0.9])
    b = A @ p_hat                                           # a perfect fit: f(p_hat) = 0
    cov = np.linalg.inv(A.T @ A)
    sd = math.sqrt(cov[0, 0])
    prov = FakeProvider(A, b)
    tg = {"name": "p0", "func": "param", "index": 0, "positive": False}
    ev = PP.PPLEvaluator(prov, ["lin"] * 3, [tg])
    f0 = ev.full(p_hat)[0]
    lb, ub = np.full(3, -50.0), np.full(3, 50.0)
    z = p_hat[0] + 1.3 * sd
    rec = PP.solve_point(ev, "p0", p_hat, lb, ub, z, sd, f0)
    assert rec["usable"]
    assert rec["g"] == pytest.approx(z, abs=2e-2 * sd)
    assert rec["dnll"] == pytest.approx(0.5 * (rec["g"] - p_hat[0]) ** 2 / cov[0, 0], rel=1e-2)
    assert rec["lam_u"] == pytest.approx((rec["g"] - p_hat[0]) / cov[0, 0], rel=2e-2)   # V5: sign and scale of d dnll / dz
    # the whole crossing, both sides
    for direction in (+1, -1):
        def solve(u, start, direction=direction):
            r = PP.solve_point(ev, "p0", p_hat if start is None else np.array(start), lb, ub, u, sd, f0)
            return {"u": r["u"], "dnll": r["dnll"], "lam_u": r["lam_u"], "usable": r["usable"], "x": r["x"]}
        res, pts = PP.serial_crossing(solve, p_hat[0], sd, direction)
        assert res["status"] == "done"
        assert res["root"] == pytest.approx(1.9600 * sd, rel=2e-2)


def test_unconverged_solve_is_continued_then_declared_stuck():
    calls = []

    def solve(u, start):
        calls.append(start)
        ok = start == "warm"                                     # converges only when continued from its own last iterate
        return {"u": u, "dnll": u * u / 2, "lam_u": u, "usable": ok, "x": "warm"}
    res, pts = PP.serial_crossing(solve, 0.0, 1.0, +1)
    assert res["status"] == "done" and calls.count("warm") >= 1

    n = []

    def never(u, start):
        n.append(1)
        return {"u": u, "dnll": 0.5, "lam_u": 1.0, "usable": False, "x": [0.0]}
    res, pts = PP.serial_crossing(never, 0.0, 1.0, +1)
    assert res["status"] == "stuck"
    assert len(n) == 3                                           # one solve plus two warm restarts, then no repeat of the same point


def test_pred_settings_converge_on_the_fake_and_keep_the_multiplier():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(12, 3))
    p_hat = np.array([0.4, -0.2, 0.9])
    cov = np.linalg.inv(A.T @ A)
    sd = math.sqrt(cov[0, 0])
    ev = PP.PPLEvaluator(FakeProvider(A, A @ p_hat), ["lin"] * 3, [{"name": "p0", "func": "param", "index": 0, "positive": False}])
    f0 = ev.full(p_hat)[0]
    z = p_hat[0] + 1.3 * sd
    rec = PP.solve_point(ev, "p0", p_hat, np.full(3, -50.0), np.full(3, 50.0), z, sd, f0, rhos=PP.PRED_RHOS, lm=PP.PRED_LM)
    assert rec["usable"] and rec["verdict"] == "converged"
    assert rec["dnll"] == pytest.approx(0.5 * (rec["g"] - p_hat[0]) ** 2 / cov[0, 0], rel=1e-2)
    assert rec["lam_u"] == pytest.approx((rec["g"] - p_hat[0]) / cov[0, 0], rel=2e-2)
    assert rec["dnll_at_target"] == pytest.approx(0.5 * (z - p_hat[0]) ** 2 / cov[0, 0], rel=2e-3)      # the multiplier's correction to the target (one penalty stage leaves a small miss)
    assert len(PP.PRED_RHOS) == 1 and PP.PRED_LM["strict_newton_tol"] == 1e-4


def test_scale_w_is_floored_where_the_delta_sd_collapses():
    assert PP.floor_w(3.3e-12, 0.0336) == pytest.approx(0.0084)                  # a tie of the normalization's maximum at the optimum (CM at 2.25 h): no solve was made with w = 3e-12
    assert PP.floor_w(0.06, 0.113) == 0.06                                       # an ordinary delta sd is untouched
    assert PP.floor_w(0.0, 0.0) == 0.0


def test_stuck_guard_compares_targets_not_attained_values():
    n = []

    def never(u, start, retry=False):
        n.append(retry)
        return {"u": u + 1e-5, "dnll": 0.5, "lam_u": 1.0, "usable": False, "x": [0.0]}      # attained value differs from the target by a constraint error
    res, pts = PP.serial_crossing(never, 0.0, 1.0, +1, retry_kw={"retry": True})
    assert res["status"] == "stuck" and n == [False, True, True]


def test_far_failed_step_is_bisected_back():
    """A step far beyond the level that does not converge (seen: dnll 1129, budget spent) is not retried: the next target is halfway back."""
    a, targets = 1.5, []                                          # the true scale is 3 times the assumed width, so the doubling overshoots

    def solve(u, start, retry=False):
        targets.append(u)
        if u > 3.5 and not retry:
            return {"u": u - 0.1, "dnll": 1129.0, "lam_u": 1e5, "usable": False, "x": [u]}       # fails far
        return {"u": u, "dnll": u * u / (2 * a * a), "lam_u": u / (a * a), "usable": True, "x": [u]}
    res, pts = PP.serial_crossing(solve, 0.0, 0.5, +1, retry_kw={"retry": True})
    assert res["status"] == "done"
    assert res["root"] == pytest.approx(math.sqrt(2 * L) * a, rel=1e-3)
    failed = [p for p in pts if p["far"]]
    assert failed and all(targets.count(p["s_target"]) == 1 for p in failed)    # no warm restart of a far failure
    # every target after the failure is below it
    k = targets.index(failed[0]["s_target"])
    assert all(t < failed[0]["s_target"] for t in targets[k + 1:])


def test_far_failure_next_to_the_last_usable_point_is_stuck():
    def solve(u, start, retry=False):
        return {"u": u, "dnll": 1e3, "lam_u": 1.0, "usable": False, "x": [u]}
    res, pts = PP.serial_crossing(solve, 0.0, 1.0, +1, retry_kw={"retry": True})
    assert res["status"] == "stuck"


def test_resume_from_solve_records():
    """The points of an interrupted side are rebuilt from the JSON records; the result equals the uninterrupted one and no solved target is solved again."""
    a = 0.7
    calls = []

    def solve(u, start, retry=False):
        calls.append(u)
        return {"u": u, "dnll": u * u / (2 * a * a), "lam_u": u / (a * a), "usable": True, "x": [u]}
    res0, pts0 = PP.serial_crossing(solve, 0.0, a, +1)
    n_full = len(calls)
    records = [{"u_target": p["s_target"], "u": p["u"], "dnll": p["d"], "lam_u": p["l"], "usable": p["usable"], "x": p["x"]} for p in pts0[:2]]    # preempted after two solves
    calls.clear()
    pts = PP.restore_points(records, 0.0, +1)
    res, pts1 = PP.serial_crossing(solve, 0.0, a, +1, points=pts)
    assert res["root"] == pytest.approx(res0["root"], rel=1e-12)
    assert len(calls) == n_full - 2 and not set(calls) & {r["u_target"] for r in records}
    # a record of a negative direction: s = -(u - u_hat), slope sign flips
    r = PP.restore_points([{"u_target": -1.0, "u": -1.01, "dnll": 1.0, "lam_u": -2.0, "usable": True, "x": [0]}], 0.0, -1)[0]
    assert r["s"] == pytest.approx(1.01) and r["l"] == pytest.approx(2.0) and r["s_target"] == pytest.approx(1.0)


def test_resume_gives_unfinished_warm_restarts_first():
    calls = []

    def solve(u, start, retry=False):
        calls.append(retry)
        return {"u": u, "dnll": u * u / 2, "lam_u": u, "usable": True, "x": [u]}
    rec = [{"u_target": 1.96, "u": 1.96, "dnll": 1.9, "lam_u": 1.96, "usable": False, "x": [1.96]}]       # one unconverged solve was recorded, the restart never ran
    res, pts = PP.serial_crossing(solve, 0.0, 1.0, +1, retry_kw={"retry": True}, points=PP.restore_points(rec, 0.0, +1))
    assert calls[0] is True and res["status"] == "done"


def test_floor_stall_rule_and_reassess():
    reason = "no model decrease available (pred 1.7e-13, lam 1.51e+06)"
    assert PP.floor_stall("not_converged", reason, 6e-6)
    assert PP.floor_stall("not_converged", reason, 1.5e-4)                                       # the constraint miss one penalty stage at rho 1e-2 leaves
    assert not PP.floor_stall("not_converged", reason, 2e-3)
    assert not PP.floor_stall("not_converged", reason, 0.175)                                    # the constraint is not met: the 50-evaluation failure of the silk pilot
    assert not PP.floor_stall("not_converged", "no model decrease available (pred 3e-4, lam 1e6)", 1e-6)   # still a real decrease on offer
    assert not PP.floor_stall("not_converged", "evaluation budget spent", 1e-6)
    assert not PP.floor_stall("not_converged", "no model decrease available (plateau: 0.001 nats in the last 5 evaluations, lam 1e3)", 1e-6)
    rec = {"u_target": 0.2, "u": 0.2, "dnll": 3.3, "lam_u": 40.0, "usable": False, "verdict": "not_converged", "reason": reason, "cerr": 4e-6, "x": [0]}
    assert PP.reassess(rec)["usable"] and PP.restore_points([rec], 0.0, +1)[0]["usable"]
    assert not PP.reassess(dict(rec, cerr=1e-2))["usable"]


def test_dtol_closes_a_bracket_whose_end_is_on_the_level():
    pts = [{"s": 1.0, "d": 1.5, "l": 3.0, "usable": True}, {"s": 1.4, "d": L + 5e-5, "l": 4.0, "usable": True}]
    assert PP.propose(pts, w=0.1)["status"] == "refine"
    r = PP.propose(pts, w=0.1, dtol=1e-3)
    assert r["status"] == "done" and r["root"] == pytest.approx(1.4, abs=1e-3)
    seed = [{"s": 1.0, "d": 1.5, "l": 3.0, "usable": True, "seed": 3}, {"s": 1.4, "d": 5.0, "l": 9.0, "usable": True}]
    assert PP.propose(seed, w=0.1, dtol=1e-3)["status"] == "refine"        # a seed's dnll is an upper bound, not a solved value: it never closes a bracket by being near the level


def test_seeded_proposals_start_ten_percent_beyond_the_ensemble_and_stay_small():
    seed = {"s": 0.5, "d": 1.8, "l": 7.2, "usable": True, "x": [0.0], "seed": 9}
    r = PP.propose_seeded([seed], 0.5, True, w=0.1)
    assert r["status"] == "extend" and r["next"][0] == pytest.approx(0.55)
    # a solved point 0.2 nats under the level with slope 4: Newton step 1.25 * 0.2 / 4 = 0.0625, inside [0.0025, 0.25]
    solved = {"s": 0.55, "d": L - 0.2, "l": 4.0, "usable": True, "x": [0.0]}
    assert PP.propose_seeded([seed, solved], 0.5, True, w=0.1)["next"][0] == pytest.approx(0.55 + 0.0625)
    flat = dict(solved, l=1e-6)                                                            # no slope: the step is capped at half the ensemble extent
    assert PP.propose_seeded([seed, flat], 0.5, True, w=0.1)["next"][0] == pytest.approx(0.55 + 0.25)
    assert PP.propose_seeded([], 1.96 * 0.1, False, w=0.1)["next"][0] == pytest.approx(0.196)   # no member: the first target is the delta endpoint


def test_seeded_crossing_needs_few_solves_and_starts_from_the_member():
    a = 1.0
    starts, calls = [], []

    def solve(u, start, retry=False):
        calls.append(u)
        starts.append(start)
        return {"u": u, "dnll": u ** 3 / 3.0 + u * u / 2.0 * 0.6, "lam_u": u * u + 0.6 * u, "usable": True, "x": [u]}
    d = lambda s: s ** 3 / 3.0 + 0.3 * s * s
    s_true = float(np.linspace(0, 5, 500001)[np.argmax(d(np.linspace(0, 5, 500001)) > L)])
    seed = {"s": 0.8 * s_true, "d": 0.7 * L, "l": 2 * 0.7 * L / (0.8 * s_true), "usable": True, "x": ["member"], "seed": 4, "s_target": 0.8 * s_true, "tries": 0, "far": False}
    res, pts = PP.serial_crossing(solve, 0.0, 0.5, +1, points=[seed], proposer=lambda ps: PP.propose_seeded(ps, seed["s"], True, 0.5))
    assert res["status"] == "done" and res["root"] == pytest.approx(s_true, abs=0.02)
    assert starts[0] == ["member"] and len(calls) <= 4 and calls[0] == pytest.approx(0.88 * s_true)


def test_ensemble_seeds_and_the_extreme_member(tmp_path):
    root = tmp_path / "ens"
    (root / "files").mkdir(parents=True)
    names, scales = ["a", "b"], ["log10", "lin"]
    mem = [{"id": 0, "dnll": 0.0, "values": {"a": 10.0, "b": 1.0}}, {"id": 1, "dnll": 1.5, "values": {"a": 100.0, "b": 2.0}},
           {"id": 2, "dnll": 1.9, "values": {"a": 1.0, "b": 0.5}}, {"id": 3, "dnll": 2.5, "values": {"a": 1.0, "b": 0.1}}, {"id": 4, "dnll": 1.0, "values": {"a": 2.0, "b": 0.3}}]
    json.dump({"names": names, "scales": scales, "members": mem}, open(root / "members.json", "w"))
    for i, g in ((0, 1.0), (1, 1.4), (2, 0.7), (3, 0.2)):
        np.savez(root / "files" / f"member_{i}.npz", **{"M0.0:t": np.array([0.0, 10.0]), "M0.0:y": np.array([g, g])})
    tg = {"figure_key": "M0.0", "plot_t": 5.0}
    seeds = PP.ensemble_seeds(tg, str(root / "members.json"), str(root / "files"), names, scales)
    assert [m["id"] for m in seeds] == [0, 1, 2]                                           # outside the level (3) and not simulated (4) are left out
    assert seeds[1]["x"] == [2.0, 2.0] and seeds[1]["g"] == pytest.approx(1.4)               # log10 for 'a', as is for 'b'
    up = PP.seed_point(seeds, math.log(1.0), +1, True)
    dn = PP.seed_point(seeds, math.log(1.0), -1, True)
    assert up["seed"] == 1 and up["s"] == pytest.approx(math.log(1.4)) and dn["seed"] == 2 and dn["s"] == pytest.approx(-math.log(0.7))
    assert up["l"] == pytest.approx(2 * 1.5 / up["s"])
    assert PP.seed_point(seeds[:1], 0.0, +1, True) is None                                   # the optimum alone is no edge
    with pytest.raises(RuntimeError):
        PP.ensemble_seeds(tg, str(root / "members.json"), str(root / "files"), names, ["lin", "lin"])


def test_callable_target_function_gets_value_and_gradient():
    """func may be a callable h(table, target): dg/dtable by central differences in column space, contracted with D, so any smooth function of the columns is a target."""
    cols = ["time", "x", "y"]
    tbl = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0]])
    h = lambda t, tg: float(t["x"][0] * t["y"][1] + t["y"][0] ** 2)                    # 2*5 + 9 = 19
    tg = {"columns": ["x", "y"], "times_h": [1.0, 2.0], "func": h}
    D = np.zeros((2, 3, 2))
    D[0, 1, 0], D[0, 2, 1], D[1, 2, 0], D[1, 2, 1] = 1.0, 1.0, 1.0, 2.0
    g, dg = PP.g_and_grad(tg, SimTable(cols, tbl), D, [1.0, 1.0], ["lin", "lin"])
    # dh/dx0 = y1 = 5 (D[0,x,0] = 1), dh/dy0 = 2 y0 = 6 (D[0,y,1] = 1), dh/dy1 = x0 = 2 (D[1,y,0] = 1, D[1,y,1] = 2)
    assert g == pytest.approx(19.0)
    assert dg[0] == pytest.approx(5.0 * 1.0 + 2.0 * 1.0, rel=1e-6)
    assert dg[1] == pytest.approx(6.0 * 1.0 + 2.0 * 2.0, rel=1e-6)


def test_collect_writes_the_table_of_finished_sides(tmp_path):
    def side(direction, g, edge, status="done"):
        return {"target": "t1", "direction": direction, "g_hat": 1.0, "u_hat": 0.0, "w": 0.1, "f0": 0.0, "solved": [],
                "result": {"status": status, "ppl_endpoint_g": g, "delta_endpoint_g": g * 1.01, "ensemble_edge_g": edge, "contains_ensemble": True}}
    json.dump(side(+1, 1.5, 1.4), open(tmp_path / "exact_t1_up.json", "w"))
    json.dump(side(-1, 0.6, 0.7, "stuck"), open(tmp_path / "exact_t1_down.json", "w"))
    rows = PP.collect(str(tmp_path))
    assert len(rows) == 1 and rows[0]["exact_lo"] == 0.6 and rows[0]["exact_hi"] == 1.5 and rows[0]["ensemble_hi"] == 1.4
    assert rows[0]["up_status"] == "done" and rows[0]["down_status"] == "stuck" and rows[0]["contains_ensemble"] is True
    assert (tmp_path / "exact_table.csv").exists() and (tmp_path / "exact_table.json").exists()


def test_peaknorm_value_and_gradient():
    """g = y(t*) / max over the data rows (a tracer panel normalized to its peak): value, and the gradient through both the t* row and the peak row."""
    cols = ["time", "[Gadobutrol_CM]"]
    tbl = np.array([[0.5, 0.4], [1.0, 0.2], [2.0, 0.9], [3.0, 0.5]])           # row 0 is t* (not a data time), rows 1-3 the data times; the peak is row 2
    tg = {"columns": ["[Gadobutrol_CM]"], "times_h": [0.5, 1.0, 2.0, 3.0], "func": "peaknorm"}
    D = np.zeros((4, 2, 1))
    D[:, 1, 0] = [1.0, 2.0, 3.0, 4.0]
    g, dg = PP.g_and_grad(tg, SimTable(cols, tbl), D, [1.0], ["lin"])
    assert g == pytest.approx(0.4 / 0.9)
    assert dg[0] == pytest.approx((1.0 * 0.9 - 0.4 * 3.0) / 0.81, rel=1e-6)


def test_a_ratio_is_floored_at_1e_minus_10_unless_the_target_says_otherwise():
    cols = ["time", "[A]", "[B]"]
    tg = {"name": "r", "columns": ["[A]", "[B]"], "times_h": [0.5], "func": "ratio"}
    small = SimTable(cols, np.array([[0.5, 4e-13, 2e-12]]))                     # a model in small units: the default floor of 1e-10 is above its denominator
    assert PP.RATIO_FLOOR == 1e-10 and PP.h_ratio(small, tg) == pytest.approx(4e-3)       # as on main: np.maximum(den, 1e-10)
    assert PP.h_ratio(small, {**tg, "floor": None}) == pytest.approx(0.2)       # no floor: the ratio of the table
    assert PP.h_ratio(small, {**tg, "floor": 1e-13}) == pytest.approx(0.2)
    assert PP.h_ratio(SimTable(cols, np.array([[0.5, 1.0, 0.0]])), tg) == pytest.approx(1e10)     # a zero denominator is floored, not an error
    with pytest.raises(RuntimeError, match="target r.*no floor"):
        PP.h_ratio(SimTable(cols, np.array([[0.5, 1.0, 0.0]])), {**tg, "floor": None})


def test_peaknorm_overshoot_between_samples():
    """t* is not a sample: the curve may exceed 1.0 there, as the figure's does (the peak is over the data rows only)."""
    cols = ["time", "[Gadobutrol_BrainISF]"]
    tbl = np.array([[5.0, 1.3], [1.0, 0.5], [6.0, 1.0]])
    tg = {"columns": ["[Gadobutrol_BrainISF]"], "times_h": [5.0, 1.0, 6.0], "func": "peaknorm"}
    assert PP.h_peaknorm(SimTable(cols, tbl), tg) == pytest.approx(1.3)


# --- the command line -------------------------------------------------------------------------------------------------------------------

def _parser():
    import argparse
    from pyantigen.engine import Prediction
    p = argparse.ArgumentParser()
    p.add_argument("--optimize")
    p.add_argument("--backend")
    p.add_argument("--diagnostics", default="_NO_DIAGNOSTICS")
    Prediction.add_arguments(p)
    return Prediction, p


def test_predict_exact_arguments_are_checked_and_handed_to_the_profile_stage():
    from unittest import mock
    Prediction, p = _parser()
    ok = ["--optimize", "PROB", "--backend", "amici", "--diagnostics", "PROFILE_ONLY", "--predict", "exact", "--predict-stage", "solve", "--predict-target", "t1", "--predict-side", "down"]
    for bad in (["--predict", "exact", "--predict-stage", "solve", "--predict-target", "t1"],                                         # no --optimize --backend amici
                ["--optimize", "PROB", "--backend", "amici", "--predict", "exact", "--predict-stage", "solve", "--predict-target", "t1"],   # not a profile preset
                ["--optimize", "PROB", "--backend", "amici", "--diagnostics", "PROFILE_ONLY", "--predict", "exact", "--predict-stage", "solve"],   # no target
                ["--optimize", "PROB", "--backend", "amici", "--diagnostics", "PROFILE_ONLY", "--predict", "exact", "--predict-stage", "members"],  # an ensemble stage
                ok + ["--predict-method", "seeded"]):                                                                                # seeded without an ensemble
        with mock.patch.dict(os.environ, {}), pytest.raises(SystemExit):
            Prediction.check_arguments(p.parse_args(bad), p)
    with mock.patch.dict(os.environ, {}):
        for k in ("PYANTIGEN_PROFILE_STORE_TAG", "PYANTIGEN_SIGMA_FLOOR", "PYANTIGEN_SKIP_WALD"):
            os.environ.pop(k, None)
        Prediction.check_arguments(p.parse_args(ok + ["--predict-members", "m.json", "--predict-out", "files"]), p)
        opt = json.loads(os.environ[PP.ENV_OPTIONS])
        assert opt["stage"] == "solve" and opt["target"] == "t1" and opt["side"] == "down" and opt["problem"] == "PROB" and opt["method"] is None
        assert opt["members"].endswith("m.json") and opt["files"].endswith("files")
        assert os.environ["PYANTIGEN_PROFILE_STORE_TAG"] == PP.DEFAULT_TAG and os.environ["PYANTIGEN_SIGMA_FLOOR"] == "fixed" and os.environ["PYANTIGEN_PREDICT_EXACT_ACTIVE"] == "1"
    assert PP.ENV_OPTIONS not in os.environ


def test_target_of_two_replicates_value_gradient_and_rows():
    """g = percent(drug) - percent(vehicle), each from its own table and sensitivities: value, gradient against central differences in p, and the rows asked of both replicates."""
    A = {"drug": np.array([[2.0, 0.5], [1.0, 3.0]]), "vehicle": np.array([[1.5, 0.2], [3.0, 0.4]])}       # column c at rows (t, baseline) is 1 + A p

    def stash(p):
        out = {}
        for name, M in A.items():
            D = np.zeros((2, 2, 2))
            D[:, 1, :] = M
            out[name] = (SimTable(["time", "c"], np.column_stack([[10.0, 5.0], 1.0 + M @ p])), D)
        return out

    def h(tables, tg):
        pct = lambda t: 100.0 * t["c"][0] / t["c"][1]
        return float(pct(tables["drug"]) - pct(tables["vehicle"]))
    tg = {"name": "d", "func": h, "columns": ["c"], "replicates": {"drug": [10.0, 5.0], "vehicle": [10.0, 5.0]}, "positive": False}
    p = np.array([0.7, 1.3])
    g, dg = PP.g_and_grad_multi(tg, stash(p), p, ["lin", "lin"])
    assert g == pytest.approx(h({n: t for n, (t, _D) in stash(p).items()}, tg))
    for k in range(2):
        e = np.zeros(2)
        e[k] = 1e-6
        fd = (PP.g_and_grad_multi(tg, stash(p + e), p + e, ["lin", "lin"])[0] - PP.g_and_grad_multi(tg, stash(p - e), p - e, ["lin", "lin"])[0]) / 2e-6
        assert dg[k] == pytest.approx(fd, rel=1e-5)

    class Sim:
        extra_times = [7.0]

        def tables(self):
            return None

    class Provider:
        sims = {"drug": Sim(), "vehicle": Sim()}
    from unittest import mock
    with mock.patch("pyantigen.engine.Profile_lm.amici_evaluate", return_value=None):
        ev = PP.PPLEvaluator(Provider(), ["lin", "lin"], [tg])
        ev.add_times()
        assert Provider.sims["drug"].extra_times == [5.0, 7.0, 10.0] and Provider.sims["vehicle"].extra_times == [5.0, 7.0, 10.0]
        with pytest.raises(ValueError):
            PP.PPLEvaluator(Provider(), ["lin", "lin"], [dict(tg, func="column")])


def test_side_simulation_gives_the_columns_the_objective_lacks():
    """A target that reads a reaction rate of a fitted arm, or an arm outside the objective, reads a side simulation; its columns are the union over all targets, it is integrated only
    when one of its targets is asked for, and a failed integration rejects the evaluation."""
    class Sim:
        def __init__(self, columns):
            self.columns, self.extra_times, self.calls = ["time", *columns], [], 0

        def tables(self, *a):
            self.calls += 1
            if self.fail:
                raise RuntimeError("integration failed")
            n = len(self.columns) - 1
            return SimTable(self.columns, np.column_stack([[10.0], np.arange(1.0, n + 1.0)[None, :]])), np.zeros((1, n + 1, 1))
        fail = False

    class Provider:
        sims = {"fitted": Sim(["x"])}
        groups = replicates = models = {}
    targets = [{"name": "x", "replicate": "fitted", "func": "column", "columns": ["x"], "times_h": [10.0]},
               {"name": "rate", "replicate": "fitted", "func": "column", "columns": ["J2", "J1"], "times_h": [10.0]},
               {"name": "other", "replicate": "twin", "func": "column", "columns": ["J1"], "times_h": [10.0]}]
    assert PP.side_columns(Provider(), targets) == {"fitted": ["J1", "J2"], "twin": ["J1"]}
    side = {"fitted": Sim(["J1", "J2"]), "twin": Sim(["J1"])}
    from unittest import mock
    base = lambda x: (0.0, np.zeros(1), np.zeros((1, 1)))
    with mock.patch("pyantigen.engine.Profile_lm.amici_evaluate", return_value=base):
        with pytest.raises(ValueError):
            PP.PPLEvaluator(Provider(), ["lin"], targets)                     # no side simulations given
        ev = PP.PPLEvaluator(Provider(), ["lin"], targets[1:], side=side)
        ev.add_times()
        assert side["fitted"].extra_times == [10.0] and side["twin"].extra_times == [10.0] and Provider.sims["fitted"].extra_times == []
        gs = ev.full(np.zeros(1), ["rate"])[3]
        assert gs["rate"][0] == pytest.approx(2.0)                            # the first column of the target, J2, is the side table's second
        assert side["fitted"].calls == 1 and side["twin"].calls == 0
        assert ev.full(np.zeros(1), [])[3] == {} and side["fitted"].calls == 1 and side["twin"].calls == 0       # [] is no target (a fit needs the objective only), not all of them
        assert set(ev.full(np.zeros(1))[3]) == {"rate", "other"} and side["fitted"].calls == 2 and side["twin"].calls == 1      # None is every target, and runs their side simulations
        side["twin"].fail = True
        assert ev.full(np.zeros(1), ["other"]) is None


def test_an_evaluator_without_targets_needs_no_project_hook(monkeypatch):
    """A sampler run with no targets (--sample-no-targets) must work in a project that defines no exact_targets: the hook is read only when a target needs a side simulation."""
    from unittest import mock
    from pyantigen.engine import Prediction as P
    monkeypatch.setattr(P, "project_hooks", lambda: None)
    class Provider:
        sims, groups, replicates, models = {}, {}, {}, {}
    with mock.patch("pyantigen.engine.Profile_lm.amici_evaluate", return_value=lambda x: (0.0, np.zeros(1), np.zeros((1, 1)))):
        ev = PP.make_evaluator({"problem": "p"}, Provider(), ["lin"], [])
    assert ev.targets == {} and getattr(ev, "side", {}) == {}
    with pytest.raises(RuntimeError, match="exact_targets"):
        PP.project_targets("p")                                                  # asking for the project's targets without the hook is still an error
