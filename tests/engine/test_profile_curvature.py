"""The second-derivative term of the profile's solver and predictor (``PYANTIGEN_PROFILE_CURVATURE``), and the two walk settings that go with it.

The toy problem has the shape of the microglia dwell time: parameter 1 is almost exactly compensated by parameter 0 as far as J can
tell, and its real curvature comes from a large residual that bends with it, which Gauss-Newton leaves out.
"""
import json

import numpy as np

from pyantigen.engine import Profile as PR, Profile_amici as PA, Profile_lm as LM, Profile_record as P

XS = np.zeros(3)
NAMES = ["a", "b", "c"]
S_TRUE = np.diag([0.0, 12.0, 0.0])                  # d2(0.5 r3^2)/db2 = 4 * 3 at the origin


def evaluate(x):
    a, b, c = x
    r = np.array([10 * (a + b), 0.3 * b, 5 * (c - 0.5 * a), 4.0 + 1.5 * b * b])
    J = np.array([[10, 10, 0], [0, 0.3, 0], [-2.5, 0, 5], [0, 3.0 * b, 0]], float)
    return float(0.5 * r @ r), r, J


def _solve(x0, **kw):
    lb, ub = np.full(3, -10.0), np.full(3, 10.0)
    return LM.minimize(evaluate, np.array(x0, float), lb, ub, [0, 1], LM.LmSettings(max_evals=100, **kw))      # c held: a can compensate b


def test_measure_curvature_finds_the_missing_term():
    S = PA.measure_curvature(evaluate, XS, evaluate(XS)[2], 0.005)
    assert np.allclose(S, S_TRUE, atol=1e-3)


def test_tangent_with_the_term_follows_the_profile():
    J, big = evaluate(XS)[2], (np.full(3, -np.inf), np.full(3, np.inf))
    assert abs(PR.tangent_matrix(J, XS, *big)[1, 0]) > 0.99                    # J'J: b undoes a completely
    assert abs(PR.tangent_matrix(J, XS, *big, extra=S_TRUE)[1, 0]) < 0.9       # with b's real curvature it does not


def test_secant_update_reproduces_the_curvature_along_the_step():
    s, y_s, y = np.array([1.0, 2.0, 0.0]), np.array([0.5, 3.0, 0.0]), np.array([2.0, 5.0, 0.0])
    S = LM.secant_update(np.eye(3), s, y_s, y)
    assert np.allclose(S @ s, y_s) and np.allclose(S, S.T)
    assert np.array_equal(LM.secant_update(np.eye(3), s, y_s, -y), np.eye(3))  # no positive curvature along the step: left alone


def test_model_matrix_is_positive_definite():
    G = np.diag([4.0, 1.0])
    H = LM.model_matrix(G, np.diag([-10.0, 2.0]))
    assert np.all(np.linalg.eigvalsh(H) > 0) and np.allclose(H, np.diag([4.0, 3.0]))
    assert np.allclose(LM.model_matrix(G, np.diag([-1.0, 2.0])), np.diag([3.0, 3.0]))


def test_solver_with_the_term_converges_in_fewer_evaluations():
    x0 = [0.0, -2.0, 1.0]
    plain = _solve(x0)
    fixed = _solve(x0, second_order=tuple(map(tuple, S_TRUE)), column_norms=tuple(np.linalg.norm(evaluate(XS)[2], axis=0)))
    assert fixed.verdict == "converged" and fixed.evals < plain.evals / 2 and abs(fixed.f - plain.f) < 1e-3


def test_solver_recovers_from_a_wrong_term():
    x0 = [0.0, -2.0, 1.0]
    plain = _solve(x0)
    wrong = _solve(x0, second_order=tuple(map(tuple, 20.0 * S_TRUE)))
    assert wrong.verdict == "converged" and abs(wrong.f - plain.f) < 1e-3


def test_run_measures_once_and_caches(tmp_path):
    class Provider:
        calls = 0

        def linear_residual_jacobian(self, p):
            Provider.calls += 1
            _f, r, J = evaluate(np.asarray(p, float))
            return r, J, 0.0

    st = PR.WalkSettings(curvature=True)
    lines = []
    PA.run(Provider(), NAMES, [(-10.0, 10.0)] * 3, ["lin"] * 3, XS, str(tmp_path), side=(0, 1), settings=st, log=lines.append)
    saved = json.loads((tmp_path / PA.CURVATURE_FILE).read_text())
    assert np.allclose(saved["second_order"], S_TRUE, atol=1e-3)
    again = []
    PA.run(Provider(), NAMES, [(-10.0, 10.0)] * 3, ["lin"] * 3, XS, str(tmp_path), side=(1, 1), settings=st, log=again.append)
    assert any("measuring the second derivative" in m for m in lines) and not any("measuring the second derivative" in m for m in again)


def test_densify_counts_a_point_within_fill_tol_of_the_level_as_the_crossing():
    st, store = PR.WalkSettings(max_gap=0.01, max_dgap=9.0), PR.MemoryStore()      # max_gap x the 20-wide box: 0.2
    names, big = ["a"], np.array([10.0])

    class Never:
        def solve(self, req):
            raise AssertionError("nothing below the crossing is left to fill")

    pr = PR.ProfileProblem(names=names, lb=-big, ub=big, best_x=np.zeros(1), anchor_nll=0.0, solver=Never())
    rec = lambda x, d: PR.PointRecord(param="a", param_idx=0, x_fixed=x, x=[x], nll=d, dnll=d, verdict="converged", value=x, direction=1)
    for x, d in ((0.0, 0.0), (0.1, st.level - 0.002), (1.0, 4.0)):
        store.append("profile", rec(x, d))
    assert PR.densify(pr, 0, +1, st, store) == []


def test_settings_come_from_the_environment():
    _mode, st = PA.settings_from_env({PA.CURVATURE_ENV: "1", PA.STOP_MARGIN_ENV: "0.5", PA.NEWTON_TOL_ENV: "1e-3"})
    assert st.curvature and st.stop_margin == 0.5 and st.newton_tol == 1e-3
    st = PA.settings_from_env({})[1]
    assert not st.curvature and st.stop_margin == 1.5 and st.newton_tol is None


def test_measure_curvature_stays_inside_the_bounds():
    seen = []

    def watched(x):
        seen.append(np.array(x, float))
        return evaluate(x)

    lb, ub = np.array([-10.0, 0.0, -10.0]), np.full(3, 10.0)                 # b sits on its lower bound
    S = PA.measure_curvature(watched, XS, evaluate(XS)[2], 0.005, lb, ub)
    assert all(np.all(x >= lb) and np.all(x <= ub) for x in seen)
    assert np.allclose(S, S_TRUE, atol=0.05)                                 # one-sided at the bound: a little less exact


def test_measure_curvature_leaves_a_parameter_it_cannot_evaluate_at_plain_gauss_newton():
    lines = []

    def failing(x):
        return None if x[1] > 0.001 else evaluate(x)

    S = PA.measure_curvature(failing, XS, evaluate(XS)[2], 0.005, log=lines.append)
    assert np.allclose(S[1, :], 0.0) and np.allclose(S[:, 1], 0.0) and np.allclose(S, S.T)
    assert any("not measured for parameter 1" in m for m in lines)


def test_curvature_file_from_other_floors_is_refused(tmp_path):
    st = PR.WalkSettings(curvature=True)
    J = evaluate(XS)[2]
    PA.profile_curvature(evaluate, XS, J, NAMES, st, str(tmp_path), lambda *_: None, floors="aaaa")
    PA.profile_curvature(evaluate, XS, J, NAMES, st, str(tmp_path), lambda *_: None, floors="aaaa")
    try:
        PA.profile_curvature(evaluate, XS, J, NAMES, st, str(tmp_path), lambda *_: None, floors="bbbb")
    except RuntimeError as exc:
        assert "floors_sha256" in str(exc)
    else:
        raise AssertionError("a curvature file written under other floors was reused")


def test_ctl_errors_skips_a_hop_to_or_from_a_point_without_dnll():
    st = PR.WalkSettings(controlled=True)
    pts = [P.PointRecord(param="a", x_fixed=float(i), dnll=d, verdict="converged" if d is not None else "failed")
           for i, d in enumerate([0.0, 0.1, None, 0.5])]
    assert len(PR.ctl_errors(pts, st)) == 1                                  # only 0.0 -> 0.1 counts; neither hop through the failed point does
