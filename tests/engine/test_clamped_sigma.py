"""Clamped concentrated sigma: a block's sigma profiled out within the bounds of its noise parameter.

``clamped_sigma_term(S, n, L, U, log_c) = n ln s* + S / (2 s*^2) + log_c`` with ``s* = clip(sqrt(S/n), L, U)``, and
``profiled_sigma_term(S, n) = 0.5 n ln(S/n)`` (unchanged). Without the constants clamped(0, inf) is the profiled term + n/2
(the cap's convention); with include_constant=True the two are equal and are the Gaussian -log L. Checked against each other,
against the Gaussian -log L written out row by row (scipy), against finite differences, and for what must not change:
profiled, declared, per-point and cap blocks, the fixed-sigma mode, and the fit and profile fingerprints without bounds.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

from pyantigen.engine import Optimize as O
from pyantigen.engine.Analytic_gradient import AnalyticGradientError, LossGradient, SimTable
from pyantigen.engine.Fit_cache import fit_fingerprint
from pyantigen.engine.Profile_checkpoint import spec_fingerprint

T = np.linspace(0.2, 6.0, 12)
NAMES = ["a", "k"]
TRUE = np.array([2.0, 0.7])
THETA = TRUE * np.array([1.05, 0.95])
COLUMNS = ["time", "p1", "p2"]
C2_SCALAR = 0.3                                    # sigma of p2 is 0.3 * s


@pytest.fixture(autouse=True)
def _default_sigma_mode(monkeypatch):
    monkeypatch.delenv("PYANTIGEN_SIGMA_FLOOR", raising=False)


# --- a two-observable problem whose observables share one noise parameter ---------------------------------------------

def table(theta, t):
    """p1 = a e^{-kt}, p2 = 0.3 a e^{-kt}, and their derivatives in (a, k)."""
    a, k = theta
    e = np.exp(-k * t)
    data = np.stack([t, a * e, 0.3 * a * e], axis=1)
    D = np.zeros((len(t), 3, 2))
    D[:, 1, :] = np.stack([e, -a * t * e], axis=-1)
    D[:, 2, :] = 0.3 * D[:, 1, :]
    return SimTable(COLUMNS, data), D


def frame(seed=7):
    rng = np.random.default_rng(seed)
    tab = table(TRUE, T)[0].data
    return pd.DataFrame({"time": T,
                         "y1": tab[:, 1] + 0.08 * rng.standard_normal(len(T)),
                         "y2": tab[:, 2] + 0.03 * rng.standard_normal(len(T)),
                         "c2": np.linspace(0.2, 0.9, len(T))})


def clamped_obs(lower, upper, factor="scalar"):
    o1 = {"observed_variable": "p1", "data_column": "y1", "time_column": "time", "sigma_pool": "sd",
          "sigma_bounds": [lower, upper]}
    o2 = {"observed_variable": "p2", "data_column": "y2", "time_column": "time", "sigma_pool": "sd",
          "sigma_bounds": [lower, upper]}
    if factor == "scalar":
        o2["sigma_factor"] = C2_SCALAR
    elif factor == "column":
        o2["sigma_factor_column"] = "c2"
    return [o1, o2]


def setup(obs):
    replicates = {"s": {"Label": "s"}}
    groups = {"g": {"loss_elements": [{"simulation": "s", "loss_config": {"observables": obs}}]}}
    df = frame()

    def items(theta):
        tab, D = table(theta, T)
        return {"s": {"results": tab, "data": df, "replicate": replicates["s"]}}, {"s": D}
    return groups, replicates, items, df


def blocks_at(obs, theta=THETA):
    groups, replicates, items, df = setup(obs)
    it, _ = items(theta)
    return O.collect_loss_blocks(it, groups, replicates, NAMES, np.asarray(theta), dict(zip(NAMES, theta))), df


def row_residuals_and_factors(theta, df, factor):
    tab = table(theta, T)[0].data
    r = np.concatenate([df["y1"].to_numpy() - tab[:, 1], df["y2"].to_numpy() - tab[:, 2]])
    if factor == "scalar":
        c2 = np.full(len(T), C2_SCALAR)
    elif factor == "column":
        c2 = df["c2"].to_numpy()
    else:
        c2 = np.ones(len(T))
    return r, np.concatenate([np.ones(len(T)), c2])


def explicit_nll(r, c, s):
    """-log L of the rows, sigma_i = c_i * s, written out with scipy (the 1/2 ln 2 pi included)."""
    return float(-np.sum(stats.norm.logpdf(r, loc=0.0, scale=c * s)))


def free_sigma_hat(theta, df, factor):
    r, c = row_residuals_and_factors(theta, df, factor)
    return float(np.sqrt(np.mean((r / c) ** 2)))


# --- 1. clamped(0, inf) against the profiled term ---------------------------------------------------------------------

@pytest.mark.parametrize("sse", [3.7, 1e-3, 1e-31 * 17, 0.0])
def test_clamped_without_bounds_is_the_profiled_term_plus_n_over_2_and_equal_with_the_constants(sse):
    n = 17.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value, d, s, state = O.clamped_sigma_term(sse, n, 0.0, None)
    p_value, p_d, p_s = O.profiled_sigma_term(sse, n)
    assert value == p_value + 0.5 * n                         # to the last bit: the same expression and floor, + n/2
    assert (d, s) == (p_d, p_s)
    assert state == "clamped_free"
    on_plateau = not sse / n > O._SIGMA2_FLOOR
    assert any("floor" in str(w.message) for w in caught) == on_plateau      # SSE = 0, lower bound 0: warned
    clamped, profiled = {"b": [sse, n, None, O.SigmaBounds(0.0, np.inf)]}, {"b": [sse, n, None, None]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert O.concentrated_nll(clamped) == O.concentrated_nll(profiled) + 0.5 * n            # include_constant=False
        assert O.concentrated_nll(clamped, include_constant=True) == pytest.approx(           # include_constant=True
            O.concentrated_nll(profiled, include_constant=True), rel=1e-15, abs=1e-12)
        assert O.concentrated_nll_dsse(clamped) == O.concentrated_nll_dsse(profiled)


def test_the_profiled_term_is_the_original_value():
    n, sse = 17.0, 3.7
    assert O.profiled_sigma_term(sse, n)[0] == 0.5 * n * np.log(sse / n)
    assert O.concentrated_nll({"b": [sse, n, None, None]}) == 0.5 * n * np.log(sse / n)
    assert O.concentrated_nll({"b": [sse, n, None, None]}, include_constant=True) == (
        0.5 * n * np.log(sse / n) + 0.5 * n * (1.0 + np.log(2.0 * np.pi)))


def test_with_the_constants_profiled_and_clamped_are_the_gaussian_minus_log_l_at_sigma_hat():
    rng = np.random.default_rng(3)
    r = 0.2 * rng.standard_normal(40)
    sse, n = float(r @ r), float(r.size)
    s_hat = np.sqrt(sse / n)
    full = explicit_nll(r, np.ones_like(r), s_hat)            # scipy, 1/2 ln 2 pi included: the PEtab / AMICI value
    assert O.profiled_sigma_term(sse, n)[0] == pytest.approx(full - 0.5 * n * np.log(2 * np.pi) - 0.5 * n, rel=1e-13)
    assert O.clamped_sigma_term(sse, n, 0.0, None)[0] == pytest.approx(full - 0.5 * n * np.log(2 * np.pi), rel=1e-13)
    for floor in (None, O.SigmaBounds(0.0, np.inf)):
        assert O.concentrated_nll({"b": [sse, n, None, floor]}, include_constant=True) == pytest.approx(full, rel=1e-13)


# --- 2. continuity at the bounds, and the SSE derivative --------------------------------------------------------------

@pytest.mark.parametrize("bound", ["lower", "upper"])
def test_value_and_derivative_are_continuous_at_a_bound(bound):
    n, lo, hi = 20.0, 0.3, 0.8
    s_b = lo if bound == "lower" else hi
    s_at = n * s_b ** 2                                           # sigma_hat on the bound
    eps = 1e-7 * s_at
    below = O.clamped_sigma_term(s_at - eps, n, lo, hi)
    at = O.clamped_sigma_term(s_at, n, lo, hi)
    above = O.clamped_sigma_term(s_at + eps, n, lo, hi)
    assert {below[3], above[3]} == ({"clamped_lower", "clamped_free"} if bound == "lower"
                                    else {"clamped_free", "clamped_upper"})
    slope = 1.0 / (2.0 * s_b ** 2)
    for side in (below, at, above):                               # dvalue/dSSE from either side
        assert side[1] == pytest.approx(slope, rel=1e-6)
    assert (at[0] - below[0]) / eps == pytest.approx(slope, rel=1e-6)   # the value moves by slope * eps, no jump
    assert (above[0] - at[0]) / eps == pytest.approx(slope, rel=1e-6)
    # the two expressions (free and at a bound) agree on the bound itself
    assert n * np.log(s_b) + s_at / (2 * s_b ** 2) == pytest.approx(0.5 * n * np.log(s_at / n) + 0.5 * n, rel=1e-14)


@pytest.mark.parametrize("s_hat,state", [(0.1, "clamped_lower"), (0.5, "clamped_free"), (2.0, "clamped_upper")])
def test_the_sse_derivative_matches_finite_differences(s_hat, state):
    n, lo, hi = 25.0, 0.3, 0.8
    sse = n * s_hat ** 2
    value, d, s, st = O.clamped_sigma_term(sse, n, lo, hi, log_c_sum=1.7)
    assert st == state
    h = 1e-6 * sse
    fd = (O.clamped_sigma_term(sse + h, n, lo, hi, 1.7)[0] - O.clamped_sigma_term(sse - h, n, lo, hi, 1.7)[0]) / (2 * h)
    assert d == pytest.approx(fd, rel=1e-7)
    assert d == pytest.approx(1.0 / (2.0 * s ** 2), rel=1e-14)


@pytest.mark.parametrize("factor", ["none", "scalar", "column"])
@pytest.mark.parametrize("regime", ["clamped_lower", "clamped_free", "clamped_upper"])
def test_the_theta_gradient_matches_finite_differences(regime, factor):
    _, df = blocks_at(clamped_obs(0.0, None, factor))
    s_hat = free_sigma_hat(THETA, df, factor)
    lo, hi = {"clamped_lower": (2 * s_hat, 10 * s_hat), "clamped_free": (s_hat / 3, 3 * s_hat),
              "clamped_upper": (s_hat / 10, s_hat / 2)}[regime]
    groups, replicates, items, _ = setup(clamped_obs(lo, hi, factor))
    loss = LossGradient(groups, replicates, NAMES)
    it, dirs = items(THETA)
    f, g = loss.gradient(it, dirs, THETA)
    assert f == pytest.approx(loss.value(it, THETA), rel=1e-14)
    states = O.block_sigma_states(O.collect_loss_blocks(it, groups, replicates, NAMES, THETA, dict(zip(NAMES, THETA))))
    assert list(states.values()) == [regime]
    ref = np.zeros(2)
    for k in range(2):
        h = 1e-6 * THETA[k]
        up, dn = THETA.copy(), THETA.copy()
        up[k] += h
        dn[k] -= h
        ref[k] = (loss.value(items(up)[0], up) - loss.value(items(dn)[0], dn)) / (2 * h)
    np.testing.assert_allclose(g, ref, rtol=1e-6)


# --- 3. sigma = c_i * s: sigma_hat, the sum of ln c_i, the full -log L ------------------------------------------------

@pytest.mark.parametrize("factor", ["none", "scalar", "column"])
@pytest.mark.parametrize("regime", ["clamped_lower", "clamped_free", "clamped_upper"])
def test_the_nll_is_the_gaussian_minus_log_l_at_the_bounded_optimum(regime, factor):
    _, df = blocks_at(clamped_obs(0.0, None, factor))
    r, c = row_residuals_and_factors(THETA, df, factor)
    s_hat = float(np.sqrt(np.mean((r / c) ** 2)))
    lo, hi = {"clamped_lower": (2 * s_hat, 10 * s_hat), "clamped_free": (s_hat / 3, 3 * s_hat),
              "clamped_upper": (s_hat / 10, s_hat / 2)}[regime]
    blocks, _ = blocks_at(clamped_obs(lo, hi, factor))
    ((key, v),) = blocks.items()
    sse, n, ks, sb = O._unpack_block(v)
    assert n == 2 * len(T)                                         # rows, not sum(1 / c_i^2)
    assert isinstance(sb, O.SigmaBounds) and len(v) == 4          # the per-point test (len >= 5) is untouched
    assert sse == pytest.approx(float(np.sum((r / c) ** 2)), rel=1e-13)
    assert sb.log_c == pytest.approx(float(np.sum(np.log(c))), rel=1e-13, abs=1e-15)
    s_star = O.block_sigmas(blocks)[key]
    assert s_star == pytest.approx(float(np.clip(s_hat, lo, hi)), rel=1e-13)
    nll_proper = O.concentrated_nll(blocks, include_constant=True)
    assert nll_proper == pytest.approx(explicit_nll(r, c, s_star), rel=1e-13)
    # and s* is the bounded minimiser of that -log L, found without the closed form: nothing on a dense grid over
    # [L, U] (both ends included) is lower, and scipy's bounded search ends next to it (it stops short of a bound by its
    # tolerance, so its value is a little higher there, never lower)
    grid = np.geomspace(lo, hi, 4001)
    on_grid = np.array([explicit_nll(r, c, s) for s in grid])
    assert nll_proper <= on_grid.min() + 1e-13 * abs(nll_proper)
    res = optimize.minimize_scalar(lambda s: explicit_nll(r, c, s), bounds=(lo, hi), method="bounded",
                                   options={"xatol": 1e-12 * hi})
    assert s_star == pytest.approx(res.x, rel=1e-6)
    assert nll_proper <= res.fun + 1e-13 * abs(nll_proper)
    assert O.concentrated_nll(blocks) == pytest.approx(nll_proper - 0.5 * n * np.log(2 * np.pi), rel=1e-13)


# --- 4. include_constant, k, AIC / BIC ---------------------------------------------------------------------------------

def _rows_block(blocks, key, r, **kw):
    O._record_block(blocks, key, "obs", r, np.ones_like(r), count_weights=np.ones_like(r), **kw)


def test_k_counts_a_clamped_sigma_at_a_bound_and_aic_bic_use_the_full_nll():
    rng = np.random.default_rng(11)
    rows = {name: 0.2 * rng.standard_normal(30) for name in
            ("lower", "upper", "free", "fixed", "cap_binding", "declared", "profiled")}
    s = {name: float(np.sqrt(np.mean(r ** 2))) for name, r in rows.items()}
    blocks = {}
    _rows_block(blocks, "lower", rows["lower"], sigma_bounds=(2 * s["lower"], 5 * s["lower"]))
    _rows_block(blocks, "upper", rows["upper"], sigma_bounds=(0.1 * s["upper"], 0.5 * s["upper"]))
    _rows_block(blocks, "free", rows["free"], sigma_bounds=(0.5 * s["free"], 2 * s["free"]))
    _rows_block(blocks, "fixed", rows["fixed"], sigma_bounds=(0.25, 0.25))
    _rows_block(blocks, "cap_binding", rows["cap_binding"], sigma_floor=0.5 * s["cap_binding"])
    _rows_block(blocks, "declared", rows["declared"], known_sigma=0.3)
    _rows_block(blocks, "profiled", rows["profiled"])
    states = {k[0]: v for k, v in O.block_sigma_states(blocks).items()}
    assert states == {"lower": "clamped_lower", "upper": "clamped_upper", "free": "clamped_free",
                      "fixed": "clamped_fixed", "cap_binding": "floored_binding", "declared": "declared",
                      "profiled": "estimated"}
    k = O.effective_k(["p1", "p2"], blocks)
    assert k == 2 + 4 + 1                    # four clamped sigmas (at a bound too) + the profiled one; cap and declared 0
    assert {kk[0] for kk in O.zero_cost_sigma_blocks(blocks)} == {"cap_binding", "declared"}
    sig = {kk[0]: v for kk, v in O.block_sigmas(blocks).items()}
    full = sum(explicit_nll(r, np.ones_like(r), sig[name]) for name, r in rows.items())
    nll_proper = O.concentrated_nll(blocks, include_constant=True)
    assert nll_proper == pytest.approx(full, rel=1e-13)     # no n/2 counted twice, none missing
    n_total = O.total_points(blocks)
    # the fit records aic = 2 k + 2 nll_proper and bic = k ln N + 2 nll_proper (Optimize, stats of a fit)
    assert 2 * k + 2 * nll_proper == pytest.approx(2 * 7 + 2 * full, rel=1e-13)
    assert k * np.log(n_total) + 2 * nll_proper == pytest.approx(7 * np.log(210) + 2 * full, rel=1e-13)


def test_include_constant_adds_n_over_2_only_to_profiled_blocks():
    blocks = {("e", "o"): [2.3, 18.0, None, None], ("c", "o"): [0.9, 11.0, None, 0.1], ("d", "o"): [1.2, 9.0, 0.4, None],
              ("b", "o"): [0.8, 7.0, None, O.SigmaBounds(0.05, 2.0)]}
    added = O.concentrated_nll(blocks, include_constant=True) - O.concentrated_nll(blocks)
    # 1/2 ln 2 pi for every row (45), and n/2 for the profiled block only (18): not for the cap, declared or clamped ones
    assert added == pytest.approx(0.5 * 45.0 * np.log(2 * np.pi) + 18.0 / 2, rel=1e-14)


# --- 5. what must not change: fixed mode, caps, declared and per-point blocks ------------------------------------------

def test_cap_and_declared_blocks_keep_their_formulas_exactly():
    sse, n = 0.7, 14.0
    s_hat = np.sqrt(max(sse / n, O._SIGMA2_FLOOR))
    for floor in (0.5 * s_hat, 2.0 * s_hat):
        fl = max(float(floor), 1e-300)
        su = min(s_hat, fl)
        assert O.concentrated_nll({"b": [sse, n, None, floor]}) == n * np.log(su) + sse / (2.0 * su * su)
    assert O.effective_k([], {"b": [sse, n, None, 0.5 * s_hat]}) == 0              # a binding cap still costs 0
    assert O.effective_k([], {"b": [sse, n, None, 2.0 * s_hat]}) == 1
    ks = 0.37
    assert O.concentrated_nll({"b": [sse, n, ks, None]}) == n * np.log(ks) + sse / (2.0 * ks * ks) + 0.0
    assert O.concentrated_nll({"b": [sse, n, 1.0, None, 4.2]}) == n * np.log(1.0) + sse / 2.0 + 4.2


def test_fixed_mode_freezes_caps_and_leaves_clamped_blocks_concentrated(monkeypatch):
    monkeypatch.setenv("PYANTIGEN_SIGMA_FLOOR", "fixed")
    assert O._freeze_floor(None, 0.2, None) == (0.2, None)                  # a cap becomes a declared sigma, as before
    blocks, df = blocks_at(clamped_obs(0.0, None, "scalar"))
    ((key, v),) = blocks.items()
    assert isinstance(v[3], O.SigmaBounds) and v[2] is None
    assert O.block_sigma_states(blocks)[key] == "clamped_free"
    monkeypatch.delenv("PYANTIGEN_SIGMA_FLOOR")
    blocks_cap, _ = blocks_at(clamped_obs(0.0, None, "scalar"))
    assert O.concentrated_nll(blocks_cap) == O.concentrated_nll(blocks)     # the mode does not touch clamped blocks


# --- 6. edge cases and refusals ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("lo,hi", [(-1.0, 1.0), (2.0, 1.0), (0.0, 0.0), (np.nan, 1.0), (0.0, np.nan), (np.inf, np.inf)])
def test_bad_bounds_are_refused(lo, hi):
    with pytest.raises(ValueError):
        O.make_sigma_bounds(lo, hi)
    with pytest.raises(ValueError):
        O.clamped_sigma_term(1.0, 5.0, lo, hi)


def test_none_bounds_are_zero_and_infinity():
    assert O.make_sigma_bounds(None, None) == O.SigmaBounds(0.0, np.inf, 0.0)
    assert O.clamped_sigma_term(2.0, 8.0, None, None) == O.clamped_sigma_term(2.0, 8.0, 0.0, np.inf)


def test_equal_bounds_fix_sigma_and_still_cost_one():
    sse, n, s = 1.3, 12.0, 0.25
    value, d, sigma, state = O.clamped_sigma_term(sse, n, s, s, log_c_sum=0.4)
    assert (sigma, state) == (s, "clamped_fixed")
    assert value == n * np.log(s) + sse / (2.0 * s * s) + 0.4
    assert d == 1.0 / (2.0 * s * s)
    assert O.effective_k([], {"b": [sse, n, None, O.SigmaBounds(s, s)]}) == 1


def test_no_rows_and_zero_sse_warn():
    with pytest.raises(ValueError):
        O.clamped_sigma_term(1.0, 0.0, 0.1, 1.0)
    with pytest.warns(RuntimeWarning, match="no scored rows"):
        assert O.concentrated_nll({("b", "o"): [0.0, 0.0, None, O.SigmaBounds(0.1, 1.0)]}) == 0.0
    assert O.effective_k([], {("b", "o"): [0.0, 0.0, None, O.SigmaBounds(0.1, 1.0)]}) == 0
    with pytest.warns(RuntimeWarning, match="floor"):
        O.clamped_sigma_term(0.0, 6.0, 0.0, 1.0)
    with warnings.catch_warnings():                       # a positive lower bound holds sigma: no warning, finite value
        warnings.simplefilter("error")
        value, d, s, state = O.clamped_sigma_term(0.0, 6.0, 0.05, 1.0)
    assert (s, state) == (0.05, "clamped_lower") and value == 6.0 * np.log(0.05)


def test_pools_must_agree_on_the_rule_and_the_bounds():
    blocks = {}
    O._record_block(blocks, "s", "sd", [0.1, -0.2], [1.0, 1.0], sigma_bounds=(0.01, 1.0))
    with pytest.raises(ValueError, match="different sigma_bounds"):
        O._record_block(blocks, "s", "sd", [0.3], [1.0], sigma_bounds=(0.02, 1.0))
    with pytest.raises(ValueError, match="estimated within bounds"):
        O._record_block(blocks, "s", "sd", [0.3], [1.0])
    with pytest.raises(ValueError):
        O._record_block({}, "s", "sd", [0.3], [1.0], sigma_bounds=(0.01, 1.0), known_sigma=0.2)
    O._record_block(blocks, "s", "sd", [0.3], [4.0], count_weights=[1.0], sigma_bounds=(0.01, 1.0), log_c=np.log(0.5))
    assert blocks[("s", "sd")][3].log_c == pytest.approx(np.log(0.5))
    assert blocks[("s", "sd")][1] == 3.0


def test_loss_config_refusals():
    df = frame()
    valid = np.ones(len(T), bool)
    w = np.ones(len(T))
    base = {"observed_variable": "p1", "data_column": "y1", "time_column": "time"}
    with pytest.raises(ValueError, match="need sigma_bounds"):
        O._clamp_for({**base, "sigma_factor": 2.0}, df, valid, w, w, None, None)
    with pytest.raises(ValueError, match="cannot be combined"):
        O._clamp_for({**base, "sigma_bounds": [0, 1]}, df, valid, w, w, 1.0, None)   # with a noise_column / noise_variable
    with pytest.raises(ValueError, match="cannot be combined"):
        O._clamp_for({**base, "sigma_bounds": [0, 1], "sigma_floor_from_data": True}, df, valid, w, w, None, None)
    with pytest.raises(ValueError, match="not both"):
        O._clamp_for({**base, "sigma_bounds": [0, 1], "sigma_factor": 2.0, "sigma_factor_column": "c2"}, df, valid, w, w,
                     None, None)
    with pytest.raises(ValueError, match="positive finite"):
        O._clamp_for({**base, "sigma_bounds": [0, 1], "sigma_factor": -2.0}, df, valid, w, w, None, None)
    with pytest.raises(ValueError, match="\\[lower, upper\\]"):
        O._clamp_for({**base, "sigma_bounds": 0.5}, df, valid, w, w, None, None)


def test_the_residual_form_refuses_clamped_blocks_by_name():
    groups, replicates, items, _ = setup(clamped_obs(0.0, None, "scalar"))
    loss = LossGradient(groups, replicates, NAMES)
    with pytest.raises(AnalyticGradientError) as err:
        loss.residual_vector(items(THETA)[0], THETA)
    assert "clamped" in str(err.value) and "PYANTIGEN_SIGMA_FLOOR" not in str(err.value)
    assert O._clamped_observables(groups, replicates) == [("s", "p1"), ("s", "p2")]


def _groups_with(obs, callable_config=False):
    cfg = {"observables": obs}
    return {"g": {"loss_elements": [{"simulation": "s", "loss_config": (lambda rep: cfg) if callable_config else cfg}]}}


def test_the_sigma_bounds_fingerprint_is_none_without_bounds_and_follows_bounds_and_factors():
    replicates = {"s": {"Label": "s"}}
    plain = [{"observed_variable": "p1", "data_column": "y1", "time_column": "time", "sigma_pool": "sd"}]
    assert O.sigma_bounds_fingerprint(_groups_with(plain), replicates) is None
    assert O.sigma_bounds_fingerprint(_groups_with(plain, callable_config=True), replicates) is None
    h = {name: O.sigma_bounds_fingerprint(_groups_with(obs, callable_config=True), replicates) for name, obs in {
        "scalar": clamped_obs(0.01, 1.0, "scalar"),
        "column": clamped_obs(0.01, 1.0, "column"),
        "none": clamped_obs(0.01, 1.0, "none"),
        "other_lower": clamped_obs(0.02, 1.0, "scalar"),
        "other_upper": clamped_obs(0.01, None, "scalar"),
    }.items()}
    assert all(isinstance(v, str) for v in h.values()) and len(set(h.values())) == len(h)     # every setting its own hash
    assert h["scalar"] == O.sigma_bounds_fingerprint(_groups_with(clamped_obs(0.01, 1.0, "scalar")), replicates)
    other_c = clamped_obs(0.01, 1.0, "scalar")
    other_c[1]["sigma_factor"] = 0.4
    assert O.sigma_bounds_fingerprint(_groups_with(other_c), replicates) != h["scalar"]


def test_the_fit_and_profile_fingerprints_change_only_when_sigma_bounds_are_set():
    fit_args = (["a"], [1.0], [[0.1, 10.0]], ["log10"], {"g": {}}, "model", "L-BFGS-B", {})
    spec_args = (["a"], [1.0], {"g": {}}, ["log10"], "model")
    base = fit_fingerprint(*fit_args), spec_fingerprint(*spec_args)
    # no bounds: the hashes are the ones a caller without the argument gets, so cached fits and profiles stay valid
    assert (fit_fingerprint(*fit_args, sigma_bounds_hash=None), spec_fingerprint(*spec_args, sigma_bounds_hash=None)) == base
    replicates = {"s": {"Label": "s"}}
    h1 = O.sigma_bounds_fingerprint(_groups_with(clamped_obs(0.01, 1.0)), replicates)
    h2 = O.sigma_bounds_fingerprint(_groups_with(clamped_obs(0.02, 1.0)), replicates)
    one = fit_fingerprint(*fit_args, sigma_bounds_hash=h1), spec_fingerprint(*spec_args, sigma_bounds_hash=h1)
    two = fit_fingerprint(*fit_args, sigma_bounds_hash=h2), spec_fingerprint(*spec_args, sigma_bounds_hash=h2)
    assert len({base[0][1], one[0][1], two[0][1]}) == 3 and len({base[1][1], one[1][1], two[1][1]}) == 3
    assert base[0][0] == one[0][0] == two[0][0] and base[1][0] == one[1][0] == two[1][0]       # model hashes unchanged
