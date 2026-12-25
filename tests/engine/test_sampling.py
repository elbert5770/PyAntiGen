"""The sampler against densities whose answer is known: no model, so these run in seconds."""
import json
import math
import os

import numpy as np
import pytest

from pyantigen.engine import Sampling as S


def gaussian(mu, cov):
    """``evaluate`` of ``exp(-f)`` with f the negative log density of N(mu, cov), and the first coordinate recorded as a target."""
    mu, P = np.asarray(mu, float), np.linalg.inv(np.asarray(cov, float))

    def evaluate(x):
        d = np.asarray(x, float) - mu
        return 0.5 * float(d @ P @ d), {"first": float(x[0])}
    return evaluate


def run(tmp_path, evaluate, chains=4, steps=1500, d=2, L=None, burn=300, seed=7, lb=None, ub=None, x0=None, log_prior=None):
    files = []
    for c in range(chains):
        p = str(tmp_path / f"chain_{c}.jsonl")
        S.run_chain(evaluate, p, c, (np.zeros(d) if x0 is None else x0[c]), (np.eye(d) if L is None else L),
                    (np.full(d, -50.0) if lb is None else lb), (np.full(d, 50.0) if ub is None else ub),
                    steps, burn=burn, seed=seed, report_every=0, log_prior=log_prior)
        files.append(p)
    return files


# ---------------------------------------------------------------------------------------------- the kernel is right
def test_the_chain_recovers_the_mean_and_covariance_of_a_known_gaussian(tmp_path):
    mu, cov = np.array([1.5, -0.5]), np.array([[1.0, 0.6], [0.6, 0.8]])
    files = run(tmp_path, gaussian(mu, cov), chains=4, steps=4000, L=np.linalg.cholesky(cov))
    X, G, n = S.draws(files, burn=300)
    flat = X.reshape(-1, 2)
    assert np.allclose(flat.mean(axis=0), mu, atol=0.1)
    assert np.allclose(np.cov(flat.T), cov, atol=0.15)
    assert np.allclose(G["first"].reshape(-1), flat[:, 0])             # the recorded target follows the state, rejected steps included
    assert n == 4000


def test_the_adapted_step_moves_acceptance_toward_the_target(tmp_path):
    """A proposal ten times too wide is accepted far too rarely; the adaptation shrinks it, and the acceptance after the burn-in is near 0.234."""
    files = run(tmp_path, gaussian([0, 0], np.eye(2)), chains=2, steps=3000, L=10 * np.eye(2), burn=1000)
    first = S.read_chain(files[0])
    assert math.exp(float(first[0]["log_s"])) > math.exp(float(first[-1]["log_s"])) * 3
    assert 0.15 < S.summarize(files, ["a", "b"], burn=1000)["acceptance_after_burn"] < 0.35


def test_a_proposal_outside_the_bounds_is_rejected_without_being_evaluated(tmp_path):
    seen = []

    def evaluate(x):
        seen.append(np.array(x, float))
        return gaussian([0, 0], np.eye(2))(x)

    files = run(tmp_path, evaluate, chains=1, steps=400, lb=np.array([-0.25, -50.0]), ub=np.array([0.25, 50.0]), burn=100)
    X, _G, _n = S.draws(files, burn=100)
    assert np.all(np.abs(X[:, :, 0]) <= 0.25)                          # the state never leaves the bounds
    assert np.all(np.abs(np.array(seen)[:, 0]) <= 0.25)                # and nothing outside them was ever evaluated
    assert any(r["outcome"] == "outside" for r in S.read_chain(files[0]))


def test_an_evaluation_that_fails_is_a_rejected_step(tmp_path):
    inner = gaussian([0, 0], np.eye(2))
    files = run(tmp_path, lambda x: None if x[0] > 0 else inner(x), chains=1, steps=300, burn=100)
    recs = S.read_chain(files[0])
    assert any(r["outcome"] == "failed" for r in recs)
    assert all(not r["accepted"] for r in recs if r["outcome"] == "failed")
    X, _G, _n = S.draws(files, burn=100)
    assert np.all(X[:, :, 0] <= 0)


def test_a_step_whose_f_is_not_finite_is_rejected(tmp_path):
    inner = gaussian([0, 0], np.eye(2))
    files = run(tmp_path, lambda x: (math.inf, {"first": float(x[0])}) if x[0] > 0 else inner(x), chains=1, steps=200, burn=50)
    assert all(not r["accepted"] for r in S.read_chain(files[0]) if r["outcome"] == "failed")


# ---------------------------------------------------------------------------------------------- resumable, and identical when resumed
def test_a_chain_resumed_or_extended_continues_the_same_sequence(tmp_path):
    ev = gaussian([0.5, 0.5], np.eye(2))
    whole = run(tmp_path / "whole", ev, chains=1, steps=300, burn=100)
    part = tmp_path / "part"
    S.run_chain(ev, str(part / "chain_0.jsonl"), 0, np.zeros(2), np.eye(2), np.full(2, -50.0), np.full(2, 50.0), 120, burn=100, seed=7, report_every=0)
    added = S.run_chain(ev, str(part / "chain_0.jsonl"), 0, np.zeros(2), np.eye(2), np.full(2, -50.0), np.full(2, 50.0), 300, burn=100, seed=7, report_every=0)
    assert added == 180
    a, b = S.read_chain(whole[0]), S.read_chain(str(part / "chain_0.jsonl"))
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x["step"] == y["step"] and x["accepted"] == y["accepted"] and x.get("x") == y.get("x")


def test_a_line_cut_by_a_preemption_is_made_again(tmp_path):
    ev = gaussian([0, 0], np.eye(2))
    path = str(tmp_path / "chain_0.jsonl")
    S.run_chain(ev, path, 0, np.zeros(2), np.eye(2), np.full(2, -50.0), np.full(2, 50.0), 60, burn=20, seed=7, report_every=0)
    good = S.read_chain(path)
    with open(path, "a") as fh:
        fh.write('{"step": 60, "accepted": true, "outco')                # the task died mid-write
    S.run_chain(ev, path, 0, np.zeros(2), np.eye(2), np.full(2, -50.0), np.full(2, 50.0), 90, burn=20, seed=7, report_every=0)
    recs = S.read_chain(path)
    assert [r["step"] for r in recs] == list(range(-1, 90))
    assert [r.get("x") for r in recs[:len(good)]] == [r.get("x") for r in good]


def test_the_starting_point_must_be_evaluable(tmp_path):
    with pytest.raises(RuntimeError, match="starting point"):
        S.run_chain(lambda x: None, str(tmp_path / "c.jsonl"), 0, np.zeros(2), np.eye(2), np.full(2, -1.0), np.full(2, 1.0), 10, report_every=0)


def test_a_target_the_draws_never_move_is_listed_rather_than_diagnosed(tmp_path):
    """A quantity normalised to itself at a reference time is the same in every draw: no variance to split between the chains, so no R-hat and no ESS."""
    files = run(tmp_path, lambda x: (gaussian([0, 0], np.eye(2))(x)[0], {"first": float(x[0]), "pinned": 1.0}), chains=2, steps=600, burn=100)
    out = S.summarize(files, ["a", "b"], burn=100)
    assert out["constant"] == ["pinned"]
    assert math.isnan(out["targets"]["pinned"]["rhat"]) and out["targets"]["pinned"]["mean"] == 1.0
    assert math.isfinite(out["rhat_max"])                              # the run is still diagnosed on everything that does move


# ---------------------------------------------------------------------------------------------- the prior's measure
def test_no_measure_of_a_parameter_is_no_prior_term_at_all():
    assert S.measure_log_prior(["log10", "lin"], ["log", None]) is None
    assert S.measure_log_prior(["lin"], ["linear"]) is None            # a parameter the optimizer already holds linearly is flat in itself as it is


def test_a_linear_measure_contributes_the_jacobian_of_the_log10_coordinate():
    lp = S.measure_log_prior(["log10", "log10", "lin"], ["linear", "log", "linear"])
    assert lp([2.0, 7.0, 5.0]) == pytest.approx(math.log(10.0) * 2.0)  # only the first: p(x) = 10**x ln 10 for a prior flat in the parameter
    assert lp([-1.0, 0.0, 0.0]) == pytest.approx(-math.log(10.0))


def test_an_unknown_measure_or_a_wrong_count_is_an_error():
    with pytest.raises(ValueError, match="unknown prior measure"):
        S.measure_log_prior(["log10"], ["jeffreys"])
    with pytest.raises(ValueError, match="for 2 parameter"):
        S.measure_log_prior(["log10", "log10"], ["linear"])


def test_a_flat_likelihood_fills_the_decades_evenly_without_a_measure(tmp_path):
    """The pathology the measure answers: with a likelihood that does not vanish at zero, flat in log10 puts a quarter of the posterior in the bottom decade of the box,
    wherever the box is cut."""
    files = run(tmp_path, lambda x: (0.0, {}), chains=4, steps=4000, d=1, L=np.array([[0.5]]), burn=500, seed=3,
                lb=np.array([-4.0]), ub=np.array([0.0]), x0=np.full((4, 1), -0.5))
    x = S.draws(files, burn=500)[0].reshape(-1)
    assert x.mean() == pytest.approx(-2.0, abs=0.12)                  # uniform on the four decades
    assert np.mean(x < -3.0) == pytest.approx(0.25, abs=0.04)


def test_a_linear_measure_makes_the_same_likelihood_flat_in_the_parameter(tmp_path):
    """The same box and likelihood under the linear measure: the parameter itself is uniform, so the bottom decade holds a thousandth of the posterior and where the box was cut
    stops mattering."""
    lp = S.measure_log_prior(["log10"], ["linear"])
    files = run(tmp_path, lambda x: (0.0, {}), chains=4, steps=4000, d=1, L=np.array([[0.5]]), burn=500, seed=3,
                lb=np.array([-4.0]), ub=np.array([0.0]), x0=np.full((4, 1), -0.5), log_prior=lp)
    v = 10.0 ** S.draws(files, burn=500)[0].reshape(-1)
    assert v.mean() == pytest.approx(0.5, abs=0.04)                   # uniform on (0, 1]
    assert np.percentile(v, 25) == pytest.approx(0.25, abs=0.04)
    assert np.percentile(v, 75) == pytest.approx(0.75, abs=0.04)
    assert np.mean(v < 0.1) == pytest.approx(0.1, abs=0.03)


# ---------------------------------------------------------------------------------------------- proposals and starts
def test_the_fisher_proposal_is_a_square_root_of_the_inverse_information():
    F = np.array([[4.0, 1.0], [1.0, 2.0]])
    L = S.proposal_from_fisher(F)
    assert np.allclose(L @ L.T, np.linalg.inv(F))


def test_a_direction_the_data_do_not_bound_is_floored_rather_than_infinite():
    F = np.diag([1.0, 0.0])                                            # the second direction is flat: F^-1 does not exist
    L = S.proposal_from_fisher(F, floor=1e-8)
    assert np.all(np.isfinite(L)) and (L @ L.T)[1, 1] == pytest.approx(1e8)


def test_the_pooled_proposal_has_the_covariance_of_the_draws():
    rng = np.random.default_rng(3)
    cov = np.array([[2.0, -0.7], [-0.7, 1.0]])
    X = rng.multivariate_normal([0, 0], cov, size=4000)
    L = S.pooled_proposal(X)
    assert np.allclose(L @ L.T, np.cov(X.T), atol=1e-12)


def test_starts_are_inside_the_bounds_and_spread_out():
    L = np.eye(3)
    x = S.starts_from_proposal(np.zeros(3), L, 16, np.full(3, -1.0), np.full(3, 1.0), seed=1, spread=0.3)
    assert x.shape == (16, 3) and np.all(np.abs(x) <= 1.0)
    wide = S.starts_from_proposal(np.zeros(3), L, 16, np.full(3, -50.0), np.full(3, 50.0), seed=1, spread=3.0)
    assert wide.std() > x.std()                                        # spread is what overdisperses them


def test_a_run_that_continues_another_starts_where_its_chains_stopped():
    last, pool = np.arange(6.0).reshape(3, 2), np.arange(100.0, 140.0).reshape(20, 2)
    assert np.array_equal(S.starts_from_draws(last, pool, 3, seed=1), last)
    assert np.array_equal(S.starts_from_draws(last, pool, 2, seed=1), last)       # fewer chains asked for than the run has: its chains are not thrown away
    more = S.starts_from_draws(last, pool, 8, seed=1)
    assert more.shape == (8, 2) and np.array_equal(more[:3], last)
    assert all(any(np.array_equal(row, p) for p in pool) for row in more[3:])     # the rest are draws of the earlier run, so they are spread over its posterior
    assert len({tuple(r) for r in more[3:]}) == 5                                 # without replacement
    assert np.array_equal(more, S.starts_from_draws(last, pool, 8, seed=1))


def test_starts_that_cannot_land_inside_the_bounds_are_an_error():
    with pytest.raises(RuntimeError, match="inside the bounds"):
        S.starts_from_proposal(np.zeros(2), 1e6 * np.eye(2), 4, np.full(2, -1.0), np.full(2, 1.0), seed=1, tries=50)


# ---------------------------------------------------------------------------------------------- diagnostics
def test_rhat_is_near_one_for_chains_of_the_same_target_and_large_when_they_disagree():
    rng = np.random.default_rng(5)
    same = rng.standard_normal((4, 2000))
    assert S.rhat(same) < 1.01
    apart = same + np.array([[0.0], [3.0], [-3.0], [6.0]])             # four chains stuck in four places
    assert S.rhat(apart) > 1.2


def test_rhat_sees_chains_that_differ_in_spread_alone():
    rng = np.random.default_rng(6)
    a = rng.standard_normal((4, 2000)) * np.array([[1.0], [1.0], [1.0], [6.0]])
    assert S.rhat(a) > 1.05


def test_ess_is_near_the_draw_count_when_they_are_independent_and_far_below_it_when_they_are_not():
    rng = np.random.default_rng(8)
    iid = rng.standard_normal((4, 2000))
    assert 0.7 * 8000 < S.ess_bulk(iid) <= 8000 * 1.2 and S.ess_tail(iid) > 1000
    walk = np.cumsum(rng.standard_normal((4, 2000)) * 0.05, axis=1)    # strongly autocorrelated
    assert S.ess_bulk(walk) < S.ess_bulk(iid) / 10


def test_the_summary_reports_the_run_and_every_parameter_and_target(tmp_path):
    files = run(tmp_path, gaussian([1.0, 0.0], np.eye(2)), chains=3, steps=1200, burn=200)
    out = S.summarize(files, ["alpha", "beta"], burn=200)
    assert out["chains"] == 3 and out["steps_per_chain"] == 1200 and out["draws_kept"] == 3 * 1000
    assert set(out["parameters"]) == {"alpha", "beta"} and set(out["targets"]) == {"first"}
    assert out["parameters"]["alpha"]["mean"] == pytest.approx(1.0, abs=0.2)
    assert out["parameters"]["alpha"]["q2.5"] < out["parameters"]["alpha"]["q97.5"]
    assert out["rhat_max"] == max(v["rhat"] for v in list(out["parameters"].values()) + list(out["targets"].values()))
    assert 0 < out["acceptance_after_burn"] < 1 and len(out["scale"]) == 3


def test_the_diagnostics_refuse_chains_that_have_not_passed_the_burn_in(tmp_path):
    files = run(tmp_path, gaussian([0, 0], np.eye(2)), chains=2, steps=100, burn=50)
    with pytest.raises(ValueError, match="burn-in"):
        S.draws(files, burn=500)


def test_every_chain_is_cut_to_the_shortest_so_the_diagnostics_compare_like_with_like(tmp_path):
    ev = gaussian([0, 0], np.eye(2))
    files = run(tmp_path, ev, chains=2, steps=400, burn=100)
    S.run_chain(ev, files[0], 0, np.zeros(2), np.eye(2), np.full(2, -50.0), np.full(2, 50.0), 700, burn=100, seed=7, report_every=0)
    X, _G, n = S.draws(files, burn=100)
    assert n == 400 and X.shape == (2, 300, 2)
