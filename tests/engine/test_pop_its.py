"""Unit tests for pyantigen.engine.Pop_its (SAAM ITS and ITS-EM)."""
import numpy as np
import pytest

from pyantigen.engine.Pop_its import PopConfig, PopParamSpec, run_pop_its


def _make_synthetic_exponential_cohort(seed=42, n_subjects=25, sigma_y=0.05, include_c=True):
    """y_i(t) = A_i * exp(-k_i * t) + eps, where k is well-identified and
    A has real inter-subject variance; plus an optional unidentifiable dummy
    parameter c_i that barely affects y_i(t) to test ITS collapse vs ITS-EM."""
    rng = np.random.default_rng(seed)
    t = np.array([0.0, 1.0, 2.0, 5.0, 10.0, 20.0])
    true_A = rng.normal(1.0, 0.20, size=n_subjects).clip(0.3, 2.5)
    true_k = rng.normal(0.15, 0.03, size=n_subjects).clip(0.05, 0.4)
    true_c = np.full(n_subjects, 2.0)

    nlls = {}
    for i in range(n_subjects):
        y_obs = true_A[i] * np.exp(-true_k[i] * t) + rng.normal(0.0, sigma_y, size=len(t))

        def _make_nll(y=y_obs):
            def nll(theta):
                if include_c:
                    A, k, c = theta
                    pred = A * np.exp(-k * t) + 1e-4 * (c - 2.0)
                else:
                    A, k = theta
                    pred = A * np.exp(-k * t)
                return 0.5 * float(np.sum(((y - pred) / sigma_y) ** 2))
            return nll

        nlls[f"S{i:02d}"] = _make_nll()
    return nlls, true_A, true_k, true_c


def test_saam_its_recovers_population_and_collapses_unidentifiable():
    nlls, true_A, true_k, _ = _make_synthetic_exponential_cohort(seed=7, n_subjects=30)
    specs = [
        PopParamSpec("A", x0=1.0, bounds=(0.1, 5.0)),
        PopParamSpec("k", x0=0.15, bounds=(0.01, 1.0)),
        PopParamSpec("c", x0=2.0, bounds=(0.5, 5.0)),
    ]
    cfg = PopConfig(mode="saam_its", max_iter=30, tol_mean=1e-4, tol_sd=1e-3, verbose=False)
    res = run_pop_its(specs, cfg, subject_nlls=nlls)

    assert res.converged
    assert abs(res.pop_mean["A"] - np.mean(true_A)) < 0.08
    assert abs(res.pop_mean["k"] - np.mean(true_k)) < 0.015
    assert res.pop_sd["A"] == pytest.approx(
        np.std([res.subject_params[s]["A"] for s in res.subject_ids], ddof=1), rel=1e-10
    )
    # Weakly identifiable 'c' should collapse under naive SAAM ITS
    assert "c" in res.collapsed_params
    assert res.pop_sd["c"] < 1e-3

    df = res.to_dataframe()
    assert len(df) == 30
    assert list(df.columns) == ["subject_id", "nll", "A", "k", "c"]
    hdf = res.history_dataframe()
    assert len(hdf) == res.n_iter + 1  # iter 0 (STS) + iterations


def test_its_em_preserves_variance_relative_to_naive_its():
    nlls, true_A, true_k, _ = _make_synthetic_exponential_cohort(seed=11, n_subjects=25, sigma_y=0.08, include_c=False)
    specs = [
        PopParamSpec("A", x0=1.0, bounds=(0.1, 5.0)),
        PopParamSpec("k", x0=0.15, bounds=(0.01, 1.0)),
    ]
    res_its = run_pop_its(
        specs,
        PopConfig(mode="saam_its", max_iter=25, tol_mean=1e-4, tol_sd=1e-3, verbose=False),
        subject_nlls=nlls,
    )
    res_em = run_pop_its(
        specs,
        PopConfig(mode="its_em", max_iter=80, tol_mean=1e-4, tol_sd=1e-3, verbose=False),
        subject_nlls=nlls,
    )
    assert res_its.converged
    assert res_em.converged
    # ITS-EM adds posterior covariance C_i, so population SD >= naive ITS sample SD
    emp_sd_k_em = np.std([res_em.subject_params[s]["k"] for s in res_em.subject_ids], ddof=1)
    assert res_em.pop_sd["k"] > emp_sd_k_em
    assert res_em.subject_covs is not None


def _toy_worker_init(scale):
    return {"scale": scale}


def _toy_worker_eval(state, payload, theta):
    t, y = payload
    pred = state["scale"] * theta[0] * np.exp(-theta[1] * t)
    return 0.5 * float(np.sum(((y - pred) / 0.05) ** 2))


def test_worker_factory_parallel_matches_single_process():
    rng = np.random.default_rng(123)
    t = np.array([0.0, 2.0, 5.0, 10.0])
    payloads = {}
    nlls = {}
    for i in range(10):
        A = rng.normal(1.2, 0.15)
        k = rng.normal(0.2, 0.03)
        y = A * np.exp(-k * t) + rng.normal(0.0, 0.05, size=len(t))
        sid = f"P{i:02d}"
        payloads[sid] = (t, y)
        nlls[sid] = lambda th, _t=t, _y=y: 0.5 * float(np.sum(((_y - th[0] * np.exp(-th[1] * _t)) / 0.05) ** 2))

    specs = [
        PopParamSpec("A", x0=1.0, bounds=(0.2, 4.0)),
        PopParamSpec("k", x0=0.2, bounds=(0.02, 1.0)),
    ]
    r1 = run_pop_its(specs, PopConfig(mode="saam_its", max_iter=15, n_workers=1, verbose=False), subject_nlls=nlls)
    r2 = run_pop_its(
        specs,
        PopConfig(mode="saam_its", max_iter=15, n_workers=2, verbose=False),
        worker_factory=(_toy_worker_init, (1.0,), _toy_worker_eval, payloads),
    )
    for p in ("A", "k"):
        assert r2.pop_mean[p] == pytest.approx(r1.pop_mean[p], rel=1e-6)
        assert r2.pop_sd[p] == pytest.approx(r1.pop_sd[p], rel=1e-6)


def test_fixed_prior_locks_specified_params_while_updating_free_params():
    nlls, true_A, true_k, _ = _make_synthetic_exponential_cohort(seed=19, n_subjects=20, sigma_y=0.06, include_c=False)
    specs = [
        PopParamSpec("A", x0=1.0, bounds=(0.1, 5.0), fixed_prior=(1.05, 0.22)),
        PopParamSpec("k", x0=0.15, bounds=(0.01, 1.0)),
    ]
    res = run_pop_its(
        specs,
        PopConfig(mode="its_em", max_iter=40, tol_mean=1e-4, tol_sd=1e-3, verbose=False),
        subject_nlls=nlls,
    )
    assert res.converged
    # Fixed prior for 'A' stays identically locked while per-subject A_i still varies
    assert res.pop_mean["A"] == pytest.approx(1.05, rel=0.0, abs=1e-12)
    assert res.pop_sd["A"] == pytest.approx(0.22, rel=0.0, abs=1e-12)
    a_vals = [res.subject_params[s]["A"] for s in res.subject_ids]
    assert np.std(a_vals) > 0.05
    # Free parameter 'k' converges near true cohort mean
    assert abs(res.pop_mean["k"] - np.mean(true_k)) < 0.02
    assert res.pop_sd["k"] > 0.01
