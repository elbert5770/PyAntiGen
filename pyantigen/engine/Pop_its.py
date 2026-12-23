"""
Population kinetics via Iterated Two-Stage (ITS) and ITS-EM (Laplace-EM).

Model-agnostic population estimation for PyAntiGen 2.x (Milestone 8: NLME).
Works with any subject-level negative log-likelihood (NLL) callable — whether
backed by RoadRunner, AMICI, or an analytical model — using the standard
NLL convention shared with ``pyantigen.engine.Optimize`` and
``pyantigen.engine.Analytic_gradient``:

    J_i(theta_i) = nll_i(theta_i) + 0.5 * sum_j ((phi_j(theta_i) - mu_j) / sd_j)^2

where ``phi_j(theta) = theta`` for ``prior_kind="normal"`` and ``log(theta)``
for ``prior_kind="lognormal"``.

For SAAM II PopKinetics parity (``ABS_DATAWT=0``, ``BAYSIAN_TERM=1``), pass
each subject's concentrated NLL ``0.5 * sum_b N_{i,b} * ln(SSE_{i,b})`` and
set ``mode="saam_its"`` (diagonal normal prior, unweighted sample mean and
sample SD with ``ddof=1``).

For proper hierarchical variance estimation without artificial collapse on
weakly identifiable parameters, set ``mode="its_em"``, which adds each
subject's inverse MAP Hessian (posterior covariance ``C_i = H_i^{-1}``) in the
M-step: ``Omega^(k) = (1/M) sum_i [(theta_i - mu)(theta_i - mu)^T + C_i]``.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Specifications & results
# ---------------------------------------------------------------------------

@dataclass
class PopParamSpec:
    """One population-distributed parameter.

    If ``fixed_prior`` is provided as ``(mu_phi, sd_phi)`` (in natural space
    for ``prior_kind="normal"``, or log space for ``"lognormal"``), the
    parameter is still estimated per subject in every MAP step, while its
    population prior ``(mu_phi, sd_phi)`` stays locked across all ITS / ITS-EM
    iterations (useful for transferring an external/full-cohort prior onto a
    subset model while freely estimating new parameters' population priors).
    """
    name: str
    x0: float
    bounds: Tuple[float, float]
    prior_kind: str = "normal"  # "normal" | "lognormal"
    fixed_prior: Optional[Tuple[float, float]] = None

    def __post_init__(self):
        if self.prior_kind not in ("normal", "lognormal"):
            raise ValueError(
                f"PopParamSpec {self.name!r}: prior_kind must be 'normal' or 'lognormal', "
                f"got {self.prior_kind!r}"
            )
        lo, hi = float(self.bounds[0]), float(self.bounds[1])
        if not lo < hi:
            raise ValueError(f"PopParamSpec {self.name!r}: invalid bounds ({lo}, {hi})")
        if self.prior_kind == "lognormal" and lo <= 0:
            raise ValueError(f"PopParamSpec {self.name!r}: lognormal prior requires positive lower bound")
        self.bounds = (lo, hi)
        self.x0 = float(self.x0)
        if self.fixed_prior is not None:
            fmu, fsd = float(self.fixed_prior[0]), float(self.fixed_prior[1])
            if not (np.isfinite(fmu) and np.isfinite(fsd) and fsd > 0.0):
                raise ValueError(
                    f"PopParamSpec {self.name!r}: fixed_prior must be (mu, sd) with finite mu and sd > 0, "
                    f"got {self.fixed_prior!r}"
                )
            self.fixed_prior = (fmu, fsd)


@dataclass
class PopConfig:
    """Configuration for Iterated Two-Stage (ITS / ITS-EM) population fitting."""
    mode: str = "saam_its"                 # "saam_its" | "its_em"
    max_iter: int = 40
    tol_mean: float = 1e-4                 # max relative change in population mean
    tol_sd: float = 1e-3                   # max relative change in non-collapsed SD
    sd_floor: float = 1e-6                 # numerical guard for (theta - mu) / sd
    sd_collapse_cv: float = 2e-4           # CV below which a parameter is flagged as collapsed
    init_method: str = "sts"               # "sts" (unpenalized MLE stage 0) | "prior"
    sts_sd_multiplier: float = 1.0         # optional inflation of initial STS SDs
    optimizer: str = "L-BFGS-B"
    optimizer_options: Dict[str, Any] = field(
        default_factory=lambda: {"eps": 1e-5, "ftol": 1e-11, "gtol": 1e-6}
    )
    hessian_eps: float = 1e-3              # central-diff step in scaled u-coords for its_em (above ODE tol)
    n_workers: int = 1
    verbose: bool = True

    def __post_init__(self):
        if self.mode not in ("saam_its", "its_em"):
            raise ValueError(f"PopConfig: mode must be 'saam_its' or 'its_em', got {self.mode!r}")
        if self.init_method not in ("sts", "prior"):
            raise ValueError(f"PopConfig: init_method must be 'sts' or 'prior', got {self.init_method!r}")
        if self.max_iter < 1:
            raise ValueError("PopConfig: max_iter must be >= 1")
        if self.n_workers < 1:
            raise ValueError("PopConfig: n_workers must be >= 1")


@dataclass
class PopIteration:
    """Summary of one ITS / ITS-EM iteration."""
    iteration: int
    pop_mean: Dict[str, float]
    pop_sd: Dict[str, float]
    max_rel_dmean: float
    max_rel_dsd: float
    collapsed_params: List[str]
    total_nll: float
    elapsed_s: float


@dataclass
class PopResult:
    """Full output of a PopKinetics ITS / ITS-EM run."""
    mode: str
    param_names: List[str]
    subject_ids: List[str]
    converged: bool
    n_iter: int
    pop_mean: Dict[str, float]
    pop_sd: Dict[str, float]
    pop_cov: np.ndarray
    subject_params: Dict[str, Dict[str, float]]
    subject_nll: Dict[str, float]
    subject_covs: Optional[Dict[str, np.ndarray]]
    collapsed_params: List[str]
    history: List[PopIteration]

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for sid in self.subject_ids:
            row = {"subject_id": sid, "nll": float(self.subject_nll[sid])}
            for p in self.param_names:
                row[p] = float(self.subject_params[sid][p])
            rows.append(row)
        return pd.DataFrame(rows)

    def history_dataframe(self) -> pd.DataFrame:
        rows = []
        for h in self.history:
            row = {
                "iteration": h.iteration,
                "max_rel_dmean": h.max_rel_dmean,
                "max_rel_dsd": h.max_rel_dsd,
                "total_nll": h.total_nll,
                "elapsed_s": h.elapsed_s,
                "collapsed": ",".join(h.collapsed_params),
            }
            for p in self.param_names:
                row[f"mean_{p}"] = h.pop_mean[p]
                row[f"sd_{p}"] = h.pop_sd[p]
            rows.append(row)
        return pd.DataFrame(rows)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "param_names": list(self.param_names),
            "n_subjects": len(self.subject_ids),
            "converged": bool(self.converged),
            "n_iter": int(self.n_iter),
            "pop_mean": dict(self.pop_mean),
            "pop_sd": dict(self.pop_sd),
            "pop_cov": self.pop_cov.tolist(),
            "collapsed_params": list(self.collapsed_params),
            "history": [
                {
                    "iteration": h.iteration,
                    "pop_mean": dict(h.pop_mean),
                    "pop_sd": dict(h.pop_sd),
                    "max_rel_dmean": float(h.max_rel_dmean),
                    "max_rel_dsd": float(h.max_rel_dsd),
                    "collapsed_params": list(h.collapsed_params),
                    "total_nll": float(h.total_nll),
                    "elapsed_s": float(h.elapsed_s),
                }
                for h in self.history
            ],
            "subjects": {sid: dict(vals) for sid, vals in self.subject_params.items()},
        }

    def save_json(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        return path


# ---------------------------------------------------------------------------
# Coordinate transforms (normal vs lognormal) & single-subject MAP solver
# ---------------------------------------------------------------------------

def _to_phi(theta: np.ndarray, kinds: Sequence[str]) -> np.ndarray:
    out = np.empty_like(theta, dtype=float)
    for j, k in enumerate(kinds):
        out[j] = np.log(theta[j]) if k == "lognormal" else theta[j]
    return out


def _from_phi(phi: np.ndarray, kinds: Sequence[str]) -> np.ndarray:
    out = np.empty_like(phi, dtype=float)
    for j, k in enumerate(kinds):
        out[j] = np.exp(phi[j]) if k == "lognormal" else phi[j]
    return out


def _compute_posterior_cov(obj_u: Callable[[np.ndarray], float],
                           u_hat: np.ndarray,
                           scale_phi: np.ndarray,
                           u_bounds: Sequence[Tuple[float, float]],
                           eps: float) -> np.ndarray:
    """Compute approximate inverse MAP Hessian in phi-space via central differences."""
    P = len(u_hat)
    H = np.zeros((P, P), dtype=float)
    f0 = obj_u(u_hat)
    steps = np.empty(P, dtype=float)
    for i in range(P):
        lo, hi = u_bounds[i]
        room = min(u_hat[i] - lo, hi - u_hat[i])
        steps[i] = min(eps, max(0.25 * room, 1e-7))

    # Diagonal second derivatives
    for i in range(P):
        h = steps[i]
        ei = np.zeros(P)
        ei[i] = h
        fp = obj_u(u_hat + ei)
        fm = obj_u(u_hat - ei)
        H[i, i] = (fp - 2.0 * f0 + fm) / (h * h)

    # Off-diagonal second derivatives
    for i in range(P):
        for j in range(i + 1, P):
            hi_, hj_ = steps[i], steps[j]
            ei = np.zeros(P); ei[i] = hi_
            ej = np.zeros(P); ej[j] = hj_
            fpp = obj_u(u_hat + ei + ej)
            fpm = obj_u(u_hat + ei - ej)
            fmp = obj_u(u_hat - ei + ej)
            fmm = obj_u(u_hat - ei - ej)
            val = (fpp - fpm - fmp + fmm) / (4.0 * hi_ * hj_)
            H[i, j] = val
            H[j, i] = val

    # Regularize to positive definite in u-space (prior itself contributes I_P)
    eigvals, eigvecs = np.linalg.eigh(H)
    eigvals_pd = np.maximum(eigvals, 1.0)  # precision >= prior precision (1.0 in u-space)
    C_u = (eigvecs * (1.0 / eigvals_pd)) @ eigvecs.T
    # Transform covariance from u = (phi - mu)/scale back to phi-space
    D = np.diag(scale_phi)
    return D @ C_u @ D


def _fit_one_subject(
    nll_fn: Callable[[np.ndarray], float],
    theta_init: np.ndarray,
    lb_phi: np.ndarray,
    ub_phi: np.ndarray,
    kinds: Sequence[str],
    prior_mu_phi: Optional[np.ndarray],
    prior_sd_phi: Optional[np.ndarray],
    optimizer: str,
    optimizer_options: Dict[str, Any],
    compute_cov: bool,
    hessian_eps: float,
) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
    """Fit one subject (unpenalized MLE if prior_mu_phi is None, else MAP)."""
    phi_init = _to_phi(theta_init, kinds)
    if prior_mu_phi is None:
        # Scale by span of bounds for Stage-0 unpenalized STS
        center = phi_init
        scale = np.maximum(0.1 * (ub_phi - lb_phi), 1e-6)
    else:
        center = prior_mu_phi
        scale = prior_sd_phi

    u0 = np.clip((phi_init - center) / scale, (lb_phi - center) / scale, (ub_phi - center) / scale)
    u_bounds = [(float((lb_phi[j] - center[j]) / scale[j]), float((ub_phi[j] - center[j]) / scale[j]))
                for j in range(len(kinds))]

    def obj_u(u: np.ndarray) -> float:
        phi = center + u * scale
        theta = _from_phi(phi, kinds)
        val = float(nll_fn(theta))
        if not np.isfinite(val):
            return 1e30
        if prior_mu_phi is not None:
            val += 0.5 * float(np.sum(u * u))
        return val

    res = minimize(obj_u, u0, method=optimizer, bounds=u_bounds, options=dict(optimizer_options))
    u_hat = np.asarray(res.x, dtype=float)
    phi_hat = center + u_hat * scale
    theta_hat = _from_phi(phi_hat, kinds)
    nll_val = float(nll_fn(theta_hat))

    cov_phi = None
    if compute_cov and prior_mu_phi is not None:
        cov_phi = _compute_posterior_cov(obj_u, u_hat, scale, u_bounds, hessian_eps)
    return theta_hat, nll_val, cov_phi


# ---------------------------------------------------------------------------
# Multiprocessing worker state (module-level for Windows spawn pickling)
# ---------------------------------------------------------------------------

_WORKER_STATE: Any = None
_WORKER_EVAL_FN: Optional[Callable] = None


def _pool_init(init_fn: Callable, init_args: tuple, eval_fn: Callable):
    global _WORKER_STATE, _WORKER_EVAL_FN
    _WORKER_STATE = init_fn(*init_args)
    _WORKER_EVAL_FN = eval_fn


def _pool_fit_task(task: tuple):
    (sid, payload, theta_init, lb_phi, ub_phi, kinds,
     prior_mu_phi, prior_sd_phi, optimizer, optimizer_options,
     compute_cov, hessian_eps) = task

    def _nll(theta: np.ndarray) -> float:
        return float(_WORKER_EVAL_FN(_WORKER_STATE, payload, theta))

    theta_hat, nll_val, cov_phi = _fit_one_subject(
        _nll, theta_init, lb_phi, ub_phi, kinds,
        prior_mu_phi, prior_sd_phi, optimizer, optimizer_options,
        compute_cov, hessian_eps,
    )
    return sid, theta_hat, nll_val, cov_phi


# ---------------------------------------------------------------------------
# Public ITS / ITS-EM driver
# ---------------------------------------------------------------------------

def run_pop_its(
    param_specs: Sequence[PopParamSpec],
    config: Optional[PopConfig] = None,
    *,
    subject_nlls: Optional[Dict[str, Callable[[np.ndarray], float]]] = None,
    worker_factory: Optional[Tuple[Callable, tuple, Callable, Dict[str, Any]]] = None,
    init_mean: Optional[Dict[str, float]] = None,
    init_sd: Optional[Dict[str, float]] = None,
) -> PopResult:
    """Run Iterated Two-Stage (ITS or ITS-EM) population kinetics estimation.

    Provide **exactly one** of:
      * ``subject_nlls``: ``{subject_id: callable(theta) -> nll}`` (single-process)
      * ``worker_factory``: ``(worker_init_fn, worker_init_args, subject_eval_fn, subject_payloads)``
        where ``worker_init_fn(*worker_init_args)`` runs once per worker process
        (e.g. compiling a shared RoadRunner model) and
        ``subject_eval_fn(worker_state, payload, theta) -> nll``.

    Parameters
    ----------
    param_specs : sequence of PopParamSpec
        Ordered list of population parameters to estimate.
    config : PopConfig, optional
        Algorithm configuration (defaults to ``PopConfig(mode="saam_its")``).
    init_mean, init_sd : dict[str, float], optional
        Initial population mean and SD (in natural parameter space for
        ``normal``, or in log-space for ``lognormal``). Required when
        ``config.init_method == "prior"``; if omitted with ``"sts"``,
        initialized via Stage-0 unpenalized individual MLEs.
    """
    if (subject_nlls is None) == (worker_factory is None):
        raise ValueError("Provide exactly one of subject_nlls or worker_factory.")

    cfg = config or PopConfig()
    specs = list(param_specs)
    names = [s.name for s in specs]
    kinds = [s.prior_kind for s in specs]
    P = len(specs)

    x0_vec = np.array([s.x0 for s in specs], dtype=float)
    lb_vec = np.array([s.bounds[0] for s in specs], dtype=float)
    ub_vec = np.array([s.bounds[1] for s in specs], dtype=float)
    lb_phi = _to_phi(lb_vec, kinds)
    ub_phi = _to_phi(ub_vec, kinds)
    fixed_mask = np.array([s.fixed_prior is not None for s in specs], dtype=bool)
    fixed_mu = np.array([s.fixed_prior[0] if s.fixed_prior is not None else 0.0 for s in specs], dtype=float)
    fixed_sd = np.array([s.fixed_prior[1] if s.fixed_prior is not None else 1.0 for s in specs], dtype=float)

    if subject_nlls is not None:
        subject_ids = list(subject_nlls.keys())
        use_pool = False
    else:
        init_fn, init_args, eval_fn, payloads = worker_factory
        subject_ids = list(payloads.keys())
        use_pool = cfg.n_workers > 1

    M = len(subject_ids)
    if M < 2:
        raise ValueError(f"Population kinetics requires at least 2 subjects, got {M}")

    pool = None
    local_state = None
    if worker_factory is not None:
        if use_pool:
            pool = ProcessPoolExecutor(
                max_workers=cfg.n_workers,
                initializer=_pool_init,
                initargs=(init_fn, init_args, eval_fn),
            )
        else:
            local_state = init_fn(*init_args)

    def _fit_all(theta_inits: Dict[str, np.ndarray],
                 mu_phi: Optional[np.ndarray],
                 sd_phi: Optional[np.ndarray],
                 compute_cov: bool):
        thetas: Dict[str, np.ndarray] = {}
        nlls: Dict[str, float] = {}
        covs: Dict[str, np.ndarray] = {}
        if use_pool:
            tasks = [
                (sid, payloads[sid], theta_inits[sid], lb_phi, ub_phi, kinds,
                 mu_phi, sd_phi, cfg.optimizer, cfg.optimizer_options,
                 compute_cov, cfg.hessian_eps)
                for sid in subject_ids
            ]
            for sid, th, nv, cv in pool.map(_pool_fit_task, tasks):
                thetas[sid] = th
                nlls[sid] = nv
                if cv is not None:
                    covs[sid] = cv
        else:
            for sid in subject_ids:
                if subject_nlls is not None:
                    fn = subject_nlls[sid]
                else:
                    pl = payloads[sid]
                    fn = lambda th, _pl=pl: float(eval_fn(local_state, _pl, th))
                th, nv, cv = _fit_one_subject(
                    fn, theta_inits[sid], lb_phi, ub_phi, kinds,
                    mu_phi, sd_phi, cfg.optimizer, cfg.optimizer_options,
                    compute_cov, cfg.hessian_eps,
                )
                thetas[sid] = th
                nlls[sid] = nv
                if cv is not None:
                    covs[sid] = cv
        return thetas, nlls, covs

    history: List[PopIteration] = []
    converged = False
    cur_thetas: Dict[str, np.ndarray] = {sid: x0_vec.copy() for sid in subject_ids}
    cur_nlls: Dict[str, float] = {}
    cur_covs: Optional[Dict[str, np.ndarray]] = None

    try:
        # ---- Stage 0: Initialization ----
        if cfg.init_method == "sts":
            t0 = time.time()
            cur_thetas, cur_nlls, _ = _fit_all(cur_thetas, None, None, compute_cov=False)
            phi_mat = np.array([_to_phi(cur_thetas[sid], kinds) for sid in subject_ids])
            mu_phi = np.mean(phi_mat, axis=0)
            sd_phi = np.maximum(np.std(phi_mat, axis=0, ddof=1) * cfg.sts_sd_multiplier, cfg.sd_floor)
            cov_phi = np.cov(phi_mat.T, ddof=1) if P > 1 else np.array([[sd_phi[0] ** 2]])
            for j in range(P):
                if fixed_mask[j]:
                    mu_phi[j] = fixed_mu[j]
                    sd_phi[j] = max(fixed_sd[j], cfg.sd_floor)
                    cov_phi[j, j] = sd_phi[j] ** 2
            dt = time.time() - t0
            history.append(
                PopIteration(
                    iteration=0,
                    pop_mean={names[j]: float(mu_phi[j]) for j in range(P)},
                    pop_sd={names[j]: float(sd_phi[j]) for j in range(P)},
                    max_rel_dmean=float("nan"),
                    max_rel_dsd=float("nan"),
                    collapsed_params=[],
                    total_nll=float(sum(cur_nlls.values())),
                    elapsed_s=dt,
                )
            )
            if cfg.verbose:
                summary = "  ".join(f"{names[j]}={mu_phi[j]:.5g}+/-{sd_phi[j]:.3g}" for j in range(P))
                print(f"[PopITS iter  0 (STS)] {dt:5.1f}s | {summary}", flush=True)
        else:
            if not np.all(fixed_mask) and (init_mean is None or init_sd is None):
                raise ValueError("init_method='prior' requires both init_mean and init_sd for non-fixed parameters.")
            mu_phi = np.array(
                [fixed_mu[j] if fixed_mask[j] else float(init_mean[names[j]]) for j in range(P)],
                dtype=float,
            )
            sd_phi = np.maximum(
                np.array(
                    [fixed_sd[j] if fixed_mask[j] else float(init_sd[names[j]]) for j in range(P)],
                    dtype=float,
                ),
                cfg.sd_floor,
            )
            cov_phi = np.diag(sd_phi ** 2)

        # ---- Outer ITS / ITS-EM iterations ----
        collapsed: List[str] = []
        n_iter_done = 0
        for it in range(1, cfg.max_iter + 1):
            t_it = time.time()
            n_iter_done = it
            need_cov = cfg.mode == "its_em"
            cur_thetas, cur_nlls, cov_map = _fit_all(cur_thetas, mu_phi, sd_phi, compute_cov=need_cov)
            cur_covs = cov_map if need_cov else None

            phi_mat = np.array([_to_phi(cur_thetas[sid], kinds) for sid in subject_ids])
            new_mu = np.mean(phi_mat, axis=0)

            if cfg.mode == "saam_its":
                # Exact SAAM II PopKinetics ITS: unweighted sample SD (ddof=1)
                new_cov = np.cov(phi_mat.T, ddof=1) if P > 1 else np.array([[float(np.var(phi_mat[:, 0], ddof=1))]])
                new_sd = np.maximum(np.sqrt(np.maximum(np.diag(new_cov), 0.0)), cfg.sd_floor)
            else:
                # ITS-EM (Laplace-EM): add mean individual posterior covariance C_i
                diffs = phi_mat - new_mu
                emp_cov = (diffs.T @ diffs) / M
                mean_post_cov = sum(cov_map[sid] for sid in subject_ids) / M
                new_cov = emp_cov + mean_post_cov
                new_sd = np.maximum(np.sqrt(np.maximum(np.diag(new_cov), 0.0)), cfg.sd_floor)

            # Enforce any locked fixed_prior hyperparameters (still updated per-subject in E/MAP step)
            for j in range(P):
                if fixed_mask[j]:
                    new_mu[j] = fixed_mu[j]
                    new_sd[j] = max(fixed_sd[j], cfg.sd_floor)
                    new_cov[j, j] = new_sd[j] ** 2

            # Identify non-fixed parameters whose CV has collapsed below sd_collapse_cv
            collapsed = []
            for j in range(P):
                if fixed_mask[j]:
                    continue
                denom = max(abs(new_mu[j]), 1e-12)
                if kinds[j] == "normal" and (new_sd[j] / denom) <= cfg.sd_collapse_cv:
                    collapsed.append(names[j])
                elif kinds[j] == "lognormal" and new_sd[j] <= cfg.sd_collapse_cv:
                    collapsed.append(names[j])

            rel_dmean = np.abs(new_mu - mu_phi) / np.maximum(np.abs(mu_phi), 1e-12)
            rel_dsd = np.abs(new_sd - sd_phi) / np.maximum(sd_phi, 1e-12)
            free_mask = ~fixed_mask
            active_mask = np.array([free_mask[j] and (names[j] not in collapsed) for j in range(P)], dtype=bool)
            max_rel_dmean = float(np.max(rel_dmean[free_mask])) if np.any(free_mask) else 0.0
            max_rel_dsd = float(np.max(rel_dsd[active_mask])) if np.any(active_mask) else 0.0

            mu_phi = new_mu
            sd_phi = new_sd
            cov_phi = new_cov
            dt_it = time.time() - t_it

            history.append(
                PopIteration(
                    iteration=it,
                    pop_mean={names[j]: float(mu_phi[j]) for j in range(P)},
                    pop_sd={names[j]: float(sd_phi[j]) for j in range(P)},
                    max_rel_dmean=max_rel_dmean,
                    max_rel_dsd=max_rel_dsd,
                    collapsed_params=list(collapsed),
                    total_nll=float(sum(cur_nlls.values())),
                    elapsed_s=dt_it,
                )
            )
            if cfg.verbose:
                summary = "  ".join(f"{names[j]}={mu_phi[j]:.5g}+/-{sd_phi[j]:.3g}" for j in range(P))
                col_tag = f" collapsed={collapsed}" if collapsed else ""
                print(
                    f"[PopITS iter {it:2d}] {dt_it:5.1f}s | dmu={max_rel_dmean:.2e} dsd={max_rel_dsd:.2e} | "
                    f"{summary}{col_tag}",
                    flush=True,
                )

            if max_rel_dmean <= cfg.tol_mean and max_rel_dsd <= cfg.tol_sd:
                converged = True
                break
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return PopResult(
        mode=cfg.mode,
        param_names=names,
        subject_ids=subject_ids,
        converged=converged,
        n_iter=n_iter_done,
        pop_mean={names[j]: float(mu_phi[j]) for j in range(P)},
        pop_sd={names[j]: float(sd_phi[j]) for j in range(P)},
        pop_cov=cov_phi,
        subject_params={
            sid: {names[j]: float(cur_thetas[sid][j]) for j in range(P)}
            for sid in subject_ids
        },
        subject_nll=cur_nlls,
        subject_covs=cur_covs,
        collapsed_params=collapsed,
        history=history,
    )
