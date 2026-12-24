# Population kinetics: ITS and ITS-EM

`pyantigen.engine.Pop_its` provides model-agnostic population kinetic
estimation across a cohort of subjects using **Iterated Two-Stage (ITS)** and
**ITS-EM (Laplace-EM)** Bayesian maximum a posteriori (MAP) estimation.

## Objective convention

Every subject $i$ supplies a negative log-likelihood $\ell_i(\theta_i)$ using
the same 1/2-scaled NLL convention as `Optimize.py` and `Analytic_gradient.py`
(for concentrated per-block likelihoods, $\ell_i(\theta_i) = \frac{1}{2}\sum_b
N_{i,b}\ln\text{SSE}_{i,b}$). Given population prior means $\mu^{(k-1)}$ and
diagonal standard deviations $\omega^{(k-1)}$, each subject minimizes:

$$J_i(\theta_i) = \ell_i(\theta_i) + \frac{1}{2}\sum_{j} \left(\frac{\phi_j(\theta_{i,j}) - \mu_j^{(k-1)}}{\omega_j^{(k-1)}}\right)^2$$

where $\phi_j(\theta) = \theta$ for `prior_kind="normal"` and $\ln\theta$ for
`prior_kind="lognormal"`.

## Modes

| `mode` | M-step variance update | behavior |
|---|---|---|
| `"saam_its"` | Sample variance (`ddof=1`) of individual MAP point estimates $\hat{\theta}_i^{(k)}$ | Exact parity with SAAM II PopKinetics ITS. Weakly identifiable parameters shrink monotonically until their CV crosses `sd_collapse_cv` and they collapse to a shared population constant. |
| `"its_em"` | $\Omega^{(k)} = \frac{1}{M}\sum_i \big[(\hat{\theta}_i - \mu)(\hat{\theta}_i - \mu)^T + C_i\big]$, where $C_i = H_i^{-1}$ is the inverse MAP Hessian | Proper Laplace-EM hierarchical variance update; prevents artificial variance collapse on sparse data. |

## Usage

```python
from pyantigen.engine.Pop_its import PopParamSpec, PopConfig, run_pop_its

specs = [
    PopParamSpec("TauFCR", x0=0.02, bounds=(0.001, 0.1), prior_kind="normal"),
    PopParamSpec("TauSF",  x0=0.80, bounds=(0.1, 10.0),  prior_kind="normal"),
]
cfg = PopConfig(
    mode="saam_its",      # or "its_em"
    init_method="sts",    # Stage-0 unpenalized MLEs, or "prior" with init_mean/init_sd
    max_iter=50,
    n_workers=8,          # parallel ProcessPoolExecutor (one RoadRunner compile per worker)
)
res = run_pop_its(specs, cfg, worker_factory=(init_fn, init_args, eval_fn, payloads))
```

For single-process runs (or unit tests), pass `subject_nlls={sid: callable}`
instead of `worker_factory`. For Windows-safe multiprocessing with RoadRunner,
use `worker_factory=(worker_init_fn, worker_init_args, subject_eval_fn,
subject_payloads)` so each worker process compiles the shared Antimony model
once at startup.

## Result outputs

`PopResult` provides:
* `res.pop_mean`, `res.pop_sd`, `res.pop_cov` — converged population parameters
* `res.collapsed_params` — parameters whose CV dropped below `sd_collapse_cv`
* `res.to_dataframe()` — per-subject converged MAP estimates and NLLs
* `res.history_dataframe()` — iteration-by-iteration population means, SDs, and convergence metrics
* `res.save_json(path)` — full serializable run record
