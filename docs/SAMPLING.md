# MCMC on the posterior of a fit

`--sample` runs a random-walk Metropolis over the parameters of an AMICI fit, in the optimizer's log10 space, with priors that are flat in those coordinates inside the optimization bounds unless the project declares another measure for a parameter. It is a stage of the
AMICI profile command, so it arrives with the objective the fit minimised, the optimum it settled on, the parameter bounds and the profile's frozen sigma floors: the posterior is
`exp(-f)` for exactly the `f` that was fitted. The chain is `pyantigen.engine.Sampling`, the stage `pyantigen.engine.Sampling_run`.

```bash
# the proposal and the starts, once
Model_run.py --optimize PROBLEM --backend amici --diagnostics PROFILE_ONLY --sample init --sample-chains 16

# one chain per array task; submit again to resume a preempted task or to extend finished chains
sbatch --array=0-15 ... --sample sample --sample-steps 18000

# R-hat, ESS and the 95 % intervals; reads the chain files alone, so it needs no model
python -m pyantigen.engine.Sampling_run collect results/sampling/PROBLEM/mcmc [--burn N] [--upto N]
```

`--burn N` and `--burn=N` are the same; `--upto N` keeps the first N steps of every chain, for the intervals and for the diagnostics alike. Any other argument is an error.

## What a run is

A run is a folder, `results/sampling/<problem>/<run>` (`--sample-run`, default `mcmc`), holding `init.npz`, one `chain_<c>.jsonl` per chain, and the `summary.json` and
`parameters.csv` that collect writes. The chains of a run all sample the same posterior: `sample` refuses to start if the optimum or the parameter names have moved since `init`, or
if `f` at the optimum differs from the recorded one by more than 1e-3 nats.

| Flag | Stage | Meaning |
|---|---|---|
| `--sample-chains` | init | how many chains the run has (default 16). R-hat compares them with each other, so at least 2 |
| `--sample-burn` | init | the adapting steps, discarded by every diagnostic (default 500) |
| `--sample-seed` | init | the run's seed (default 20261220; with `--sample-from`, the source's seed plus 1; the source's own seed is refused) |
| `--sample-spread` | init | how many proposal standard deviations wide the starts are (default 2): chains that all start at the optimum would agree before they had explored anything |
| `--sample-from RUN` | init | take the proposal from that finished run's draws and start at its chains' last states, with another seed. RUN is a folder, or a run of this problem under `results/sampling`; `--sample-dir` is where the new run goes, not where RUN is looked for |
| `--sample-steps` | sample | the length asked for; run it again with a larger one to extend |
| `--sample-chain` | sample | which chain, when there is no array task |
| `--sample-no-targets` | sample | do not evaluate the project's exact-PPL targets along the chain |

## The kernel

`x' = x + exp(log_s) L z`, `z` standard normal. `L` is a square root of the proposal covariance: for a first run the inverse of the Fisher information `J'J` at the optimum (the
residual Jacobian of the same AMICI pass, so no separate FIM run is needed), for a second run the covariance of the first one's draws (`--sample-from`). `log_s` adapts toward
acceptance 0.234 (Robbins-Monro) over the first `--sample-burn` steps and is fixed afterwards. A proposal outside the bounds is rejected without an evaluation — that is what makes
the prior zero outside them — and one the model cannot integrate is rejected as well; both are recorded as `outside` and `failed` and reported by collect.

**Resumable, and identical when resumed.** The random numbers of step *n* of chain *c* come from `(seed, c, n)` alone, so a preempted task repeats nothing and an extended chain
continues the same sequence. Each step is one flushed JSON line; a line cut in the middle is skipped when the file is read back and that step is made again. Only accepted steps
carry `x`, `f` and the target values. The long chains therefore belong on `ckpt` with `--requeue`.

## The prior

Flat in the optimizer's own coordinates inside the bounds — log10 for the parameters it holds that way — unless the project says otherwise for a parameter:

```python
# Modules/Predict_hooks.py
def sample_prior(problem):
    return {"f_SP": {"measure": "linear", "lb": 1e-4}}      # or just {"f_SP": "linear"}
```

`linear` means flat in the parameter itself. For one the optimizer holds as `x = log10(v)` that is the single term `ln(10) * x` on the log-posterior, nothing more; the records
still carry the objective `f` alone, so a run's target values and bands do not depend on which measure it was sampled under. `init.npz` records the measures and `collect` reports
them in `summary.json` under `prior`, with the box. `lb` and `ub`, in the parameter's own units, may widen that parameter's box; they never narrow the fit's.

**When it matters.** For a parameter whose likelihood does not vanish as it goes to zero — a fraction, a ratio, a rate whose zero the model admits — the integral of the
likelihood over `d log10 v` diverges at zero, so a prior flat in `log10 v` leaves the posterior improper: the chain fills whatever the lower bound allows, the band is the one
that bound drew, and widening the bound widens the band without end. That shows up as draws pressed against a lower bound whose profile dNLL is still inside the threshold.
Flat in `v` is proper there, at the price of saying that the orders of magnitude of `v` are not equally likely a priori. Where the likelihood does vanish at zero the two agree to
the width of the data's own constraint and `log` is the one to keep. Either way the pair of runs is the prior-sensitivity check a reviewer asks for: `--sample-from` the first run
and the second one differs in the prior alone.

## A cut: a later stage at draws of an earlier one

A model fitted in stages gives each stage a posterior conditional on the stages before it. A joint posterior would let the later data move the earlier parameters; a *cut*
(modular Bayes: Plummer 2015, Jacob et al. 2017) forbids that, so the earlier block keeps the posterior its own data gave it and the later block's uncertainty is the conditional
uncertainty averaged over it. Here that is: draw *k* of the upstream block, hold it, refit the downstream block at that draw, run an ordinary chain from the refit, and pool the chains.

**The project supplies a joint problem**: an optimization whose parameters are the downstream block followed by the upstream ones (and any value a refit should see as a parameter), so
that a draw is installed by setting parameters rather than recompiling the model. The engine decides the rest: a parameter is *held* if a draw names it, *fixed* if
`Modules/Predict_hooks.sample_cut(problem)` returns it in `{"fixed": [names]}` (a value the downstream fit keeps at the registry's), and *sampled* otherwise.

```bash
# the draws: one per chain of the upstream run (chain k mod C, a uniformly random post-burn state, from default_rng([seed, k])), and the control at the upstream optimum
python -m pyantigen.engine.Sampling_run draws results/sampling/cut/draws.json --n=200 --seed=S --block=silk=results/sampling/silk/mcmc_final
# a second cut takes the first one's values: --block=silk=like:cut_agg/draws.json --block=agg=results/sampling/cut_agg/run

# the proposal: an ordinary run of the downstream problem alone at the upstream optimum (its pooled covariance is the cut's), then the cut's init: one chain per draw
Model_run.py --optimize JOINT --backend amici --diagnostics PROFILE_ONLY --no-fit --sample init --sample-run RUN --sample-draws draws.json --sample-from PILOT_RUN_FOLDER --sample-floors FLOORS.pkl
sbatch --array=0-200 ... --no-fit --sample sample --sample-run RUN --sample-draws draws.json --sample-steps 5000     # task k: refit draw k, then its chain; the last task is the control
python -m pyantigen.engine.Sampling_run collect results/sampling/JOINT/RUN
```

A joint problem has no stored fit to reuse, so every stage passes `--no-fit` (without it the run fits all the parameters first, which is hours of work that nothing then uses).
`--sample-start-spread S` starts a cut's chain `S` proposal standard deviations away from its refit (a fixed function of the seed and the task, so a requeued task starts there again; default 0 = at the refit). A test of mixing is a draws file that holds the same draw in several tasks, run with a spread: chains that started apart and agree have mixed.
A task writes `refit_<k>.json` once (a requeued task reads it) and then a resumable chain, `chain_<k>.jsonl`. The refit integrates sensitivities for the sampled parameters
only (`Sampling_cut.own_sensitivities`), which is most of its cost when the held block is large. `--sample-floors` gives the joint problem's store the frozen sigma floors of the problem it
continues, since it has no profile of its own to take them from; floors calibrated afresh would be another likelihood.

**What `collect` says.** Chains of different draws sample different conditional posteriors, so R-hat *across* them compares unlike things and is not reported. The cut posterior is the
pool of all draws (mean, 2.5/97.5 percentiles, for parameters and targets); each chain is diagnosed alone (worst split R-hat and least bulk ESS over the draws), beside the refits
(verdicts, parameters at a bound, the drop in `f` from the control's optimum). With *K* upstream draws the pooled percentiles rest on *K* conditional posteriors, so the upstream
sample size, not the length of the chains, limits the outer edge of a band.

## What the project supplies

Nothing, beyond the fit itself (`sample_prior` above is optional). If `Modules/Predict_hooks.py` declares `exact_targets(problem)` for the exact PPL, those targets are evaluated along the chain from the same
simulation tables and recorded on every accepted step, so collect reports R-hat and ESS for the predictions as well as the parameters — the quantity a credible band is taken over
is then the one that was diagnosed.

## Reading the diagnostics

`summary.json` carries, per parameter and per target, the rank-normalised split R-hat and the bulk and tail ESS of Vehtari et al. (2021), with the mean and the 2.5/97.5
percentiles; and for the run, the acceptance after the burn-in, how many steps fell outside the bounds or failed, and each chain's final step size. R-hat at or below about 1.01
and a tail ESS of a few hundred are what a 2.5/97.5 percentile band needs; the tail ESS is the one to look at, since that is the quantity the band is made of.
