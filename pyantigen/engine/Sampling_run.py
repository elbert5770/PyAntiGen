"""The sampling stage: what ``Optimize._run_amici_profile_stage`` runs instead of the profile walk under ``--sample``, and the collect that needs no model.

The chain itself is in :mod:`pyantigen.engine.Sampling`; here it is given the model. The stage is an AMICI profile stage, so it arrives with the provider the profile and the exact
PPL use, the optimum the fit settled on, the parameter bounds and the frozen sigma floors -- the same objective, evaluated the same way, which is what makes the posterior the one
the fit's likelihood defines. The targets the project declares for the exact PPL (``Modules/Predict_hooks.py``, ``exact_targets``) are evaluated along with it and recorded on every
accepted step, so a chain carries the predictions as well as the parameters and both get R-hat and ESS.

    Model_run.py --optimize PROBLEM --backend amici --diagnostics PROFILE_ONLY --sample init
    sbatch --array=0-15 ... --sample sample --sample-steps 18000          # one chain per task; submit again to resume or extend
    python -m pyantigen.engine.Sampling_run collect results/sampling/PROBLEM/RUN

``init`` writes ``init.npz``: the proposal's square root from the Fisher information ``J'J`` at the optimum (the residual Jacobian of the same AMICI pass), and one overdispersed
start per chain. ``sample`` runs one chain, resumable: a preempted task continues exactly where it stopped, so the long chains belong on ``ckpt`` with ``--requeue``. ``collect``
reads the chain files only and writes ``summary.json`` and ``parameters.csv``.

A second run whose proposal is the shape the first one found (the pooled covariance of its draws, starting at its last states, with another seed) is ``init`` with
``--sample-from RUN``; its chains are not pooled with the source's.
"""
import csv
import json
import math
import os
import sys

import numpy as np

from pyantigen.engine import Sampling as S

ENV_OPTIONS = "PYANTIGEN_SAMPLE"              # the options of the stage, JSON, set by Prediction.check_arguments
ENV_ACTIVE = "PYANTIGEN_SAMPLE_ACTIVE"        # set beside it, so the profile stage knows to run this instead of the walk
DEFAULT_TAG = "sample"                        # the chains get their own profile store, which takes the profile's frozen floors; they never write into the profile's own
STAGES = ("init", "sample")                   # 'collect' is file-only: python -m pyantigen.engine.Sampling_run collect DIR
SEED = 20261220


def read_options():
    raw = os.environ.get(ENV_OPTIONS)
    if not raw:
        raise RuntimeError(f"--sample: {ENV_OPTIONS} is not set (Prediction.check_arguments sets it)")
    return json.loads(raw)


def repo_root():
    """The project's repository root (``AntiGen_paths.REPO_ROOT``), where its results live; the working directory when there is no such module."""
    try:
        import AntiGen_paths
        return AntiGen_paths.REPO_ROOT
    except Exception:
        return os.getcwd()


def project_prior(problem, names, scales, lb, ub, log=print):
    """The prior measure of every parameter and the box to sample in, from ``Modules.Predict_hooks.sample_prior(problem)``: ``{name: "linear"}`` or
    ``{name: {"measure": "linear", "lb": v, "ub": v}}``, the bounds in the parameter's own units.

    Without the hook every measure is ``log`` -- flat in the coordinate the optimizer uses -- and the box is the fit's. A project declares ``linear`` for a parameter whose
    likelihood does not vanish at zero, where flat-in-log10 has no proper posterior (:func:`pyantigen.engine.Sampling.measure_log_prior`); it may widen that parameter's lower
    bound at the same time, since under the linear measure the mass below a bound is bounded by the prior's own mass there instead of growing without end. Returns
    ``(measures, lb, ub)``; the fit's own bounds are never narrowed."""
    from pyantigen.engine import Prediction
    hooks = Prediction.project_hooks()
    fn = getattr(hooks, "sample_prior", None) if hooks is not None else None
    names, scales = [str(n) for n in names], [str(s) for s in scales]
    measures, lb, ub = ["log"] * len(names), np.array(lb, float), np.array(ub, float)
    if fn is None:
        return measures, lb, ub
    for name, spec in dict(fn(problem) or {}).items():
        if name not in names:
            raise RuntimeError(f"sample_prior names {name!r}, which {problem} does not fit: {', '.join(names)}")
        i = names.index(name)
        spec = {"measure": spec} if isinstance(spec, str) else dict(spec)
        measures[i] = str(spec.get("measure") or "log")
        if measures[i] not in S.MEASURES:
            raise RuntimeError(f"sample_prior gives {name} the measure {measures[i]!r}: one of {', '.join(S.MEASURES)}")
        for side, bound, wider in (("lb", lb, min), ("ub", ub, max)):
            if spec.get(side) is None:
                continue
            v = float(spec[side])
            x = (math.log10(v) if v > 0 else -math.inf) if scales[i] == "log10" else v
            if not math.isfinite(x):
                raise RuntimeError(f"sample_prior gives {name} the {side} {v!r}, which is not a point of the optimizer's {scales[i]} space")
            was = float(bound[i])
            bound[i] = wider(was, x)
            if bound[i] != was:
                log(f"[mcmc] {name}: {side} widened from {was:.4f} to {bound[i]:.4f} in the optimizer's space ({v:g}), the measure being {measures[i]}")
    for name, m in zip(names, measures):
        if m != "log":
            log(f"[mcmc] {name}: the prior is flat in the parameter itself, not in its log10")
    return measures, lb, ub


def out_dir(opt):
    """``<repo>/results/sampling/<problem>/<run>``, the run's own folder: its init, its chains and its summary. ``--sample-dir`` gives one whole."""
    d = opt.get("dir") or os.path.join(repo_root(), "results", "sampling", opt.get("problem") or "problem", opt.get("run") or "mcmc")
    os.makedirs(d, exist_ok=True)
    return d


def chain_files(folder, chains=None):
    """``chain_0.jsonl`` ... in order; *chains* fixes how many are expected (a missing one is an error, not a shorter run)."""
    if chains is None:
        import glob
        return sorted(glob.glob(os.path.join(folder, "chain_*.jsonl")), key=lambda p: int(os.path.basename(p)[6:-6]))
    out = [os.path.join(folder, f"chain_{c}.jsonl") for c in range(chains)]
    missing = [os.path.basename(p) for p in out if not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"{folder}: no {', '.join(missing)}; every chain of the run must have been started")
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------------
# The objective, with the project's prediction targets alongside it
# ----------------------------------------------------------------------------------------------------------------------------------------------

def build_evaluator(opt, provider, scales, log=print):
    """``(evaluate, ev, mode)``: *evaluate* is what :func:`pyantigen.engine.Sampling.run_chain` drives, *ev* the :class:`~pyantigen.engine.Prediction_exact.PPLEvaluator` behind it,
    and *mode* a switch, ``mode["sens"]``.

    A chain needs the value of the objective and of the targets, not their derivatives, so the simulations are integrated **without sensitivities**: that is most of the cost of a
    step. With ``mode["sens"] = True`` they are integrated with them again, and the Jacobian is usable -- which is how :func:`fisher` gets ``J'J`` at the optimum. While it is
    False the Jacobian is zero, and so are the targets' gradients; their values are unaffected."""
    from pyantigen.engine import Prediction_exact as PX
    from pyantigen.engine.Analytic_gradient import AnalyticGradientError
    targets = PX.project_targets(opt.get("problem")) if opt.get("targets", True) else []
    ev = PX.make_evaluator({"problem": opt.get("problem")}, provider, scales, targets, log=log)
    ev.add_times()
    names = [t["name"] for t in targets]
    mode = sensitivity_switch(list(provider.sims.values()) + list(getattr(ev, "side", {}).values()))

    def evaluate(x):
        try:
            res = ev.full(np.asarray(x, float), names=names)
        except (ValueError, ZeroDivisionError, OverflowError, AnalyticGradientError, FloatingPointError) as exc:
            log(f"[mcmc] evaluation failed: {type(exc).__name__}: {str(exc)[:160]}")
            return None                                      # a step that cannot be evaluated is rejected, as one outside the bounds is
        return None if res is None else (float(res[0]), {k: float(v[0]) for k, v in res[3].items()})
    return evaluate, ev, mode


def sensitivity_switch(sims):
    """Make every simulation integrate without sensitivities, and return the switch ``{"sens": False}`` that turns them back on.

    A step of a chain needs values, not derivatives, and the sensitivities are most of its cost: on this project's SILK fit a step takes 2.7 s without them and 160 s with them.
    While the switch is False the derivatives handed back are zero, so the Jacobian and the targets' gradients must not be used; the values are unaffected."""
    mode = {"sens": False}
    for sim in sims:
        def run_outputs(*a, _orig=sim.runner.run_outputs, _n=len(sim.free), **k):
            if mode["sens"]:
                return _orig(*a, **k)
            k["wrt"] = []
            Y, _S = _orig(*a, **k)
            return Y, np.zeros((Y.shape[0], Y.shape[1], _n))
        sim.runner.run_outputs = run_outputs
    return mode


def fisher(ev, mode, xb):
    """``J'J`` at the optimum from the AMICI residual Jacobian: with every sigma fixed, ``f = const + 0.5 r.r``, so this is the Fisher information exactly
    (:mod:`pyantigen.engine.Fim`), in the optimizer's space."""
    mode["sens"] = True
    try:
        out = ev.full(np.asarray(xb, float), names=[])
    finally:
        mode["sens"] = False
    if out is None:
        raise RuntimeError("the objective cannot be evaluated at the optimum: the proposal has nothing to be built from")
    _f, _r, J, _g = out
    J = np.asarray(J, float)
    return J.T @ J


# ----------------------------------------------------------------------------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------------------------------------------------------------------------

def stage_init(opt, provider, names, lb, ub, scales, xb, store_dir, meta, log):
    """The proposal and the starts of a run, in ``init.npz``. With ``from`` the proposal is instead the covariance of the named run's post-burn draws and the starts are its
    chains' last states, with another seed (the same seed would replay the random numbers that produced those states)."""
    folder = out_dir(opt)
    path = os.path.join(folder, "init.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: give --sample-run another name, or move the folder away, to start new chains")
    chains = int(opt.get("chains") or 16)
    burn = S.BURN if opt.get("burn") is None else int(opt["burn"])
    seed = SEED if opt.get("seed") is None else int(opt["seed"])
    measures, lb, ub = project_prior(opt.get("problem"), names, scales, lb, ub, log=log)
    evaluate, ev, mode = build_evaluator(opt, provider, scales, log=log)
    res = evaluate(xb)
    if res is None:
        raise RuntimeError("the objective cannot be evaluated at the optimum")
    f0 = float(res[0])
    source = opt.get("from")
    if source:
        src = out_dir({**opt, "run": source})
        I = dict(np.load(os.path.join(src, "init.npz"), allow_pickle=False))
        if list(I["names"]) != [str(n) for n in names]:
            raise RuntimeError(f"{src} was sampled for other parameters")
        files = chain_files(src, int(I["chains"]))
        X, _G, n = S.draws(files, burn=int(I["burn"]))
        pool = X.reshape(-1, X.shape[2])
        L = S.pooled_proposal(pool)
        last = np.array([S.states(S.read_chain(p))[-1]["x"] for p in files], float)
        x0 = S.starts_from_draws(last, pool, chains, int(I["seed"]) + 1)
        more = f", and {len(x0) - len(last)} more at draws of it" if len(x0) > len(last) else ""
        seed, note = int(I["seed"]) + 1, f"covariance of {X.shape[0] * X.shape[1]} draws of {source} (steps {int(I['burn'])}-{n}), starts at its chains' last states{more}"
        was = [str(m) for m in I["measures"]] if "measures" in I else ["log"] * len(names)
        if was != measures:
            log(f"[mcmc] {source} was sampled under another prior ({', '.join(f'{n}: {a}->{b}' for n, a, b in zip(names, was, measures) if a != b)}): its draws still give the "
                "shape of the proposal, which costs acceptance where the two priors differ and is re-tuned in the burn-in, but its states are draws of the other posterior")
    else:
        L = S.proposal_from_fisher(fisher(ev, mode, xb))
        x0 = S.starts_from_proposal(xb, L, chains, lb, ub, seed=seed, spread=float(opt.get("spread") or 2.0))
        note = f"J'J at the optimum, starts {opt.get('spread') or 2.0} proposal standard deviations wide"
    np.savez(path, x0=x0, L=L, lb=lb, ub=ub, x_hat=np.asarray(xb, float), f0=f0, names=np.array([str(n) for n in names]),
             scales=np.array([str(s) for s in scales]), measures=np.array(measures), seed=seed, chains=len(x0), burn=burn)
    log(f"[mcmc] {len(x0)} starts, {note}; f at the optimum {f0:.9f} -> {path}")
    return {"f0": f0}


def stage_sample(opt, provider, names, lb, ub, scales, xb, store_dir, meta, log):
    """One chain of the run: the array task's index, or ``--sample-chain``. Resumable; call it again with more steps to extend."""
    folder = out_dir(opt)
    I = dict(np.load(os.path.join(folder, "init.npz"), allow_pickle=False))
    chain = opt.get("chain")
    chain = int(chain) if chain is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    if not 0 <= chain < int(I["chains"]):
        raise RuntimeError(f"chain {chain}: the run has {int(I['chains'])} chains")
    if list(I["names"]) != [str(n) for n in names] or np.max(np.abs(I["x_hat"] - np.asarray(xb, float))) > 1e-12:
        raise RuntimeError(f"{folder}/init.npz was built at another optimum or for other parameters: the chains of a run must all sample the same posterior")
    evaluate, _ev, _mode = build_evaluator(opt, provider, scales, log=log)
    res = evaluate(xb)
    f_here = None if res is None else float(res[0])
    log(f"[mcmc] f at the optimum here {f_here!r}, in init {float(I['f0']):.9f}")
    if f_here is None or abs(f_here - float(I["f0"])) > 1e-3:
        raise RuntimeError("f at the optimum differs from init's by more than 1e-3 nats: the objective is not the one the run was started for")
    steps = int(opt.get("steps", 2000))
    measures = [str(m) for m in I["measures"]] if "measures" in I else ["log"] * len(names)    # a run started before the measures were recorded is flat in log10, as it was
    log_prior = S.measure_log_prior(I["scales"], measures)
    if log_prior is not None:
        log("[mcmc] the prior is flat in the parameter itself for " + ", ".join(n for n, m in zip(names, measures) if m == "linear"))
    added = S.run_chain(evaluate, os.path.join(folder, f"chain_{chain}.jsonl"), chain, I["x0"][chain], I["L"], I["lb"], I["ub"],
                        steps, burn=int(I["burn"]), seed=int(I["seed"]), log=log, log_prior=log_prior)
    log(f"[mcmc] chain {chain}: {added} step(s) added, {steps} asked for")
    return {"f0": f_here}


STAGE_FUNCS = {"init": stage_init, "sample": stage_sample}


def run_in_profile_stage(provider, names, bounds, scales, res_x, store_dir, fit_method=None, log=print):
    """What ``Optimize._run_amici_profile_stage`` calls instead of ``Profile_amici.run`` under ``--sample``: the anchor and the frozen floors are the profile's."""
    from pyantigen.engine import Prediction_exact as PX
    from pyantigen.engine import Profile_amici as PA
    opt = read_options()
    lb, ub = PX._bounds(bounds)
    xb = np.asarray(res_x, float)
    PX.share_floors(store_dir, log)
    stamp = PA.use_floors(store_dir, log)
    PA.check_anchor(store_dir, xb, fit_method=fit_method)
    PX.write_meta(store_dir, names, scales, lb, ub, xb, stamp, fit_method)
    meta = PA.read_meta(store_dir) or {}
    out = STAGE_FUNCS[opt["stage"]](opt, provider, names, lb, ub, scales, xb, store_dir, meta, log)
    if "f" not in meta and out.get("f0") is not None and math.isfinite(out["f0"]):
        PA.record_anchor(store_dir, out["f0"])
    return {"anchor": float(meta.get("f", out.get("f0", float("nan")))), "floors": stamp, "ran": []}


# ----------------------------------------------------------------------------------------------------------------------------------------------
# collect: the chain files only, no model
# ----------------------------------------------------------------------------------------------------------------------------------------------

def collect(folder, burn=None, upto=None):
    """R-hat, ESS and the 95 % interval of every parameter and target of the run in *folder*; writes ``summary.json`` and ``parameters.csv`` there and returns the summary."""
    I = dict(np.load(os.path.join(folder, "init.npz"), allow_pickle=False))
    names = [str(n) for n in I["names"]]
    files = chain_files(folder, int(I["chains"]))
    out = S.summarize(files, names, burn=int(I["burn"]) if burn is None else int(burn), upto=upto)
    out["optimum"] = {n: float(v) for n, v in zip(names, I["x_hat"])}
    out["f0"] = float(I["f0"])
    measures = [str(m) for m in I["measures"]] if "measures" in I else ["log"] * len(names)
    out["prior"] = {n: {"measure": m, "lb": float(a), "ub": float(b)} for n, m, a, b in zip(names, measures, I["lb"], I["ub"])}
    json.dump(out, open(os.path.join(folder, "summary.json"), "w"), indent=1)
    with open(os.path.join(folder, "parameters.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["kind", "name", "optimum", "mean", "q2.5", "q97.5", "rhat", "ess_bulk", "ess_tail"])
        for kind, rows in (("parameter", out["parameters"]), ("target", out["targets"])):
            for n, v in rows.items():
                num = (lambda x, d: round(x, d) if math.isfinite(x) else "")      # a quantity the draws never move has no R-hat or ESS; collect's 'constant' lists it
                wr.writerow([kind, n, out["optimum"].get(n, ""), v["mean"], v["q2.5"], v["q97.5"], num(v["rhat"], 4), num(v["ess_bulk"], 0), num(v["ess_tail"], 0)])
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2 or argv[0] != "collect":
        raise SystemExit("usage: python -m pyantigen.engine.Sampling_run collect DIR [--burn N] [--upto N]")
    folder = argv[1]
    kw = {}
    for i, a in enumerate(argv[2:]):
        if a.startswith("--burn="):
            kw["burn"] = int(a.split("=", 1)[1])
        elif a.startswith("--upto="):
            kw["upto"] = int(a.split("=", 1)[1])
    out = collect(folder, **kw)
    print(f"[mcmc] {out['chains']} chains x {out['steps_per_chain']} steps, burn {out['burn']}, {out['draws_kept']} draws kept; acceptance after burn "
          f"{out['acceptance_after_burn']:.3f}, {out['outside']} outside the bounds, {out['failed']} failed; worst R-hat {out['rhat_max']:.4f} -> {folder}/summary.json")
    worst = sorted(((v["rhat"], k) for k, v in list(out["parameters"].items()) + list(out["targets"].items()) if math.isfinite(v["rhat"])), reverse=True)[:5]
    for r, k in worst:
        v = out["parameters"].get(k, out["targets"].get(k))
        print(f"    {k:34s} R-hat {r:.4f}  bulk ESS {v['ess_bulk']:8.0f}  tail ESS {v['ess_tail']:8.0f}")
    if out.get("constant"):
        print(f"    {len(out['constant'])} quantity(ies) the draws never move, so without R-hat or ESS: {', '.join(out['constant'])}")


if __name__ == "__main__":
    main()
