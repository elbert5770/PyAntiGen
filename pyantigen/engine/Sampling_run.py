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
from pyantigen.engine import Sampling_cut as Cut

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


def source_run(opt, source):
    """The folder of the finished run *source* that a continuation or a cut takes its proposal from: *source* itself, relative to the repository, or a run of this problem under
    ``results/sampling``. Never ``--sample-dir`` (that is where the new run goes), and nothing is created."""
    root = repo_root()
    for c in (source, os.path.join(root, source), os.path.join(root, "results", "sampling", opt.get("problem") or "", source)):
        if os.path.isfile(os.path.join(c, "init.npz")):
            return c
    raise RuntimeError(f"--sample-from {source}: no finished run with an init.npz there, or under the repository's results/sampling")


def continuation_seed(opt, source_seed):
    """The seed of a run that continues another: the one given, else the source's plus 1. The source's own seed is refused: the chains would replay the random numbers that
    produced the states they start from."""
    seed = int(source_seed) + 1 if opt.get("seed") is None else int(opt["seed"])
    if seed == int(source_seed):
        raise RuntimeError(f"--sample-seed {seed} is the seed of the run it continues: the chains would replay its random numbers")
    return seed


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
    sims = list(provider.sims.values()) + list(getattr(ev, "side", {}).values())
    mode = sensitivity_switch(sims)
    mode["sims"] = sims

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
    While the switch is False the derivatives handed back are zero, so the Jacobian and the targets' gradients must not be used; the values are unaffected.

    ``mode["only"]``, ``{id(simulation): {model parameters}}`` (see :func:`pyantigen.engine.Sampling_cut.own_sensitivities`), limits the integration to the parameters a refit moves
    when the sensitivities are on; the others' columns are zero. It is the cost of a cut's refit: 9 of 29 parameters are free, the other 20 are held at a draw."""
    mode = {"sens": False, "only": None}
    for sim in sims:
        def run_outputs(*a, _orig=sim.runner.run_outputs, _n=len(sim.free), _id=id(sim), **k):
            if mode["sens"]:
                only = (mode.get("only") or {}).get(_id)
                if only is None or k.get("wrt") is None:
                    return _orig(*a, **k)
                wrt = list(k["wrt"])
                k["wrt"] = [p for p in wrt if p in only]
                Y, D = _orig(*a, **k)
                out = np.zeros((Y.shape[0], Y.shape[1], len(wrt)))
                for j, p in enumerate(k["wrt"]):
                    out[:, :, wrt.index(p)] = D[:, :, j]
                return Y, out
            n = _n if k.get("wrt") is None else len(k["wrt"])            # the width the caller asked for (a pruned simulation asks for fewer than all its free parameters)
            k["wrt"] = []
            Y, _S = _orig(*a, **k)
            return Y, np.zeros((Y.shape[0], Y.shape[1], n))
        sim.runner.run_outputs = run_outputs
    return mode


def fisher(ev, mode, xb, cols=None):
    """``J'J`` at the optimum from the AMICI residual Jacobian: with every sigma fixed, ``f = const + 0.5 r.r``, so this is the Fisher information exactly
    (:mod:`pyantigen.engine.Fim`), in the optimizer's space; *cols* keeps the columns of the parameters that are sampled (a cut holds the rest)."""
    mode["sens"] = True
    try:
        out = ev.full(np.asarray(xb, float), names=[])
    finally:
        mode["sens"] = False
    if out is None:
        raise RuntimeError("the objective cannot be evaluated at the optimum: the proposal has nothing to be built from")
    _f, _r, J, _g = out
    J = np.asarray(J, float)
    if cols is not None:
        J = J[:, cols]
    return J.T @ J


# ----------------------------------------------------------------------------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------------------------------------------------------------------------

def stage_init(opt, provider, names, lb, ub, scales, xb, store_dir, meta, log):
    """The proposal and the starts of a run, in ``init.npz``. With ``from`` the proposal is instead the covariance of the named run's post-burn draws and the starts are its
    chains' last states, with another seed (the same seed would replay the random numbers that produced those states)."""
    if opt.get("draws"):
        return stage_init_cut(opt, provider, names, lb, ub, scales, xb, store_dir, meta, log)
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
        src = source_run(opt, source)
        I = dict(np.load(os.path.join(src, "init.npz"), allow_pickle=False))
        if list(I["names"]) != [str(n) for n in names]:
            raise RuntimeError(f"{src} was sampled for other parameters")
        files = chain_files(src, int(I["chains"]))
        X, _G, n = S.draws(files, burn=int(I["burn"]))
        pool = X.reshape(-1, X.shape[2])
        L = S.pooled_proposal(pool)
        last = np.array([S.states(S.read_chain(p))[-1]["x"] for p in files], float)
        seed = continuation_seed(opt, I["seed"])
        x0 = S.starts_from_draws(last, pool, chains, seed)
        more = f", and {len(x0) - len(last)} more at draws of it" if len(x0) > len(last) else ""
        note = f"covariance of {X.shape[0] * X.shape[1]} draws of {source} (steps {int(I['burn'])}-{n}), starts at its chains' last states{more}"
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
    if "cut" in I:
        return stage_sample_cut(opt, provider, names, lb, ub, scales, xb, store_dir, meta, log, I)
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


# ----------------------------------------------------------------------------------------------------------------------------------------------
# A cut: the upstream block held at a draw, the rest refitted and sampled (pyantigen.engine.Sampling_cut)
# ----------------------------------------------------------------------------------------------------------------------------------------------

def project_cut(problem):
    """The parameters of the joint *problem* that no draw moves and no chain samples, from ``Modules.Predict_hooks.sample_cut(problem)`` -> ``{"fixed": [names]}``: values the
    downstream fit holds at the registry's (a plasma rate constant that reaches the loss only weakly, say). None without the hook."""
    from pyantigen.engine import Prediction
    hooks = Prediction.project_hooks()
    fn = getattr(hooks, "sample_cut", None) if hooks is not None else None
    return [str(n) for n in dict(fn(problem) or {}).get("fixed", [])] if fn is not None else []


def cut_split(path, problem, names):
    """``(draws, own, fixed)``: the draws file, the indices of the parameters the chains sample, and the names the project holds fixed. Every draw must hold the same names."""
    D = json.load(open(path))
    if len(D.get("draws", [])) < 2:
        raise RuntimeError(f"{path}: a cut needs at least one draw and the control")
    fixed = project_cut(problem)
    held = [sorted(Cut.held_values(d)) for d in D["draws"]]
    if any(h != held[-1] for h in held):
        raise RuntimeError(f"{path}: the draws do not all hold the same parameters")
    return D, Cut.own_index([str(n) for n in names], set(held[-1]), fixed), fixed


def stage_init_cut(opt, provider, names, lb, ub, scales, xb, store_dir, meta, log):
    """``init`` of a cut run: one chain per draw of ``--sample-draws`` (the control last), over the parameters the draws do not hold. The proposal is the pooled covariance of the
    ``--sample-from`` run, which must have sampled those parameters (an ordinary run of the downstream problem at the upstream optimum), or else ``J'J`` at the control draw. The chains
    do not start in ``init.npz``: each task refits its own draw first, from the optimum the proposal is centred on."""
    folder = out_dir(opt)
    path = os.path.join(folder, "init.npz")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: give --sample-run another name, or move the folder away, to start new chains")
    names, scales = [str(n) for n in names], [str(s) for s in scales]
    D, own, fixed = cut_split(opt["draws"], opt.get("problem"), names)
    chains = len(D["draws"])
    burn = S.BURN if opt.get("burn") is None else int(opt["burn"])
    seed = SEED if opt.get("seed") is None else int(opt["seed"])
    measures, lb, ub = project_prior(opt.get("problem"), names, scales, lb, ub, log=log)
    evaluate, ev, mode = build_evaluator(opt, provider, scales, log=log)
    base = Cut.held_vector(names, scales, np.asarray(xb, float), Cut.held_values(D["draws"][-1]))
    res = evaluate(base)
    if res is None:
        raise RuntimeError("the objective cannot be evaluated at the optimum with the control draw held")
    f0 = float(res[0])
    own_names, own_scales = [names[i] for i in own], [scales[i] for i in own]
    xo = base[own]
    source = opt.get("from")
    if source:
        src = source_run(opt, source)
        I = Cut.load_init(src)
        if I["names"] != own_names:
            raise RuntimeError(f"{src} sampled {', '.join(I['names'])}; the cut samples {', '.join(own_names)}")
        files = chain_files(src, int(I["chains"]))
        X, _G, n = S.draws(files, burn=int(I["burn"]))
        L = S.pooled_proposal(X.reshape(-1, X.shape[2]))
        note = f"proposal: the covariance of {X.shape[0] * X.shape[1]} draws of {src} (steps {int(I['burn'])}-{n}); f there at its optimum {float(I['f0']):.6f}"
    else:
        mode["sens"], mode["only"] = True, None
        L = S.proposal_from_fisher(fisher(ev, mode, base, cols=own))
        note = "proposal: J'J at the control draw"
    log(f"[cut] {chains - 1} draws and the control, {len(own)} parameters sampled ({', '.join(own_names)}), {len(names) - len(own)} held ({len(fixed)} of them fixed by the project)")
    np.savez(path, x0=np.tile(xo, (chains, 1)), L=L, lb=np.asarray(lb, float)[own], ub=np.asarray(ub, float)[own], x_hat=xo, f0=f0, names=np.array(own_names),
             scales=np.array(own_scales), measures=np.array([measures[i] for i in own]), seed=seed, chains=chains, burn=burn, cut=1, draws=os.path.abspath(opt["draws"]),
             joint_names=np.array(names), fixed=np.array(fixed, dtype=str))
    log(f"[cut] {note}; f at the control draw {f0:.9f} -> {path}")
    return {"f0": f0}


def refit_draw(evaluate_full, ev, mode, base, own, lb, ub, task, folder, log):
    """The downstream optimum at one draw: Levenberg-Marquardt over the sampled parameters from the control's optimum with the draw held, once (``refit_<task>.json``; a requeued task
    reads it instead of repeating the integration). Sensitivities are integrated for the sampled parameters only."""
    from pyantigen.engine.Profile_lm import LmSettings, minimize
    path = os.path.join(folder, f"refit_{task}.json")
    if os.path.exists(path):
        return json.load(open(path))
    lo, hi = np.full(len(base), -np.inf), np.full(len(base), np.inf)
    lo[own], hi[own] = lb, ub

    def lm(x):
        try:
            out = ev.full(np.asarray(x, float), names=[])
        except (ValueError, ZeroDivisionError, OverflowError, FloatingPointError) as exc:
            log(f"[cut] evaluation failed: {type(exc).__name__}: {str(exc)[:160]}")
            return None
        return None if out is None else (out[0], out[1], out[2])

    f_start = evaluate_full(base)
    mode["sens"] = True
    try:
        res = minimize(lm, base, lo, hi, np.asarray(own, int), settings=LmSettings(max_evals=150), log=lambda m: log(f"[cut] {m}"))
    finally:
        mode["sens"] = False
    if not math.isfinite(res.f):
        raise RuntimeError(f"draw {task}: no evaluable point in the refit")
    x = np.asarray(res.x, float)
    held_moved = np.max(np.abs(np.delete(x, own) - np.delete(base, own))) if len(own) < len(x) else 0.0
    if held_moved > 0:
        raise RuntimeError(f"draw {task}: a held value moved during the refit")
    f_end = evaluate_full(x)
    rec = {"task": task, "x": x[own].tolist(), "f": None if f_end is None else float(f_end[0]), "f_start": None if f_start is None else float(f_start[0]),
           "verdict": str(res.verdict), "evals": int(res.evals), "at_bound": [i for j, i in enumerate(own) if min(x[i] - lb[j], ub[j] - x[i]) < 1e-6]}
    tmp = f"{path}.{os.getpid()}.tmp"
    json.dump(rec, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
    return rec


def stage_sample_cut(opt, provider, names, lb, ub, scales, xb, store_dir, meta, log, I):
    """One draw of a cut: hold it, refit the sampled parameters, then run the chain from the refit. The task's index is the draw's (the control is the last)."""
    folder = out_dir(opt)
    names, scales = [str(n) for n in names], [str(s) for s in scales]
    task = opt.get("chain")
    task = int(task) if task is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    if not 0 <= task < int(I["chains"]):
        raise RuntimeError(f"draw {task}: the run has {int(I['chains'])} draws and the control")
    if names != [str(n) for n in I["joint_names"]]:
        raise RuntimeError(f"{folder}/init.npz was built for other parameters")
    D, own, fixed = cut_split(str(I["draws"]), opt.get("problem"), names)
    if [names[i] for i in own] != [str(n) for n in I["names"]] or fixed != [str(n) for n in I["fixed"]]:
        raise RuntimeError(f"{folder}/init.npz: the split into sampled, held and fixed parameters is not the one the run was started with")
    held = Cut.held_values(D["draws"][task])
    base = Cut.held_vector(names, scales, np.asarray(xb, float), held)
    base[own] = I["x_hat"]
    evaluate, ev, mode = build_evaluator(opt, provider, scales, log=log)
    mode["only"] = Cut.own_sensitivities(mode["sims"], names, scales, base, own)

    def full(x):
        return evaluate(np.asarray(x, float))

    lbo, ubo = np.asarray(I["lb"], float), np.asarray(I["ub"], float)
    rec = refit_draw(full, ev, mode, base, own, lbo, ubo, task, folder, log)
    log(f"[cut] draw {task}{' (the control)' if D['draws'][task].get('control') else ''}: refit f {_num(rec['f'])} from {_num(rec['f_start'])}, {rec['verdict']}, {rec['evals']} evaluations"
        + (f", at a bound: {', '.join(names[i] for i in rec['at_bound'])}" if rec["at_bound"] else ""))
    x_opt = np.asarray(rec["x"], float)

    def evaluate_own(y):
        x = base.copy()
        x[own] = y
        return full(x)

    here = evaluate_own(x_opt)
    if here is None or abs(float(here[0]) - float(rec["f"])) > 1e-2:
        raise RuntimeError(f"f at the refit optimum differs from the refit's own value ({here!r} against {rec['f']}): the objective is not the one the refit used")
    measures = [str(m) for m in I["measures"]]
    log_prior = S.measure_log_prior(I["scales"], measures)
    steps = int(opt.get("steps", 2000))
    x_start = x_opt
    spread = float(opt.get("start_spread") or 0.0)
    if spread > 0:                                         # overdispersed starts (a test of mixing): a fixed function of the run's seed and the task, so a requeued task starts where it did
        x_start = S.starts_from_proposal(x_opt, I["L"], 1, lbo, ubo, seed=[int(I["seed"]), task, 7], spread=spread)[0]
        log(f"[cut] draw {task}: the chain starts {spread} proposal standard deviations from the refit")
    added = S.run_chain(evaluate_own, os.path.join(folder, f"chain_{task}.jsonl"), task, x_start, I["L"], lbo, ubo, steps, burn=int(I["burn"]), seed=int(I["seed"]), log=log, log_prior=log_prior)
    log(f"[cut] draw {task}: {added} step(s) added, {steps} asked for")
    return {"f0": float(I["f0"])}


STAGE_FUNCS = {"init": stage_init, "sample": stage_sample}


def seed_floors(store_dir, src, log):
    """``--sample-floors FILE``: a joint problem has a store of its own, with no profile to take frozen floors from, and floors calibrated afresh would be another likelihood. This
    gives the store the floors of the problem it continues (the downstream fit's own profile store). An existing ``floors.pkl`` is kept: the first task's wins, as everywhere."""
    if not src:
        return
    import shutil
    dst = os.path.join(store_dir, "floors.pkl")
    if os.path.exists(dst):
        return
    if not os.path.exists(src):
        raise RuntimeError(f"--sample-floors {src}: no such file (refusing to calibrate other floors)")
    os.makedirs(store_dir, exist_ok=True)
    tmp = f"{dst}.{os.getpid()}.tmp"
    shutil.copyfile(src, tmp)
    try:
        os.link(tmp, dst)
    except FileExistsError:
        pass
    finally:
        os.remove(tmp)
    log(f"[cut] floors.pkl taken from {src}")


def run_in_profile_stage(provider, names, bounds, scales, res_x, store_dir, fit_method=None, log=print):
    """What ``Optimize._run_amici_profile_stage`` calls instead of ``Profile_amici.run`` under ``--sample``: the anchor and the frozen floors are the profile's."""
    from pyantigen.engine import Prediction_exact as PX
    from pyantigen.engine import Profile_amici as PA
    opt = read_options()
    lb, ub = PX._bounds(bounds)
    xb = np.asarray(res_x, float)
    seed_floors(store_dir, opt.get("floors"), log)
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
    if "cut" in I:
        return collect_cut(folder, I, names, files, int(I["burn"]) if burn is None else int(burn), upto)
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


def collect_cut(folder, I, names, files, burn, upto=None):
    """The summary of a cut run. Its chains sample different conditional posteriors, so R-hat across them is not a diagnostic and none is reported: the posterior is the pool of the
    draws of all chains (mean and 2.5/97.5 percentiles), and each chain is diagnosed alone -- the worst split R-hat and the least bulk ESS over the draws -- beside the refits."""
    # the control holds the upstream block at its optimum: it checks the joint problem and is not a draw of the upstream posterior, so it is left out of the pool and the diagnostics
    D = json.load(open(str(I["draws"])))["draws"]
    ctl = [t for t, d in enumerate(D) if d.get("control")]
    if len(D) != len(files):
        raise RuntimeError(f"{folder}: the draws file has {len(D)} draws and the run {len(files)} chains")
    pooled = [p for t, p in enumerate(files) if t not in ctl]
    X, G, n = S.draws(pooled, burn=burn, upto=upto)
    pool = lambda a: {"mean": float(a.mean()), "q2.5": float(np.quantile(a, 0.025)), "q97.5": float(np.quantile(a, 0.975))}
    out = {"cut": True, "chains": len(files), "draws": len(pooled), "control": ctl, "steps_per_chain": n, "burn": burn, "draws_kept": int(X.shape[0] * X.shape[1]),
           "parameters": {str(nm): pool(X[:, :, i]) for i, nm in enumerate(names)}, "targets": {k: pool(v) for k, v in G.items()}}
    recs = [S.read_chain(p) for p in pooled]
    after = [[r for r in c if r["step"] >= burn] for c in recs]
    kept = sum(len(c) for c in after)
    out["acceptance_after_burn"] = (sum(r["accepted"] for c in after for r in c) / kept) if kept else math.nan
    out["outside"] = sum(r["outcome"] == "outside" for c in after for r in c)
    out["failed"] = sum(r["outcome"] == "failed" for c in after for r in c)
    diag = Cut.per_draw_diagnostics(pooled, names, burn, upto)
    for nm, d in diag.items():
        out["parameters"][nm].update(d)
    out["rhat_max"] = max((d["rhat_worst"] for d in diag.values() if math.isfinite(d["rhat_worst"])), default=math.nan)
    out["optimum"] = {n_: float(v) for n_, v in zip(names, I["x_hat"])}
    out["f0"] = float(I["f0"])
    measures = [str(m) for m in I["measures"]] if "measures" in I else ["log"] * len(names)
    out["prior"] = {n_: {"measure": m, "lb": float(a), "ub": float(b)} for n_, m, a, b in zip(names, measures, I["lb"], I["ub"])}
    refits = []
    for t in range(len(files)):
        rp = os.path.join(folder, f"refit_{t}.json")
        if os.path.exists(rp):
            refits.append(json.load(open(rp)))
    joint = [str(n_) for n_ in I["joint_names"]]
    bound = {}
    for r in refits:
        for i in r["at_bound"]:
            bound[joint[i]] = bound.get(joint[i], 0) + 1
    verdicts = {}
    for r in refits:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
    # a draw's cost is how much worse its refit ends than the control's (the upstream optimum)
    # a refit whose objective could not be evaluated (at its start or its end) has no f: it is counted and left out of the figures that need one
    has = lambda r: r.get("f") is not None
    drops = [r["f_start"] - r["f"] for r in refits if has(r) and r.get("f_start") is not None]
    cost = ([r["f"] - refits[ctl[0]]["f"] for t, r in enumerate(refits) if t not in ctl and has(r)]) if len(refits) == len(files) and len(ctl) == 1 and has(refits[ctl[0]]) else []
    out["refits"] = {"done": len(refits), "verdicts": verdicts, "at_bound": bound, "without_f": sum(not has(r) for r in refits),
                     "f_drop_median": float(np.median(drops)) if drops else math.nan,
                     "cost_median": float(np.median(cost)) if cost else math.nan,
                     "cost_max": float(np.max(cost)) if cost else math.nan}
    json.dump(out, open(os.path.join(folder, "summary.json"), "w"), indent=1)
    with open(os.path.join(folder, "parameters.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["kind", "name", "optimum", "mean", "q2.5", "q97.5", "rhat_within_worst", "ess_bulk_min", "ess_bulk_median"])
        for kind, rows in (("parameter", out["parameters"]), ("target", out["targets"])):
            for n_, v in rows.items():
                wr.writerow([kind, n_, out["optimum"].get(n_, ""), v["mean"], v["q2.5"], v["q97.5"], round(v["rhat_worst"], 4) if "rhat_worst" in v else "",
                             round(v["ess_bulk_min"], 0) if "ess_bulk_min" in v else "", round(v["ess_bulk_median"], 0) if "ess_bulk_median" in v else ""])
    return out


def draws_command(argv):
    """``draws OUT.json --n N --seed S --block NAME=RUN_FOLDER [--block NAME=like:DRAWS.json[:BLOCK]]``: the draws file of a cut (:func:`pyantigen.engine.Sampling_cut.make_draws`)."""
    if len(argv) < 1 or argv[0].startswith("--"):
        raise SystemExit("usage: python -m pyantigen.engine.Sampling_run draws OUT.json --n N [--seed S] --block NAME=RUN_FOLDER [--block NAME=like:DRAWS.json[:BLOCK]]")
    path, n, seed, blocks = argv[0], None, SEED, []
    for a in argv[1:]:
        if a.startswith("--n="):
            n = int(a.split("=", 1)[1])
        elif a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--block="):
            name, _, src = a[len("--block="):].partition("=")
            if not name or not src:
                raise SystemExit(f"{a}: --block=NAME=RUN_FOLDER or --block=NAME=like:DRAWS.json[:BLOCK]")
            if src.startswith("like:"):
                like, _, blk = src[5:].partition(":")
                blocks.append({"name": name, "like": like, **({"block": blk} if blk else {})})
            else:
                blocks.append({"name": name, "run": src})
        else:
            raise SystemExit(f"{a}: not an option of draws")
    if n is None or n < 1 or not blocks:
        raise SystemExit("draws needs --n=N (at least 1) and at least one --block")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: a draws file is the record of what the run held, not to be written over")
    D = Cut.make_draws(blocks, n, seed)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(D, open(path, "w"), indent=1)
    print(f"[cut] {n} draws and the control, {len(blocks)} block(s): {', '.join(b['name'] for b in blocks)} -> {path}")


def members_command(argv):
    """``members OUT.json --run=RUN_FOLDER --n=N [--seed=S] [--burn=B]``: a members file (kind ``chain``) of *N* draws of a finished run, for ``Prediction``.

    Draw *k* is the one :func:`pyantigen.engine.Sampling_cut.pick_state` takes (chain ``k mod C``, a uniformly random post-burn state of it, from ``default_rng([seed, k])``), so the
    same seed over the same run is the same draws as a cut's. Member 0 is the run's optimum; a prediction with ``"optimum": "hook"`` replaces it with the project's own."""
    from pyantigen.engine import Prediction_members as PM
    if len(argv) < 1 or argv[0].startswith("--"):
        raise SystemExit("usage: python -m pyantigen.engine.Sampling_run members OUT.json --run=RUN_FOLDER --n=N [--seed=S] [--burn=B]")
    path, run, n, seed, burn = argv[0], None, None, SEED, None
    for a in argv[1:]:
        if a.startswith("--run="):
            run = a.split("=", 1)[1]
        elif a.startswith("--n="):
            n = int(a.split("=", 1)[1])
        elif a.startswith("--seed="):
            seed = int(a.split("=", 1)[1])
        elif a.startswith("--burn="):
            burn = int(a.split("=", 1)[1])
        else:
            raise SystemExit(f"{a}: not an option of members")
    if run is None or n is None or n < 1:
        raise SystemExit("members needs --run=RUN_FOLDER and --n=N (at least 1)")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: a members file is the record of what was predicted, not to be written over")
    I = Cut.load_init(run)
    names, scales = I["names"], I["scales"]
    burn = int(I["burn"]) if burn is None else burn
    to_scale = ["log10" if sc == "log10" else "lin" for sc in scales]
    members = [PM.member(0, {nm: Cut.natural(float(x), sc) for nm, x, sc in zip(names, I["x_hat"], scales)}, "optimum of the run")]
    for k in range(n):
        c, i, f, x = Cut.pick_state(run, k, seed, burn)
        members.append(PM.member(1 + k, {nm: Cut.natural(float(v), sc) for nm, v, sc in zip(names, x, scales)}, f"chain {c} step {i}", chain=c, step=i, f=f))
    data = PM.make("chain", names, to_scale, members, source={"path": os.path.abspath(run), "sha256": PM.file_sha256(os.path.join(run, "init.npz"))},
                   selection={"rule": "uniformly random post-burn state, chain k mod C", "seed": seed, "n": n, "burn": burn})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    PM.write(path, data)
    print(f"[members] {n} draws of {run} (seed {seed}, burn {burn}) and its optimum -> {path}")


def _num(v, fmt=".6f"):
    """A number for a log line, or ``None`` as the word (a refit whose objective could not be evaluated has no f)."""
    return "None" if v is None else format(float(v), fmt)


def collect_options(args, allowed=("burn", "upto")):
    """``{"burn": N, "upto": N}`` from ``--burn N`` or ``--burn=N`` (and the same for ``--upto``); anything else is an error, not ignored."""
    out, it = {}, iter(args)
    for a in it:
        name, eq, val = a.partition("=")
        if not name.startswith("--") or name[2:] not in allowed:
            raise SystemExit(f"{a}: not an option of collect (--burn N, --upto N)")
        if not eq:
            val = next(it, None)
        try:
            out[name[2:]] = int(val)
        except (TypeError, ValueError):
            raise SystemExit(f"{name} needs a whole number, not {val!r}")
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "draws":
        return draws_command(argv[1:])
    if argv and argv[0] == "members":
        return members_command(argv[1:])
    if len(argv) < 2 or argv[0] != "collect":
        raise SystemExit("usage: python -m pyantigen.engine.Sampling_run collect DIR [--burn N] [--upto N]  |  draws OUT.json --n=N --block=NAME=RUN ...  |  members OUT.json --run=RUN --n=N")
    folder = argv[1]
    kw = collect_options(argv[2:])
    out = collect(folder, **kw)
    if out.get("cut"):
        print(f"[cut] {out['draws']} draws and the control, {out['steps_per_chain']} steps each, burn {out['burn']}, {out['draws_kept']} draws kept; acceptance after burn "
              f"{out['acceptance_after_burn']:.3f}, {out['outside']} outside the bounds, {out['failed']} failed; worst within-chain split R-hat {out['rhat_max']:.4f} -> {folder}/summary.json")
        r = out["refits"]
        print(f"    refits: {r['done']} done, {r['verdicts']}, median drop in f by the refit {r['f_drop_median']:.3f}; cost of a draw over the control's refit: median {r['cost_median']:.3f}, max {r['cost_max']:.3f}; at a bound: {r['at_bound'] or 'none'}")
        return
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
