"""``Model_run.py --predict ensemble``: the stages of the profile-ensemble prediction band (method and caveats in ``Prediction_ensemble``).

The stages, in the order they are run. Options carry the prefix ``--predict-`` so they cannot collide with a project's own:

    members     --predict-store <profile store> --predict-out members.json [--predict-level 1.9207]
                the parameter vectors of the profile points inside the level, the optimum first
    run         --simulate KEY --predict-members members.json --predict-out <dir> [--predict-task I --predict-ntasks N] [--predict-only 0:1]
                simulate KEY once per member (this task's share: members I, I+N, ...), record the lines of its plot function as <dir>/member_<id>.npz;
                a member whose file exists and was made from the same values, figure, model and code is skipped, so a requeued task continues; one that was not is an error
    band        --predict-out <dir> --predict-band band.npz [--predict-members members.json] [--predict-reduce minmax|percentile[:LO:HI]]
                the band over the members' lines, with the growth of the band as members are added; also <band>.notes.json (annotation ranges). With the members file
                every member must have its file, made from the values the file has
    plot        --simulate KEY --predict-band band.npz [--predict-note TEXT|none] [--predict-edges M0:M1|all] [--predict-tree NAME]
                simulate KEY once and draw the bands behind the lines of its plot function (in a private results tree)
    fdmembers   --predict-store <profile store> --predict-out fd_members.json [--predict-delta 0.01]
    delta       --predict-fd-dir <dir of the fd members' files> --predict-fim <store>/fim/fim.npz --predict-band band.npz [--predict-out delta.npz]
                the delta-method band (Fisher information and central differences) and its comparison with the ensemble band
    opensides   --predict-members members.json --predict-out <dir> --predict-band band.npz
                do the curves still move toward the end of each open profile side?

A member is simulated on RoadRunner, the solver the figures are drawn with, and its parameter vector is applied as the fit applies it
(``Model_simulate.run_simulation(member=...)``). The vectors come from an AMICI profile; the difference between the solvers is not part of the band.

An optional ``Modules/Predict_hooks.py`` of the project may define, every name optional:

    prepare_tree(root, stage)        called with the private results tree before anything is simulated in it (stage is 'run' or 'plot')
    member_values(member, label, replicate) -> dict
                                     the parameter vector applied to that replicate, when it is not ``member['values']``: leave out a parameter the replicate pins
                                     on purpose (an arm that is not fitted) or that the project consumes itself; an empty dict leaves the replicate as built
    before_member(member) -> dict    run before a member is simulated; the arrays returned are saved into its file
    after_member(member, root) -> dict
                                     run when the member's figure has been drawn, with its results tree: read what the plot function wrote there (a csv the next member
                                     overwrites); the arrays returned are saved into the member's file, which is written only then
    after_band(files, band_path)     after the band is written; *files* maps member id to file
    before_plot(band_path)           before the plot stage simulates

Lists in options use ':' or ';' because a ',' is split by the job systems that pass options through an environment list.

``--predict exact`` is a different command: the exact prediction profile likelihood of the targets the project declares (``exact_targets(problem)`` in the same hooks module), run inside the
AMICI profile stage (``--optimize PROBLEM --backend amici --diagnostics PROFILE_ONLY``) with ``--predict-stage audit|solve``. ``check_arguments`` validates it and hands its options to the stage
through the environment; the work is in ``Prediction_exact``.
"""
import importlib
import json
import os
import re

import numpy as np

from pyantigen.engine import Prediction_ensemble as PE
from pyantigen.engine import Prediction_members as PM
from pyantigen.engine import Prediction_record as PRec
from pyantigen.engine import Prediction_stamp as PS

STAGES = ("members", "run", "band", "plot", "fdmembers", "delta", "opensides")
EXACT_STAGES = ("audit", "solve")      # --predict exact: they run inside the AMICI profile stage (Prediction_exact); 'collect' is file-only: python -m pyantigen.engine.Prediction_exact collect DIR
OFFCENTER_TOL = 1e-6     # a drawn line further than this (as a share of the optimum curve's range) from the band's optimum is reported
TREE_LINKS = ("antimony_models", "antimony_modules", "data", "generated", "pyantigen_settings.json")     # what a private results tree shares with the project's
TREE_DIRS = ("results", "SBML_models", "compiled_models")                                                 # what it has of its own


def add_arguments(parser):
    """Add ``--predict`` and its options to a project's ``Model_run.py`` parser."""
    parser.add_argument("--predict", choices=["none", "ensemble", "exact"], default="none",
                        help="Prediction bands from a stored profile (default none). 'ensemble': the profile ensemble, see --predict-stage. "
                             "'exact': the exact prediction profile likelihood of the targets the project declares, with --optimize --backend amici --diagnostics PROFILE_ONLY, "
                             "see --predict-stage audit|solve and docs/PREDICTION.md.")
    s = parser.add_argument_group("--sample (MCMC on the posterior of the fit, pyantigen.engine.Sampling)")
    s.add_argument("--sample", choices=["init", "sample"], help="run the sampler in place of the profile walk, with --optimize PROBLEM --backend amici --diagnostics PROFILE_ONLY: "
                   "'init' writes the proposal and the starts, 'sample' runs one chain (the array task's index, or --sample-chain)")
    s.add_argument("--sample-run", default="mcmc", help="the run's folder under results/sampling/PROBLEM (default mcmc)")
    s.add_argument("--sample-dir", default="", help="the run's folder, given whole (overrides --sample-run)")
    s.add_argument("--sample-from", default="", help="init: take the proposal from this finished run's draws and start at its chains' last states, with another seed")
    s.add_argument("--sample-chains", type=int, default=16, help="init: how many chains the run has (default 16)")
    s.add_argument("--sample-steps", type=int, default=2000, help="sample: the length asked for; run it again with a larger one to extend (default 2000)")
    s.add_argument("--sample-burn", type=int, default=None, help="init: the adapting steps, discarded by the diagnostics (default 500)")
    s.add_argument("--sample-seed", type=int, default=None, help="init: the seed of the run (default 20261220)")
    s.add_argument("--sample-spread", type=float, default=2.0, help="init: how many proposal standard deviations wide the starts are (default 2)")
    s.add_argument("--sample-start-spread", type=float, default=0.0, help="a cut's sample: start the chain this many proposal standard deviations from its refit instead of at it (default 0); "
                   "with several tasks holding the same draw, overdispersed starts show whether one chain per draw has mixed")
    s.add_argument("--sample-chain", type=int, default=None, help="sample: which chain, when there is no array task")
    s.add_argument("--sample-draws", default="", help="a cut: the draws file (python -m pyantigen.engine.Sampling_run draws ...); the problem is the joint one, and the run has one chain per draw "
                   "(the control last), each task refitting its draw and then sampling from the refit")
    s.add_argument("--sample-floors", default="", help="init/sample: take this floors.pkl as the store's frozen floors (a joint problem has no profile of its own to take them from)")
    s.add_argument("--sample-no-targets", action="store_true", help="sample: do not evaluate the project's exact targets along the chain (parameters only)")
    g = parser.add_argument_group("--predict ensemble")
    g.add_argument("--predict-stage", choices=STAGES + EXACT_STAGES, help="which stage (required with --predict ensemble or exact)")
    g.add_argument("--predict-store", help="members, fdmembers: the profile store folder (holds meta.json)")
    g.add_argument("--predict-members", help="run, opensides: the members file; band: the same file, to check that every member has been simulated, with its values")
    g.add_argument("--predict-out", help="members, fdmembers: the file written; run, band, opensides: the folder of member files; delta: the delta band file")
    g.add_argument("--predict-band", help="band: the band file written; plot, delta, opensides: the ensemble band file read")
    g.add_argument("--predict-task", type=int, default=0, help="run: this task's index (members I, I+N, ...)")
    g.add_argument("--predict-ntasks", type=int, default=1, help="run: the number of tasks")
    g.add_argument("--predict-only", default="", help="run: only these member ids, ':' separated (a trial)")
    g.add_argument("--predict-level", type=float, default=PE.LEVEL, help="members: the dnll level (default chi2(1, 0.95)/2 = 1.9207)")
    g.add_argument("--predict-tree", default="predict", help="run, plot: name of the ensemble's folder under <results>/predict/; the run tasks use <name>/task_<N>, the plot <name>/plot (a name containing / is used as given for the plot)")
    g.add_argument("--predict-note", default="", help="plot: the footnote under the figure (default: the ensemble's sentence; 'none': no footnote, so the figure keeps its own size)")
    g.add_argument("--predict-edges", default="", help="plot: axes prefixes (M0:M1) whose bands also get two very thin edge lines (white on a dark curve, black on a light one); 'all' gives every band two white edge lines")
    g.add_argument("--predict-reduce", default="", help="band: 'minmax' (the envelope, the optimum included) or 'percentile[:LO:HI]' (pointwise quantiles of the draws, default 0.025:0.975, the "
                   "optimum left out). Default: percentile for members of kind chain or cut, minmax for the others")
    g.add_argument("--predict-allow", default="", help="run, band, delta, opensides: accept member files that would be refused, ':' separated: 'partial' (members without a file), 'unstamped' (files made "
                   "before they recorded what they were made from), 'mixed' (files of more than one version of the model or of the project's Modules)")
    g.add_argument("--predict-delta", type=float, default=0.01, help="fdmembers, delta: the finite-difference step in optimizer space")
    g.add_argument("--predict-fd-dir", help="delta: the folder of the finite-difference members' files")
    g.add_argument("--predict-fim", help="delta: <store>/fim/fim.npz")
    x = parser.add_argument_group("--predict exact")
    x.add_argument("--predict-target", help="solve: the name of the target (a name the project's exact_targets returns); audit: only the targets whose name starts with it")
    x.add_argument("--predict-side", choices=["up", "down"], default="up", help="solve: the side of the interval to find (default up)")
    x.add_argument("--predict-method", choices=["auto", "seeded", "walk"], default="auto", help="solve: 'seeded' starts from the ensemble's extreme member (--predict-members, --predict-out), "
                   "'walk' from the optimum by doubling steps; auto (default) is seeded when --predict-members is given")
    x.add_argument("--predict-exact-dir", help="audit, solve: the folder the results are written to (default results/predict_exact/<problem>)")
    x.add_argument("--predict-audit-step", type=float, default=0.01, help="audit: the finite-difference step of check V2 in optimizer space (decades for a log10 parameter)")
    return parser


def check_arguments(args, parser, simulate_keys=None):
    """Argument errors for ``--predict ensemble``, ``--predict exact`` and ``--sample`` as ``parser.error`` messages (the caller passes its parser)."""
    if getattr(args, "sample", None):
        return _check_sample(args, parser)
    if args.predict == "exact":
        return _check_exact(args, parser)
    if args.predict != "ensemble":
        return
    if not args.predict_stage:
        parser.error("--predict ensemble needs --predict-stage " + "|".join(STAGES))
    need = {"members": ("predict_store", "predict_out"), "run": ("simulate", "predict_members", "predict_out"), "band": ("predict_out", "predict_band"),
            "plot": ("simulate", "predict_band"), "fdmembers": ("predict_store", "predict_out"), "delta": ("predict_fd_dir", "predict_fim", "predict_band"),
            "opensides": ("predict_members", "predict_out", "predict_band")}[args.predict_stage]
    missing = ["--" + n.replace("_", "-") for n in need if not getattr(args, n, None)]
    if missing:
        parser.error(f"--predict-stage {args.predict_stage} needs " + ", ".join(missing))
    try:
        PS.parse_allow(args.predict_allow)
        if args.predict_reduce:
            PE.parse_reduce(args.predict_reduce)
    except ValueError as exc:
        parser.error(str(exc))
    if args.optimize:
        parser.error("--predict ensemble does not run with --optimize")
    if getattr(args, "backend", None) == "amici":
        parser.error("--predict ensemble simulates on RoadRunner, the solver the figures are drawn with; --backend amici does not apply")


def _check_sample(args, parser):
    """Argument errors for ``--sample``, and the options the AMICI profile stage reads (``Sampling_run``) put in the environment: like ``--predict exact`` it is a profile stage
    that runs something else in place of the walk, so it needs the profile command's own flags and the profile's fixed sigma floors."""
    import pyantigen.engine.Sampling_run as SR
    if args.sample not in SR.STAGES:
        parser.error("--sample takes " + "|".join(SR.STAGES) + " (the diagnostics are python -m pyantigen.engine.Sampling_run collect DIR)")
    if not args.optimize or getattr(args, "backend", None) != "amici":
        parser.error("--sample runs inside the AMICI profile stage: give --optimize PROBLEM --backend amici --diagnostics PROFILE_ONLY")
    if "PROFILE" not in (getattr(args, "diagnostics", "") or "").upper():
        parser.error("--sample needs a profile diagnostics preset (--diagnostics PROFILE_ONLY)")
    if args.predict != "none":
        parser.error("--sample does not run with --predict")
    if args.sample_steps < 1 or args.sample_chains < 2:
        parser.error("--sample-steps must be at least 1 and --sample-chains at least 2 (R-hat compares chains with each other)")
    os.environ[SR.ENV_OPTIONS] = json.dumps({
        "stage": args.sample, "problem": args.optimize, "run": args.sample_run, "from": args.sample_from or None, "dir": os.path.abspath(args.sample_dir) if args.sample_dir else None,
        "chains": args.sample_chains, "steps": args.sample_steps, "burn": args.sample_burn, "seed": args.sample_seed, "spread": args.sample_spread, "start_spread": args.sample_start_spread,
        "chain": args.sample_chain, "targets": not args.sample_no_targets,
        "draws": os.path.abspath(args.sample_draws) if args.sample_draws else None, "floors": os.path.abspath(args.sample_floors) if args.sample_floors else None})
    os.environ[SR.ENV_ACTIVE] = "1"
    os.environ.setdefault("PYANTIGEN_SIGMA_FLOOR", "fixed")
    os.environ.setdefault("PYANTIGEN_SKIP_WALD", "1")
    os.environ.setdefault("PYANTIGEN_PROFILE_STORE_TAG", SR.DEFAULT_TAG)   # the chains' own store, with the profile's floors: it never writes into the profile's


def _check_exact(args, parser):
    """Argument errors for ``--predict exact``, and the options the AMICI profile stage reads (``Prediction_exact``) put in the environment: the stage is a profile stage that runs the
    exact PPL instead of the walk, so it needs the profile command's own flags and the profile's fixed sigma floors."""
    if args.predict_stage not in EXACT_STAGES:
        parser.error("--predict exact needs --predict-stage " + "|".join(EXACT_STAGES) + " (the table of the results is python -m pyantigen.engine.Prediction_exact collect DIR)")
    if not args.optimize or getattr(args, "backend", None) != "amici":
        parser.error("--predict exact runs inside the AMICI profile stage: give --optimize PROBLEM --backend amici --diagnostics PROFILE_ONLY")
    if "PROFILE" not in (getattr(args, "diagnostics", "") or "").upper():
        parser.error("--predict exact needs a profile diagnostics preset (--diagnostics PROFILE_ONLY)")
    if args.predict_stage == "solve" and not args.predict_target:
        parser.error("--predict-stage solve needs --predict-target")
    if args.predict_method == "seeded" and not (args.predict_members and args.predict_out):
        parser.error("--predict-method seeded needs --predict-members and --predict-out (the ensemble's members file and the folder of its member files)")
    import pyantigen.engine.Prediction_exact as PX
    os.environ[PX.ENV_OPTIONS] = json.dumps({
        "stage": args.predict_stage, "problem": args.optimize, "target": args.predict_target, "side": args.predict_side,
        "method": None if args.predict_method == "auto" else args.predict_method,
        "members": os.path.abspath(args.predict_members) if args.predict_members else None, "files": os.path.abspath(args.predict_out) if args.predict_out else None,
        "level": args.predict_level, "exact_dir": os.path.abspath(args.predict_exact_dir) if args.predict_exact_dir else None, "audit_step": args.predict_audit_step})
    os.environ["PYANTIGEN_PREDICT_EXACT_ACTIVE"] = "1"
    os.environ.setdefault("PYANTIGEN_SIGMA_FLOOR", "fixed")       # the AMICI profile's residual form needs every sigma known
    os.environ.setdefault("PYANTIGEN_SKIP_WALD", "1")
    os.environ.setdefault("PYANTIGEN_PROFILE_STORE_TAG", PX.DEFAULT_TAG)    # the exact PPL's own store: it never writes into the profile's


def project_hooks():
    """The project's ``Modules.Predict_hooks`` if it has one, else None. Only that module's absence is tolerated: an error inside it is raised."""
    try:
        return importlib.import_module("Modules.Predict_hooks")
    except ModuleNotFoundError as exc:
        if exc.name in ("Modules.Predict_hooks", "Modules"):
            return None
        raise


def _call(hooks, name, *args):
    """The project hook *name* called with *args* (its result), or None when the project has no hooks module or the hook."""
    fn = getattr(hooks, name, None) if hooks is not None else None
    return fn(*args) if fn is not None else None


def _values_for(hooks, member):
    """The *member* argument of ``setup_simulation`` for one member: its vector for every replicate, or the project's per-replicate choice (``member_values``)."""
    fn = getattr(hooks, "member_values", None) if hooks is not None else None
    if fn is None:
        return member["values"]
    return lambda label, replicate: fn(member, label, replicate)


def tree_name(tree, stage, task=0):
    """The folder under ``results/predict`` of one stage's private tree, so that everything of one ensemble is in one folder: the run tasks are ``<tree>/task_<N>`` and the
    plot is ``<tree>/plot``. A plot tree whose name has its own ``/`` is taken as given (``key/plot_edges`` for a second drawing of the same band)."""
    if stage == "run":
        return f"{tree}/task_{task}"
    return tree if "/" in tree else f"{tree}/plot"


def private_tree(repo_root, name, base=None):
    """A results tree of its own, ``<base>/<name>`` (*base* is ``<repo_root>/results/predict`` when it is not given), that shares the project's models and data by links, so a plot function's side files
    (csv, caches) do not touch the project's results. Returns its root. The ``generated`` folder is shared, so tasks run at the same time write the same events text to it."""
    repo_root = os.path.abspath(repo_root)
    root = os.path.join(base or os.path.join(repo_root, "results", "predict"), name)
    os.makedirs(root, exist_ok=True)
    for item in TREE_LINKS:
        src, dst = os.path.join(repo_root, item), os.path.join(root, item)
        if os.path.exists(src) and not os.path.lexists(dst):
            os.symlink(src, dst)
    for d in TREE_DIRS:
        os.makedirs(os.path.join(root, d), exist_ok=True)
    return root


def parse_ids(text):
    return {int(v) for v in re.split(r"[,:;]", text or "") if v.strip()}


# ---------------------------------------------------------------------------------------------- stages
def _store_source(store):
    return {"path": os.path.abspath(store), "kind": "profile store", "sha256": PM.file_sha256(*PE.store_files(store))}


def profile_members(store, level=PE.LEVEL):
    """The members file (a dict) of a profile store: the optimum and the stored points with dnll <= *level*."""
    names, scales, optimum, by_side = PE.read_store(store)
    return PM.from_records("profile", names, scales, PE.extract_members(by_side, names, scales, optimum, level), _store_source(store),
                           {"rule": "profile points with dnll <= level", "level": level})


def stage_members(a):
    data = profile_members(a.predict_store, a.predict_level)
    PM.write(a.predict_out, data)
    members = [PM.flat(m) for m in data["members"]]
    from collections import Counter
    print(f"{len(members)} members (the optimum and {len(members) - 1} profile points with dnll <= {a.predict_level:g}) -> {a.predict_out}")
    print("  by parameter:", dict(Counter(m["param"] for m in members)))
    print(f"  unconverged: {sum(1 for m in members if m['verdict'] != 'converged')}")


def stage_fdmembers(a):
    names, scales, optimum, _ = PE.read_store(a.predict_store)
    members = PE.fd_members(names, scales, optimum, a.predict_delta)
    PM.write(a.predict_out, PM.from_records("fd", names, scales, members, _store_source(a.predict_store), {"rule": "the optimum and +-delta on each parameter", "delta": a.predict_delta}))
    print(f"{len(members)} finite-difference members (the optimum and +-{a.predict_delta:g} on each of {len(names)} parameters) -> {a.predict_out}")


def stage_run(a, experiment_dict, run_settings, hooks):
    from pyantigen.engine.Model_simulate import setup_simulation
    from pyantigen.generate.antimony_utils import load_antimony_files
    data, allow, code = PM.read(a.predict_members), PS.parse_allow(a.predict_allow), PS.code_digest()
    info = {"kind": data["kind"], "n_members": len(data["members"]), "members_sha256": PM.file_sha256(a.predict_members)}

    def model():
        return PS.model_digest(load_antimony_files(run_settings["MODEL_NAME"], run_settings["REPO_ROOT"]))
    at_start = PS.settled(model)
    only = parse_ids(a.predict_only)
    chosen = [m for m in data["members"] if (not only or m["id"] in only)]
    mine = chosen[a.predict_task::a.predict_ntasks]
    os.makedirs(a.predict_out, exist_ok=True)
    stamps = {m["id"]: PS.make(m["values"], a.simulate, at_start, code, **info) for m in mine}
    paths = {m["id"]: os.path.join(a.predict_out, f"member_{m['id']}.npz") for m in mine}
    present = {i for i, p in paths.items() if os.path.exists(p) and PS.reusable(p, stamps[i], allow)}          # checked before anything is simulated
    root = private_tree(run_settings["REPO_ROOT"], tree_name(a.predict_tree, "run", a.predict_task), getattr(a, "predict_work", None))
    _call(hooks, "prepare_tree", root, "run")
    settings = dict(run_settings, REPO_ROOT=root, backend="roadrunner", Verbose=False)
    fig_config = experiment_dict[a.simulate]
    done = 0
    for m in mine:
        if m["id"] in present or (os.path.exists(paths[m["id"]]) and PS.reusable(paths[m["id"]], stamps[m["id"]], allow)):
            continue
        if PS.settled(model, at_start) != at_start:      # the model files are read again for every member, so an edit during the run would split the ensemble in two
            raise PM.MembersError(f"the model files of {run_settings['MODEL_NAME']} changed while this task was running: stopped before member {m['id']}. The members already written are "
                                  f"of the model as it was; run the ensemble from a copy of the project that nothing edits")
        m = PM.flat(m)
        print(f"[ensemble] member {m['id']} ({m['label']}" + ("" if m["dnll"] is None else f", dnll {m['dnll']:.3f}") + ")", flush=True)
        extra = _call(hooks, "before_member", m)
        recorder = PRec.record_member(a.predict_out, m, fig_config["plot"], {**(extra or {}), PS.KEY: PS.array(stamps[m["id"]])},
                                      after=lambda m=m: _call(hooks, "after_member", m, root))
        setup_simulation(settings, dict(fig_config, plot=recorder), member=_values_for(hooks, m))
        done += 1
    print(f"[ensemble] task {a.predict_task}: {done} member(s) run, {len(mine) - done} already present", flush=True)


def stage_band(a, hooks=None):
    by_id = PE.member_files(a.predict_out)
    files = list(by_id.values())
    if not files:
        raise SystemExit(f"no member files in {a.predict_out}")
    said = PS.check(by_id, PM.read(a.predict_members) if a.predict_members else None, PS.parse_allow(a.predict_allow))
    reduce = PE.parse_reduce(a.predict_reduce) if a.predict_reduce else PE.default_reduce(said["kind"])
    if reduce["method"] == "percentile" and said["kind"] in ("profile", "ppl", "fd"):
        print(f"WARNING: percentiles of {said['kind']} members are not a 95% interval: they are points chosen on purpose, not draws. minmax is the band they were made for")
    if reduce["method"] == "minmax" and said["kind"] in PM.DRAW_KINDS:
        print("WARNING: the extremes of posterior draws grow with the number of draws; percentile gives the 95% band")
    band = PE.build_band(files, reduce=reduce)
    n = len(files) - (reduce["method"] == "percentile")
    PE.write_band(band, a.predict_band, {**said, "reduce": reduce, "n": n, "members": PM.file_sha256(a.predict_members) if a.predict_members else None})
    rows = PE.band_table(band)
    how = "minimum and maximum" if reduce["method"] == "minmax" else f"{100 * reduce['q'][0]:g} to {100 * reduce['q'][1]:g} % of {n} draws"
    print(f"{len(files)} member file(s), {len(band)} line(s) recorded, {len(rows)} with a band ({how}) -> {a.predict_band}")
    if reduce["method"] == "percentile" and n * min(reduce["q"][0], 1 - reduce["q"][1]) < 1:
        print(f"WARNING: {n} draws are too few for these quantiles: the limits are set by the one or two most extreme draws")
    bad = [k for k, b in band.items() if b["nonfinite"]]
    if bad:
        print(f"WARNING: {len(bad)} line(s) have values that are not finite in some member (their band has gaps there): {', '.join(bad[:8])}")
    out = sorted(((band[r[0]]["outside"], r[0]) for r in rows if band[r[0]]["outside"] > 0), reverse=True)
    if out:
        print(f"WARNING: the optimum's curve leaves its band on {len(out)} of {len(rows)} line(s), most on {out[0][1]} ({100 * out[0][0]:.0f} % of its times): the draws are centred elsewhere than the optimum")
    print(f"  {'key':8s} {'label':34s} {'max width':>11s} {'line range':>11s} {'relative':>9s}  mean width at half / all members")
    for key, label, w, span, rel, half, full in rows:
        print(f"  {key:8s} {label[:34]:34s} {w:11.4g} {span:11.4g} {100 * rel:8.3f}%  {half:.4g} / {full:.4g}")
    notes = PE.annotation_ranges(files, reduce)
    if notes:
        print(f"{len(notes)} annotation(s) (numbers the plot function writes on the figure), range over the members:")
        for key, v in sorted(notes.items(), key=lambda kv: PE.curve_order(kv[0])):
            print(f"  {key:10s} text {v['label']:>8s}   optimum {v['x0']:9.3f}   range {v['lo']:9.3f} to {v['hi']:9.3f}   ({v['n']} members)")
        json.dump(notes, open(a.predict_band + ".notes.json", "w"), indent=1)
    _call(hooks, "after_band", by_id, a.predict_band)


DEFAULT_PLOT_NOTE = "Shaded: pointwise 95% band from the profile likelihood (parameter sets of the stored profile with dnll <= 1.92; bands narrower than the line are hidden by it)"


def plot_note(text, meta=None):
    """The footnote of the plot stage: *text*, none at all (``None``, so the figure keeps its own size) when it is ``none``, and when it is empty a sentence that says what the band is, from its
    *meta* (``Prediction_ensemble.read_band_meta``; a band without one is taken for a profile's envelope, which is what was made before it was recorded)."""
    text = (text or "").strip()
    if text.lower() == "none":
        return None
    if text:
        return text
    reduce, kind = (meta or {}).get("reduce") or PE.MINMAX, (meta or {}).get("kind")
    if reduce["method"] == "delta":
        return "Shaded: pointwise 95% band by the delta method (bands narrower than the line are hidden by it)"
    what = "posterior draws" if kind in PM.DRAW_KINDS else "parameter sets"
    if reduce["method"] == "percentile":
        return f"Shaded: pointwise {100 * reduce['q'][0]:g} to {100 * reduce['q'][1]:g}% range over {meta['n']} {what} (bands narrower than the line are hidden by it)"
    if kind in PM.DRAW_KINDS:
        return f"Shaded: pointwise range over {meta['n']} {what} (bands narrower than the line are hidden by it)"
    return DEFAULT_PLOT_NOTE


def stage_plot(a, experiment_dict, run_settings, hooks, on_tree=None):
    from pyantigen.engine.Model_simulate import setup_simulation
    band = PE.read_band(a.predict_band)
    meta = PE.read_band_meta(a.predict_band)
    note = plot_note(a.predict_note, meta)
    if meta.get("figure") and meta["figure"] != a.simulate:
        print(f"[ensemble] WARNING: the band was made from members of {meta['figure']}; its lines are matched to those of {a.simulate} by their position only")
    root = private_tree(run_settings["REPO_ROOT"], tree_name(a.predict_tree, "plot"), getattr(a, "predict_work", None))
    _call(hooks, "prepare_tree", root, "plot")
    if on_tree is not None:
        on_tree(root)
    _call(hooks, "before_plot", a.predict_band)
    settings = dict(run_settings, REPO_ROOT=root, backend="roadrunner")
    edges = [v for v in re.split(r"[,:;]", a.predict_edges) if v.strip()]
    with PRec.BandDrawer(band, note=note, edges=edges) as drawer:
        setup_simulation(settings, experiment_dict[a.simulate])
    print(f"[ensemble] {drawer.drawn} band(s) drawn, {drawer.edged} of them with thin edge lines" + ("" if on_tree else f"; figures under {os.path.join(root, 'results')}"))
    off = [(k, d) for k, d in drawer.offcenter if d > OFFCENTER_TOL]
    if off:
        worst = max(off, key=lambda kd: kd[1])
        print(f"[ensemble] WARNING: {len(off)} of {len(drawer.offcenter)} drawn line(s) differ from the optimum curve the band was built around by more than "
              f"{OFFCENTER_TOL:g} of its range (largest: {worst[0]}, {worst[1]:.3g}). The band is about the members' optimum (member 0), so the project's own parameters "
              f"are not that optimum, the plot function draws something that changed since the members were run, or an arm pins a fitted parameter on purpose "
              f"and member_values does not say so (see docs/PREDICTION.md).")


def stage_delta(a):
    fim = np.load(a.predict_fim, allow_pickle=False)
    cov, names = np.asarray(fim["cov"], float), [str(n) for n in fim["names"]]
    files = PE.member_files(a.predict_fd_dir)
    need = set(range(1 + 2 * len(names)))
    if not need <= set(files):
        raise SystemExit(f"{len(need - set(files))} finite-difference member file(s) missing in {a.predict_fd_dir}")
    PS.check(files, allow=PS.parse_allow(a.predict_allow))
    dlt = PE.delta_band(files, len(names), a.predict_delta, cov)
    ens = PE.read_band(a.predict_band)
    with np.load(files[0], allow_pickle=False) as z:
        labels = {k.rsplit(":", 1)[0]: str(z[k]) for k in z.files if k.endswith(":label")}
    for k, v in ens.items():
        v["label"] = labels.get(k, "")
    rows = PE.compare_bands(ens, dlt)
    print(f"delta-method band (central differences +-{a.predict_delta:g}, 95% = 1.96 sd) against the ensemble band, {len(rows)} line(s) with a band; ratio = delta width / ensemble width (max over time)")
    print(f"  {'key':8s} {'label':30s} {'ensemble':>10s} {'delta':>10s} {'ratio':>7s}  {'ens inside delta':>16s}  ensemble width / line range")
    for key, label, we, wd, ratio, inside, rel in rows:
        print(f"  {key:8s} {label[:30]:30s} {we:10.4g} {wd:10.4g} {ratio:7.2f}  {100 * inside:15.0f}%  {100 * rel:.3f}%")
    if a.predict_out:
        PE.write_band(dlt, a.predict_out, {"reduce": {"method": "delta", "z": 1.96}, "kind": "fd", "n": len(names)})
        print(f"delta band written to {a.predict_out}")


def stage_opensides(a):
    data = PM.read(a.predict_members)
    PM.need(data, "the open-side check", ("profile",))
    files = PE.member_files(a.predict_out)
    PS.check(files, data, PS.parse_allow(a.predict_allow) - {"partial"})          # it compares the members at the ends of the sides, so it needs them all
    rows = PE.open_side_check(dict(data, members=[PM.flat(m) for m in data["members"]]), files, PE.read_band(a.predict_band))
    print("open-side plateau check: largest change of a curve between the farthest member of a side and the member at a fraction of the way out, as a share of the line's band width")
    print("  (a share near 0: the curve has stopped moving; near 1: where the box ends still sets the band)")
    print(f"  {'parameter':24s} {'side':5s} {'decades':>8s} {'frac':>5s} {'key':8s} {'label':26s} {'change':>10s} {'band':>10s} {'share':>6s}")
    worst = {}
    for param, side, reach, key, label, frac, change, width, ratio in rows:
        k = (param, side, frac)
        if ratio > worst.get(k, (0,))[0]:
            worst[k] = (ratio, reach, key, label, change, width)
    for (param, side, frac), (ratio, reach, key, label, change, width) in sorted(worst.items(), key=lambda kv: -kv[1][0]):
        print(f"  {param:24s} {side:5s} {reach:8.2f} {frac:5.2f} {key:8s} {label[:26]:26s} {change:10.4g} {width:10.4g} {ratio:6.2f}")
    print("  (worst line of each side and fraction)")


def run_predict(args, experiment_dict, run_settings, on_tree=None):
    """Run the stage ``args.predict_stage``. *experiment_dict* is the project's ``EXPERIMENT_dict``; *run_settings* holds at least ``MODEL_NAME`` and ``REPO_ROOT``. *on_tree(root)* is called by the
    plot stage with its results tree, ready and before anything is drawn in it."""
    try:
        _run_stage(args, experiment_dict, run_settings, on_tree)
    except PM.MembersError as exc:
        raise SystemExit(f"*** STOPPED: {exc}") from None


def _run_stage(args, experiment_dict, run_settings, on_tree=None):
    hooks = project_hooks()
    stage = args.predict_stage
    if stage == "members":
        stage_members(args)
    elif stage == "fdmembers":
        stage_fdmembers(args)
    elif stage == "run":
        stage_run(args, experiment_dict, run_settings, hooks)
    elif stage == "band":
        stage_band(args, hooks)
    elif stage == "plot":
        stage_plot(args, experiment_dict, run_settings, hooks, on_tree)
    elif stage == "delta":
        stage_delta(args)
    elif stage == "opensides":
        stage_opensides(args)
    else:
        raise ValueError(f"unknown stage {stage!r}")
