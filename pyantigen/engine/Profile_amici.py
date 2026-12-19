"""The profile stage on AMICI: the walk / fill / densify protocol with the Levenberg-Marquardt solver.

One *side* is a parameter and a direction. A side is the unit of work and of resumption, so the stage runs either way:

* ``side=None``  every side in turn, in this process (the default; right when there is one job slot);
* ``side=task``  one side, ``task = 2*k + (0 for up | 1 for down)``, so a Slurm array of ``2k`` tasks profiles in parallel.
  ``PYANTIGEN_PROFILE_SIDE`` carries the task id into the run (:func:`side_from_env`).

``PYANTIGEN_PROFILE_MODE`` picks what a run does: ``walk`` (the default), ``pins`` (a fixed grid), ``fim`` (only the Fisher
information at the optimum) or ``collect`` (evaluate nothing: assemble the report from what the sides left, and list the
unfinished ones in ``unfinished.txt``). ``PYANTIGEN_PROFILE_BACKFILL=n`` adds the optional last pass.

Each side writes ``profile_<k>_<dir>.jsonl`` and, as its passes run, ``fill_``, ``dense_``, ``confirm_``, ``recheck_`` and
``backfill_`` files into *store_dir*, a ``.done`` file when a pass finishes, and ``bounds_<k>_<dir>.json`` once it has widened
a nuisance bound, so a killed or timed-out task is relaunched with the same command and continues. ``meta.json`` holds the
optimum the profile is anchored at; a refit that moves it is refused (:func:`check_anchor`). The floors the points were scored
under are written once to ``floors.pkl`` in *store_dir*; every task loads that file, so all sides see one objective and every
record carries the file's stamp. Run again with ``side=None`` after an array: finished sides are skipped, and the traces,
the convergence report and the verdicts are assembled from every side's files.

AMICI solver objects are not thread-safe, which is why this is one side per process and not one thread per side as the
RoadRunner route does.
"""
import dataclasses
import json
import math
import os

import numpy as np

from pyantigen.engine import Profile as PR
from pyantigen.engine import Profile_lm as LM
from pyantigen.engine.Profile_record import curve

SIDE_ENV = "PYANTIGEN_PROFILE_SIDE"
KINDS = ("profile", "pins", "relax", "confirm", "fill", "dense", "recheck", "backfill")
MODE_ENV = "PYANTIGEN_PROFILE_MODE"          # walk (default) | pins | fim | collect (walks nothing: reports what the sides left)
ANCHOR_TOL = 1e-4                            # optimizer-space distance at which a refit is a different anchor
BACKFILL_ENV = "PYANTIGEN_PROFILE_BACKFILL"  # converged points wanted inside the level on each side; 0 turns the last pass off
NO_WIDEN_ENV = "PYANTIGEN_PROFILE_NO_WIDEN"  # comma-separated bounds the walk never widens: name, name:lower or name:upper (also the spec's profile_no_widen)
CONTROLLED_ENV = "PYANTIGEN_PROFILE_CONTROLLED"          # 1: the controlled walk (WalkSettings.controlled: small first hop, PID hop size, points kept going while they improve)
FIRST_HOP_ENV = "PYANTIGEN_PROFILE_FIRST_HOP"            # cap on the walk's first hop, in decades (WalkSettings.first_hop_max)
POINT_EVALS_ENV = "PYANTIGEN_PROFILE_POINT_EVALS"        # evaluations per profile point (WalkSettings.point_max_evals, default 40)
PLATEAU_ENV = "PYANTIGEN_PROFILE_PLATEAU"                # window, in evaluations, of the plateau stop of a profile point (WalkSettings.plateau_window; 0 = off)
PLATEAU_TOL_ENV = "PYANTIGEN_PROFILE_PLATEAU_TOL"        # nats gained in the window below which the point has plateaued (default 0.005)
PLATEAU_PG_ENV = "PYANTIGEN_PROFILE_PLATEAU_PG"          # projected gradient (nats) under which a plateaued point is stalled (default 0.05)
PINS_ENV = "PYANTIGEN_PROFILE_PINS"          # comma-separated relative pins, e.g. 0.1,0.5,2,10
NOISE_FLOOR_ENV = "PYANTIGEN_PROFILE_NOISE_FLOOR"        # "measure" (default), "off", or the projected-gradient floor in nats (WalkSettings.noise_floor)
POLISH_ENV = "PYANTIGEN_PROFILE_POLISH"                  # evaluations of the tighter-tolerance polish of a point that stopped near the noise floor (WalkSettings.polish_evals; 0 = off)
NOISE_SCALE = 0.01                                       # the factor on the AMICI tolerances of the comparison evaluation (noise floor) and of the polish
NOISE_FILE = "noise_floor.json"
FAILURE_VALUE = 1e10


CURVATURE_ENV = "PYANTIGEN_PROFILE_CURVATURE"  # 1: measure the true second derivative at the optimum and use it (WalkSettings.curvature)
CURVATURE_FILE = "curvature.json"
STOP_MARGIN_ENV = "PYANTIGEN_PROFILE_STOP_MARGIN"  # the walk stops once dnll exceeds the level by this (WalkSettings.stop_margin)
NEWTON_TOL_ENV = "PYANTIGEN_PROFILE_NEWTON_TOL"    # WalkSettings.newton_tol


def side_from_env(n_params, env=None):
    """``(k, direction)`` of the side named in ``PYANTIGEN_PROFILE_SIDE``, or None for every side."""
    raw = (os.environ if env is None else env).get(SIDE_ENV)
    if raw is None or str(raw).strip() == "":
        return None
    task = int(raw)
    if not 0 <= task < 2 * n_params:
        raise ValueError(f"{SIDE_ENV}={task}: this problem has {n_params} parameters, so sides are 0..{2 * n_params - 1} "
                         f"(2*k for the upper side of parameter k, 2*k+1 for the lower)")
    return task // 2, (1 if task % 2 == 0 else -1)


def settings_from_spec(declared):
    """A :class:`WalkSettings` from the spec's ``standard["profile_walk"]`` dict: any field of it, by name (``{"first_hop_max": 0.15, "plateau_window": 20}``).

    The environment variables (:func:`settings_from_env`) override what the spec says. An unknown name is an error.
    """
    st = PR.WalkSettings()
    known = {f.name for f in dataclasses.fields(PR.WalkSettings)}
    unknown = sorted(set(declared or {}) - known)
    if unknown:
        raise ValueError(f"profile_walk: unknown setting(s) {unknown}; expected a subset of {sorted(known)}")
    for name, value in (declared or {}).items():
        setattr(st, name, tuple(value) if name in ("pins", "no_widen") else value)
    return st


def settings_from_env(env=None, declared=None):
    """``(mode, WalkSettings)`` from the spec's *declared* ``profile_walk`` (:func:`settings_from_spec`), then ``PYANTIGEN_PROFILE_MODE``, ``..._PINS``,
    ``..._BACKFILL``, ``..._NO_WIDEN``, ``..._CONTROLLED``, ``..._FIRST_HOP``, ``..._POINT_EVALS``, ``..._PLATEAU*``, ``..._NOISE_FLOOR`` and ``..._POLISH``, which win."""
    env = os.environ if env is None else env
    mode = (env.get(MODE_ENV) or "walk").strip().lower()
    if mode not in ("walk", "pins", "fim", "collect"):
        raise ValueError(f"{MODE_ENV}={mode!r}: expected 'walk', 'pins', 'fim' or 'collect'")
    st = settings_from_spec(declared)
    if env.get(PINS_ENV):
        st.pins = tuple(float(v) for v in env[PINS_ENV].split(",") if v.strip())
    if env.get(BACKFILL_ENV, "").strip():
        st.backfill_points = int(env[BACKFILL_ENV])
    if env.get(NO_WIDEN_ENV, "").strip():
        st.no_widen = tuple(v.strip() for v in env[NO_WIDEN_ENV].split(",") if v.strip())
    if env.get(CONTROLLED_ENV, "").strip():
        st.controlled = env[CONTROLLED_ENV].strip().lower() in ("1", "true", "yes", "on")
    if env.get(FIRST_HOP_ENV, "").strip():
        st.first_hop_max = float(env[FIRST_HOP_ENV])
    if env.get(POINT_EVALS_ENV, "").strip():
        st.point_max_evals = int(env[POINT_EVALS_ENV])
    if env.get(PLATEAU_ENV, "").strip():
        st.plateau_window = int(env[PLATEAU_ENV])
    if env.get(PLATEAU_TOL_ENV, "").strip():
        st.plateau_tol = float(env[PLATEAU_TOL_ENV])
    if env.get(PLATEAU_PG_ENV, "").strip():
        st.plateau_pg = float(env[PLATEAU_PG_ENV])
    raw = env.get(NOISE_FLOOR_ENV, "").strip().lower()
    if raw in ("off", "measure"):
        st.noise_floor_mode = raw
    elif raw:
        st.noise_floor = float(raw)
    if env.get(POLISH_ENV, "").strip():
        st.polish_evals = int(env[POLISH_ENV])
    if env.get(CURVATURE_ENV, "").strip():
        st.curvature = env[CURVATURE_ENV].strip().lower() in ("1", "true", "yes", "on")
    if env.get(STOP_MARGIN_ENV, "").strip():
        st.stop_margin = float(env[STOP_MARGIN_ENV])
    if env.get(NEWTON_TOL_ENV, "").strip():
        st.newton_tol = float(env[NEWTON_TOL_ENV])
    return mode, st


def all_sides(n_params):
    return [(k, d) for k in range(n_params) for d in (1, -1)]


def task_of(k, direction):
    """The array task (``PYANTIGEN_PROFILE_SIDE``) of a side: ``2*k`` for the upper side, ``2*k + 1`` for the lower."""
    return 2 * k + (0 if direction > 0 else 1)


def unfinished_tasks(finished, n_params):
    """Array task ids of the sides *finished* (one flag per side, in :func:`all_sides` order) says are not done."""
    return [task_of(k, d) for (k, d), ok in zip(all_sides(n_params), finished) if not ok]


def write_unfinished(store_dir, tasks):
    """``unfinished.txt``: the tasks still to run as a comma list, ready for ``sbatch --array=``; empty when none are."""
    from pyantigen.engine import Unfinished
    Unfinished.write(store_dir, tasks)


def read_meta(store_dir):
    p = os.path.join(store_dir, "meta.json")
    return json.load(open(p)) if os.path.exists(p) else None


def check_anchor(store_dir, x, tol=ANCHOR_TOL, fit_method=None):
    """Refuse to continue a profile that was anchored at a different optimum than *x* (optimizer space).

    The profile directory is named for the problem, not the optimum, so a refit lands in the same place; every stored
    dnll is measured from the optimum the first side saw (``meta.json``), and mixing two would be silent. ``meta.json``
    names the fit method that found that optimum, so the error says when the two differ (two methods stop at slightly
    different points of the same minimum) and a refit by the same method is told apart from a different optimum.
    """
    meta = read_meta(store_dir)
    if meta is None:
        return
    saved = np.asarray(meta["x"], float)
    xa = np.asarray(x, float)
    if saved.shape != xa.shape or float(np.max(np.abs(saved - xa))) > tol:
        far = "different length" if saved.shape != xa.shape else f"max |dx| {np.max(np.abs(saved - xa)):.3g}"
        was = meta.get("fit_method")
        who = (f" It was anchored by a {was} fit and this one is {fit_method}: the methods stop at slightly different points "
               "of the same minimum." if was and fit_method and was != fit_method else
               f" Both fits are {fit_method}: the optimum itself moved." if was and was == fit_method else "")
        raise RuntimeError(f"{store_dir} holds a profile anchored at a different optimum ({far} > {tol:g}, optimizer space)."
                           f"{who} Move or delete the directory to profile the new optimum from scratch.")


def record_anchor(store_dir, f0):
    """Add the objective at the optimum to ``meta.json`` once, so a collect run needs no evaluation to know the anchor."""
    meta = read_meta(store_dir)
    if meta is None or "f" in meta:
        return
    tmp = os.path.join(store_dir, f"meta.json.{os.getpid()}.tmp")
    with open(tmp, "w") as fh:
        json.dump({**meta, "f": float(f0)}, fh)
    os.replace(tmp, os.path.join(store_dir, "meta.json"))


def tag_of(k, direction, mode="walk"):
    """File tag of a side; pins mode has its own files, so a walk's fill and relax points never leak into a pins run."""
    return f"{'p' if mode == 'pins' else ''}{k}_{'up' if direction > 0 else 'down'}"


def use_floors(store_dir, log=print):
    """Make every task of this profile see the same floors; returns their stamp.

    The first task writes the calibrated floors it holds to ``floors.pkl``; a later one loads that file instead of
    trusting its own calibration (which was made against whatever point it evaluated first).
    """
    from pyantigen.engine import Floors, Noise_floor
    os.makedirs(store_dir, exist_ok=True)
    path = os.path.join(store_dir, "floors.pkl")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        Floors.save(Noise_floor.export_cache(), tmp)
        try:
            os.link(tmp, path)               # fails if another task got there first; theirs then wins
        except FileExistsError:
            pass
        finally:
            os.remove(tmp)
    _snapshot, stamp = Floors.load(path)
    log(f"[profile] floors {stamp} ({path})")
    return stamp


def optimum_state(evaluate, x, lb, ub, failures=()):
    """``(f, sd, worst_gain)`` at the optimum *x*: the objective, the Wald lower bound on each sd (optimizer space) from
    ``J'J``, and the largest expected gain, in nats, from the projected gradient (about 0 at a stationary point)."""
    return optimum_state_full(evaluate, x, lb, ub, failures)[:3]


def optimum_state_full(evaluate, x, lb, ub, failures=()):
    """:func:`optimum_state` and, as a fourth value, the tangent matrix of the profile at the optimum (``Profile.tangent_matrix``), from the same evaluation."""
    d = optimum_state_detail(evaluate, x, lb, ub, failures)
    return d["f"], d["sd"], d["worst"], d["tangent"]


def weak_directions(J, rel_eig=1e-6, load=0.1):
    """Indices of the parameters that load on a weak direction of the Fisher information ``J'J``: the set of k such that the squared
    component of k on the eigenvectors with eigenvalue under ``rel_eig`` times the largest sums to at least *load*.

    The profile of such a parameter runs along a ridge (a product of rates, a rate and a gain): the Wald step is unbounded there and the
    nuisance fits along it are the ones that stall, so its sides want a short first hop and the plateau stop.
    """
    J = np.asarray(J, float)
    w, V = np.linalg.eigh(J.T @ J)
    if not w.size or not w[-1] > 0:
        return set()
    weak = w <= rel_eig * w[-1]
    if not weak.any():
        return set()
    return {int(k) for k in np.where((V[:, weak] ** 2).sum(axis=1) >= load)[0]}


def measure_noise_floor(evaluate, evaluate_tight, x):
    """How much of ``J'r`` at *x* is the sensitivities' own error: ``{"per_param": |g - g_tight|, "f_diff", "scale"}``, or None if either evaluation failed.

    *evaluate* and *evaluate_tight* give ``(f, r, J)`` for the same objective under the standard and under tighter AMICI tolerances
    (:func:`Profile_lm.amici_evaluate` with ``tolerance_scale``); ``g = J'r`` is the gradient the LM judges convergence by, in the same
    units. The difference is a lower bound on the error of the standard one (the tight one has its own), measured at the optimum, where
    ``r`` is smallest: far from it the floor is larger, never smaller. A projected gradient at or under it cannot be told from zero.
    """
    a, b = evaluate(np.asarray(x, float)), evaluate_tight(np.asarray(x, float))
    if a is None or b is None:
        return None
    ga, gb = a[2].T @ a[1], b[2].T @ b[1]
    return {"per_param": [float(v) for v in np.abs(ga - gb)], "f_diff": float(abs(a[0] - b[0])), "scale": NOISE_SCALE}


def side_noise_floor(per_param, k):
    """The floor for the side of parameter *k*: the largest error among the nuisance parameters (the profiled one is held, its gradient unused)."""
    others = [v for i, v in enumerate(per_param) if i != k]
    return float(max(others)) if others else 0.0


def read_noise_floor(store_dir):
    """``{"per_param", "f_diff", "scale"}`` measured for this profile (shared by every side), or None."""
    path = os.path.join(store_dir, NOISE_FILE)
    return json.load(open(path)) if os.path.exists(path) else None


def write_noise_floor(store_dir, measured):
    """Write ``noise_floor.json`` once: the first side to measure it wins and the others read it, so every side judges by the same floor."""
    path = os.path.join(store_dir, NOISE_FILE)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(measured, fh)
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass
    finally:
        os.remove(tmp)


def measure_curvature(evaluate, x, J, h, lb=None, ub=None, log=None):
    """``S = H - J'J`` at *x*: H is the central difference of the gradient ``J'r`` at ``x_k +- h`` for every k (two evaluations each), symmetrized.

    With bounds *lb*, *ub* (optimizer space) the two points of a parameter are clamped into them and the difference is divided by the spacing actually
    used, so a parameter on or within *h* of a bound is differenced one-sided (from the gradient at *x* itself, one extra evaluation made the first time it is
    needed) and the objective is never asked for outside the box. A parameter whose evaluation fails, or that has no room (``lb == ub``), gets no second-order
    term (its row and column of S are zero: plain Gauss-Newton there) and is named in *log*; the other parameters are measured as usual.
    """
    say = log or (lambda *_: None)
    x = np.asarray(x, float)
    J = np.asarray(J, float)
    n = len(x)
    lo_b = np.full(n, -np.inf) if lb is None else np.asarray(lb, float)
    hi_b = np.full(n, np.inf) if ub is None else np.asarray(ub, float)
    H = np.zeros((n, n))
    unknown = []
    at_x = {}

    def gradient(xx, k):
        if xx[k] == x[k]:                                  # clamped onto the optimum itself: the gradient there, evaluated once
            if "g" not in at_x:
                out = evaluate(x.copy())
                at_x["g"] = None if out is None else out[2].T @ out[1]
            return at_x["g"]
        out = evaluate(xx)
        return None if out is None else out[2].T @ out[1]

    for k in range(n):
        hi, lo = min(x[k] + h, hi_b[k]), max(x[k] - h, lo_b[k])
        if not hi > lo:
            unknown.append(f"{k} (no room between its bounds)")
            continue
        g = []
        for target in (hi, lo):
            xx = x.copy()
            xx[k] = target
            g.append(gradient(xx, k))
        if g[0] is None or g[1] is None:
            unknown.append(f"{k} (the objective could not be evaluated at x[{k}] = {(hi if g[0] is None else lo):+.6g})")
            continue
        H[:, k] = (g[0] - g[1]) / (hi - lo)
    S = 0.5 * (H + H.T) - J.T @ J
    for entry in unknown:
        k = int(entry.split()[0])
        S[k, :] = 0.0
        S[:, k] = 0.0
    if unknown:
        say("[profile] curvature not measured for parameter " + "; ".join(unknown) + ": plain Gauss-Newton there")
    return S


def profile_curvature(evaluate, x, J, names, st, store_dir, log=print, lb=None, ub=None, floors=None):
    """``(S, column norms of J)`` for ``st.curvature``, measured once per profile and kept in ``curvature.json``; ``(None, None)`` when not asked for.

    Array tasks that start together would each measure it; a ``fim`` run of the profile first (``PYANTIGEN_PROFILE_MODE=fim``) writes it for all of them.
    *lb*, *ub* keep the measurement inside the declared box (see :func:`measure_curvature`). *floors* (the floors stamp) is stored with the file, and a file written
    under other floors is refused: S is measured through the same objective the points are solved under.
    """
    if not st.curvature:
        return None, None
    J = np.asarray(J, float)
    path = os.path.join(store_dir, CURVATURE_FILE)
    want = {"names": list(names), "step": st.curvature_step}
    if not os.path.exists(path):
        log(f"[profile] measuring the second derivative at the optimum ({2 * len(names)} evaluations)")
        S = measure_curvature(evaluate, x, J, st.curvature_step, lb, ub, log)
        os.makedirs(store_dir, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump({**want, "x": [float(v) for v in x], "floors_sha256": floors, "second_order": S.tolist(),
                       "column_norms": np.linalg.norm(J, axis=0).tolist()}, fh)
        try:
            os.link(tmp, path)               # the first side to measure it wins, as with the noise floor
        except FileExistsError:
            pass
        finally:
            os.remove(tmp)
    with open(path) as fh:
        saved = json.load(fh)
    differs = [k for k in want if saved.get(k) != want[k]]
    if not np.allclose(saved["x"], x, rtol=0, atol=ANCHOR_TOL):
        differs.append("x (the optimum)")
    if floors is not None and saved.get("floors_sha256") is not None and saved["floors_sha256"] != floors:
        differs.append("floors_sha256")
    if differs:
        raise RuntimeError(f"{path} was measured for another fit or step ({', '.join(differs)} differ): use a new store")
    S = np.array(saved["second_order"], float)
    G = J.T @ J
    log("[profile] second derivative at the optimum, true / J'J on the diagonal: "
        + ", ".join(f"{n} {(G[i, i] + S[i, i]) / max(G[i, i], 1e-30):.2f}" for i, n in enumerate(names)))
    return S, np.array(saved["column_norms"], float)


def side_settings(st, k, nf_per=None, weak=()):
    """*st* for the side of parameter *k*: its noise floor, and the first-hop cap and plateau stop of a side on a weak FIM direction (unless set)."""
    out = dataclasses.replace(st)
    if out.noise_floor is None and nf_per is not None:
        out.noise_floor = side_noise_floor(nf_per, k)
    if out.weak_defaults and k in weak:
        if out.first_hop_max is None:
            out.first_hop_max = out.weak_first_hop
        if out.plateau_window == 0:
            out.plateau_window = out.weak_plateau_window
    return out


def point_counts(records, noise_pg=None):
    """What became of the points of one side (the lowest record at each value; the optimum left out): ``{"converged", "within_noise", "capped", "budget", "failed"}``."""
    from pyantigen.engine.Profile_record import curve
    counts = {"converged": 0, "within_noise": 0, "capped": 0, "budget": 0, "failed": 0}
    for r in curve(records):
        if r.source != "optimum":
            counts[r.status(noise_pg)] += 1
    counts["failed"] = sum(1 for r in records if not r.usable)
    return counts


def format_point_counts(counts, noise_pg=None):
    """One line: ``12 points: 9 converged, 2 within the noise floor (<= 0.05), 1 capped far from stationarity, 0 out of budget``."""
    n = sum(v for k, v in counts.items() if k != "failed")
    floor = f" (<= {noise_pg:.3g} nats)" if noise_pg is not None else ""
    text = (f"{n} points: {counts['converged']} converged, {counts['within_noise']} within the noise floor{floor}, "
            f"{counts['capped']} capped far from stationarity, {counts['budget']} out of budget")
    return text + (f", {counts['failed']} failed" if counts["failed"] else "")


def optimum_state_detail(evaluate, x, lb, ub, failures=()):
    """``{"f", "sd", "worst", "tangent", "J"}`` at the optimum *x* from one evaluation: the pieces of :func:`optimum_state_full` and the residual Jacobian."""
    out = evaluate(np.asarray(x, float))
    if out is None:
        why = f": {failures[-1]}" if failures else ""
        raise RuntimeError(f"AMICI could not evaluate the objective at the optimum{why}")
    f, r, J = out
    cov = np.linalg.pinv(J.T @ J)
    sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    g = J.T @ r
    xa = np.asarray(x, float)
    g = np.where((xa <= lb + 1e-12) & (g > 0), 0.0, np.where((xa >= ub - 1e-12) & (g < 0), 0.0, g))
    try:
        T = PR.tangent_matrix(J, xa, lb, ub)
    except np.linalg.LinAlgError:
        T = None
    return {"f": float(f), "sd": sd, "worst": float(np.max(np.abs(g) * sd)), "tangent": T, "J": J}


def record_to_raw(rec, names, scales):
    """A :class:`PointRecord` as the raw point dict the reporting functions of ``Optimize`` read."""
    k = rec.param_idx if rec.param_idx is not None else names.index(rec.param)
    nuis = None if rec.x is None else [v for j, v in enumerate(rec.x) if j != k]
    value = rec.value if rec.value is not None else (10.0 ** rec.x_fixed if scales[k] == "log10" else rec.x_fixed)
    return {"param_name": rec.param, "param_idx": k, "x_fixed": float(rec.x_fixed), "x_fixed_linear": float(value),
            "nll": rec.nll, "dnll": rec.dnll, "status": "ok", "converged": rec.verdict == "converged",
            "interrupted": bool(rec.interrupted), "stalled": rec.stalled(), "nuisance_x": nuis, "n_evals": rec.evals or 0,
            "wall_s": rec.seconds or 0.0, "direction": rec.direction, "pass_label": rec.source,
            "backend": "amici", "solver": rec.solver, "bound_active": list(rec.bound_active),
            "pin_outside": bool(rec.pin_outside)}


def read_sides(store_dir, names, sides=None, mode="walk"):
    """Every stored record, ``{param: [PointRecord]}``, and one flag per side: all passes of the side finished."""
    by_param = {n: [] for n in names}
    for k, d in (sides or all_sides(len(names))):
        store = PR.JsonlStore(store_dir, tag_of(k, d, mode))
        for kind in KINDS:
            by_param[names[k]].extend(store.read(kind))
    return by_param


def sides_finished(store_dir, names, recheck=False, sides=None, mode="walk", backfill_points=None):
    """One flag per side: every pass is done. With a ``backfill_points`` target a side counts only once its backfill ran for
    that target; with none (or 0) the backfill is not asked for and a side is finished without it."""
    flags = []
    for k, d in (sides or all_sides(len(names))):
        store = PR.JsonlStore(store_dir, tag_of(k, d, mode))
        filled = store.done("backfill")
        ok = not backfill_points or (filled is not None and filled.startswith(f"target {int(backfill_points)}:"))
        flags.append(bool(store.done("pins" if mode == "pins" else "profile")) and bool(store.done("fill")) and bool(store.done("dense"))
                     and (not recheck or bool(store.done("recheck"))) and ok)
    return flags


def completed_from_store(store_dir, names, scales, key, mode="walk"):
    """The legacy ``{param: {key(x_fixed): raw}}`` dict from every side's files; one point per value, the lowest dnll."""
    completed = {n: {} for n in names}
    for name, recs in read_sides(store_dir, names, mode=mode).items():
        earlier, rechecked = {}, set()
        for r in recs:
            if not r.usable:
                continue
            v = round(r.x_fixed, 12)
            if str(r.source or "").startswith("recheck:"):
                rechecked.add(v)
            elif v not in earlier or r.dnll < earlier[v]:
                earlier[v] = r.dnll
        for rec in curve(recs):
            raw = record_to_raw(rec, names, scales)
            v = round(rec.x_fixed, 12)
            if v in rechecked and v in earlier:
                # How far the recheck lowered the point below its best earlier value (0 if it did not): the direct
                # measurement of the bias a capped point carried, the field the RoadRunner warm pass also writes.
                raw["warm_gain"] = max(0.0, float(earlier[v] - rec.dnll))
            completed[name][key(rec.x_fixed)] = raw
    return completed


def side_report(by_param, names, bounds, level=None, noise_pg=None):
    """Per parameter and side: the verdict, the 95% limit, and what the declared box did to the profile.

    ``{param: {"below"|"above": {"verdict", "limit", "bound_active", "needs_wider": {nuisance: (lo, hi)}}}}``
    ``bound_active`` names the nuisances on a bound at the points that fix the crossing (a box-limited side is only an upper
    bound on the true limit). ``needs_wider`` lists nuisances whose relaxed fit left the declared bounds, with the range it
    used, so the box can be widened on purpose. Records of the other side and the optimum itself are ignored.
    The verdict ``"unbracketed"`` says a point is over the level but none that settled (converged, or within *noise_pg* of stationary: ``STALL_PG`` when
    None) is: the interval is not established. ``counts`` is :func:`point_counts` of the side.
    """
    from pyantigen.engine.Profile_record import DNLL_95, STALL_PG, crossings, side_verdicts
    level = DNLL_95 if level is None else level
    noise_pg = STALL_PG if noise_pg is None else noise_pg
    lb = [(-math.inf if b is None or b[0] is None else b[0]) for b in bounds]
    ub = [(math.inf if b is None or b[1] is None else b[1]) for b in bounds]
    out = {}
    for k, name in enumerate(names):
        recs = by_param.get(name, [])
        opt = [r for r in recs if r.source == "optimum"]
        if not opt:
            continue
        best = opt[0].x_fixed
        verdicts = side_verdicts(recs, best, level, noise_pg)
        limits = crossings(recs, best, level)
        out[name] = {}
        for label, verdict, limit, side in zip(("below", "above"), verdicts, limits, (-1, 1)):
            pts = sorted((r for r in curve(recs) if (r.x_fixed - best) * side > 0), key=lambda r: abs(r.x_fixed - best))
            over = next((r for r in pts if r.dnll > level), None)
            under = [r for r in pts if r.dnll <= level][-1:] 
            active = sorted({n for r in ([over] if over else []) + under for n in r.bound_active})
            wider = {}
            for r in recs:
                if r.source and r.source.startswith("relax") and r.x is not None and (r.x_fixed - best) * side > 0:
                    for i, xi in enumerate(r.x):
                        if i != k and (xi < lb[i] - 1e-9 or xi > ub[i] + 1e-9):
                            lo, hi = wider.get(names[i], (xi, xi))
                            wider[names[i]] = (min(lo, xi), max(hi, xi))
            side_recs = [r for r in recs if (r.x_fixed - best) * side > 0 or r.source == "optimum"]
            out[name][label] = {"verdict": verdict, "limit": limit, "bound_active": active, "needs_wider": wider,
                                "counts": point_counts(side_recs, noise_pg)}
    return out


def format_side_report(report):
    """The lines :func:`side_report` prints."""
    lines = []
    for name, sides in report.items():
        for label, d in sides.items():
            if d["verdict"] == "crossed" and not d["needs_wider"]:
                continue
            what = {"unbracketed": "NOT BRACKETED (a point is over the threshold but none that converged: the interval is not established)",
                    "box-limited": "BOX-LIMITED (the limit is only an upper bound on the interval)",
                    "open": "OPEN (no point past the threshold)", "crossed": "crossed"}[d["verdict"]]
            lines.append(f"  {name} {label}: {what}")
            if d["bound_active"]:
                lines.append(f"      nuisance on a bound at the crossing: {', '.join(d['bound_active'])}")
            for n, (lo, hi) in d["needs_wider"].items():
                lines.append(f"      relaxed fit left the declared box: {n} in [{lo:.4g}, {hi:.4g}] (optimizer space): widen its bound")
    return lines


def run(provider, names, bounds, scales, res_x, store_dir, side=None, recheck=False, budget=None, settings=None, log=print, mode="walk",
        fit_method=None):
    """Walk, fill and (with *recheck*) recheck the chosen sides. Returns ``{"anchor": f, "floors": stamp, "ran": [...]}``.

    *provider* has ``linear_residual_jacobian`` (an ``Analytic_gradient.AmiciGradient``); *bounds* are ``(lo, hi)`` in the
    optimizer's space, None for none. Sides that run out of the clock are left resumable, and the rest are not started.
    """
    if mode == "collect":
        # Nothing is evaluated and nothing walked: the anchor and floors are what the sides recorded.
        meta = read_meta(store_dir)
        if meta is None or "f" not in meta:
            raise RuntimeError(f"collect: {store_dir} has no anchor yet; no side has started (run the walk first)")
        check_anchor(store_dir, res_x, fit_method=fit_method)
        return {"anchor": float(meta["f"]), "floors": meta["floors"], "ran": []}
    n = len(names)
    lb = np.array([(-math.inf if b is None or b[0] is None else b[0]) for b in bounds], float)
    ub = np.array([(math.inf if b is None or b[1] is None else b[1]) for b in bounds], float)
    xb = np.asarray(res_x, float)
    stamp = use_floors(store_dir, log)
    meta = {"names": list(names), "scales": list(scales), "x": [float(v) for v in xb], "lb": [None if not math.isfinite(v) else float(v) for v in lb],
            "ub": [None if not math.isfinite(v) else float(v) for v in ub], "floors": stamp, "fit_method": fit_method}
    check_anchor(store_dir, xb, fit_method=fit_method)
    mp = os.path.join(store_dir, "meta.json")
    if not os.path.exists(mp):                      # what Profile_plot reads to draw this folder
        tmp = f"{mp}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump(meta, fh)
        os.replace(tmp, mp)
    failures = []
    # amici_evaluate returns None on a failed integration and says why through its log; keep the reasons, drop the
    # per-evaluation chatter (the walk reports each point).
    evaluate = LM.amici_evaluate(provider, scales, log=lambda m: failures.append(m) if "failed" in m else None)
    if mode == "fim":
        # Only the Fisher information at the optimum: one evaluation, no walk.
        from pyantigen.engine import Fim
        out = evaluate(xb)
        if out is None:
            raise RuntimeError("AMICI could not evaluate the objective at the optimum"
                               + (f": {failures[-1]}" if failures else ""))
        profile_curvature(evaluate, xb, out[2], names, settings if settings is not None else settings_from_env()[1], store_dir, log, lb, ub, stamp)
        rep = Fim.fim_report(out[2], names, scales, xb)
        for line in Fim.format_fim(rep, out[0]):
            log(line)
        path = Fim.save_fim(rep, os.path.join(store_dir, "fim"), "fim", out[0])
        log(f"[fim] written to {path} (and fim.npz)")
        return {"anchor": float(out[0]), "floors": stamp, "ran": [], "fim": path}
    detail = optimum_state_detail(evaluate, xb, lb, ub, failures)
    f0, sd, worst, tangent = detail["f"], detail["sd"], detail["worst"], detail["tangent"]
    record_anchor(store_dir, f0)
    log(f"[profile] AMICI objective at the optimum: f {f0:.6f}; largest projected-gradient gain {worst:.3g} nats")
    if worst > 0.05:
        log("[profile] *** the optimum is not stationary under these floors; a LOWER point is likely and the profile "
            "is measured from a point that is not the minimum ***")
    st0 = settings or PR.WalkSettings()
    tight = hasattr(provider, "tolerances_scaled")
    evaluate_tight = LM.amici_evaluate(provider, scales, tolerance_scale=NOISE_SCALE) if tight else None
    nf_per = None
    if st0.noise_floor is not None:
        log(f"[profile] gradient noise floor given: {st0.noise_floor:.3g} nats of projected gradient")
    elif st0.noise_floor_mode == "measure" and tight:
        measured = read_noise_floor(store_dir)
        if measured is None:
            measured = measure_noise_floor(evaluate, evaluate_tight, xb)
            if measured is not None:
                write_noise_floor(store_dir, measured)
        if measured is not None:
            nf_per = measured["per_param"]
            worst_i = int(np.argmax(nf_per))
            log(f"[profile] gradient noise floor: |J'r| differs by up to {max(nf_per):.3g} ({names[worst_i]}) between the AMICI tolerances and "
                f"{measured['scale']:g} times them, at the optimum; a point whose projected gradient is under its side's floor counts as "
                f"converged within noise (f differs by {measured['f_diff']:.2g})")
        else:
            log("[profile] gradient noise floor: the comparison evaluation failed; the fixed stall level stands in for it")
    second, norms = profile_curvature(evaluate, xb, detail["J"], names, st0, store_dir, log, lb, ub, stamp)
    if second is not None:
        # The predictor's half step makes up for J'J overshooting; with the missing term added the tangent is taken whole.
        tangent = PR.tangent_matrix(detail["J"], xb, lb, ub, extra=second)
        st0 = dataclasses.replace(st0, tangent_damping=1.0)
    lm_more = {} if st0.newton_tol is None else {"newton_tol": st0.newton_tol}
    if second is not None:
        lm_more.update(second_order=tuple(map(tuple, second.tolist())), column_norms=tuple(norms.tolist()))
    weak = weak_directions(detail["J"], st0.weak_eig, st0.weak_load) if st0.weak_defaults else set()
    if weak:
        log(f"[profile] parameters on a weak direction of the Fisher information: {', '.join(names[i] for i in sorted(weak))} "
            f"(first hop <= {st0.weak_first_hop:g} decades and plateau window {st0.weak_plateau_window} on their sides unless set)")
    to_lin = lambda i: float(10.0 ** xb[i]) if scales[i] == "log10" else float(xb[i])
    deadline = budget.work_deadline() if budget is not None else None
    todo = all_sides(n) if side is None else [side]
    ran = []
    for k, d in todo:
        st = side_settings(st0, k, nf_per, weak)
        solver = LM.LmSolver(evaluate, names, scales, lb, ub, floors_sha256=stamp, log=None, evaluate_tight=evaluate_tight,
                             settings=LM.LmSettings(plateau_window=st.plateau_window, plateau_tol=st.plateau_tol, plateau_pg=st.plateau_pg,
                                                    noise_pg=st.noise_floor, polish_evals=st.polish_evals, polish_pg=st.polish_pg,
                                                    **lm_more))
        pr = PR.ProfileProblem(names=list(names), lb=lb, ub=ub, best_x=xb, anchor_nll=f0, solver=solver, best_value=to_lin,
                               sd_first=sd, floors_sha256=stamp, tangent=tangent)
        tag = tag_of(k, d, mode)
        store = PR.JsonlStore(store_dir, tag)
        say = lambda m, tag=tag: log(f"  [walk {tag}] {m}")
        kind = "pins" if mode == "pins" else "profile"
        _pts, why = (PR.pins(pr, k, d, st, store, deadline, say) if mode == "pins"
                     else PR.walk(pr, k, d, st, store, deadline, say))
        if why is None:
            log(f"[profile] out of time in {tag}; relaunch to continue")
            break
        if mode == "pins":                           # the walk widens bounds as it goes; a pin grid cannot
            PR.relax(pr, k, d, st, store, deadline, say, walk_kind=kind)
            if store.done("relax") is None and st.relax > 0:
                log(f"[profile] out of time relaxing {tag}; relaunch to continue")
                break
        if PR.fill(pr, k, d, st, store, deadline, say, walk_kind=kind) is None and store.done("fill") is None:
            log(f"[profile] out of time filling {tag}; relaunch to continue")
            break
        PR.densify(pr, k, d, st, store, deadline, say, walk_kind=kind)
        if store.done("dense") is None:
            log(f"[profile] out of time densifying {tag}; relaunch to continue")
            break
        if recheck:
            PR.recheck(pr, k, d, st, store, deadline, say, walk_kind=kind)
        PR.backfill(pr, k, d, st, store, deadline, say, walk_kind=kind)
        if st.backfill_points > 0 and store.done("backfill") is None:
            log(f"[profile] out of time backfilling {tag}; relaunch to continue")
            break
        saved = store.state("bounds")
        for i, n_i in enumerate(names):
            if saved and (saved["lb"][i] != (None if not math.isfinite(lb[i]) else lb[i])
                          or saved["ub"][i] != (None if not math.isfinite(ub[i]) else ub[i])):
                log(f"[profile] {tag}: bound of {n_i} widened to [{saved['lb'][i]}, {saved['ub'][i]}] "
                    f"(declared [{lb[i]}, {ub[i]}], optimizer space)")
        counts = point_counts([r for kd in KINDS for r in store.read(kd)], st.settle_pg)
        log(f"[profile] {tag}: {format_point_counts(counts, st.settle_pg)}")
        ran.append(tag)
    return {"anchor": f0, "floors": stamp, "ran": ran}
