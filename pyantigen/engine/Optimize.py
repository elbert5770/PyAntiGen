"""
Parameter optimization over multiple experiments: run each experiment with a
given parameter set, compare to data, return a scalar loss for the optimizer.
Also provides run_all for running experiments (with optional parameter injection).
"""

import os
import threading
import time
from collections import namedtuple
import numpy as np
import warnings
from scipy import stats
import numdifftools as nd

from pyantigen.generate.TelluriumGen import TelluriumGen
from pyantigen.engine.Event_times import attach_event_times
from pyantigen.engine.Simulate import simulate
from pyantigen.engine import Model_cache as _model_cache
from pyantigen.engine.Profile_checkpoint import record_is_better as _profile_record_is_better
from pyantigen.engine.Fit_lm import is_lm
from pyantigen.engine.Noise_floor import get_noise_floor
from pyantigen.engine.Noise_floor import clear_cache as _clear_noise_floor_cache


# Persistent state for the live optimization-progress overlay plot. The figure
# is built lazily on the first trigger and reused across calls so the same
# image file is overwritten as the run proceeds.
_progress_overlay_state = {
    "fig":         None,
    "axes":        None,
    "keys":        None,
    "ncols":       None,
    "nrows":       None,
    "last_render": 0.0,
    "timestamp":   None,
    "enabled":     True,
    "last_cost":   0.0,      # seconds the last figure took to draw
    "pending":     None,     # the plotting inputs of the best point so far, drawn when the fit ends (figure mode "final")
    # "final": one figure, of the best point, when the fit ends. "live": redrawn during the fit, within _OVERLAY_DUTY.
    "figure":      os.environ.get("PYANTIGEN_PROGRESS_FIGURE", "final").strip().lower(),
}

# The figure is the expensive part of the progress overlay (about 0.5 s for fifteen panels), and a gradient method improves
# at nearly every evaluation. Redrawing at each one took half the wall-clock of a fit whose evaluations cost 1 s. So the
# figure is drawn ONCE, of the best point, when the fit ends (flush_progress_overlay); during the fit only the progress JSON
# is written, which is cheap, at every improvement. PYANTIGEN_PROGRESS_FIGURE=live brings back the figure that refreshes during
# the fit, limited to _OVERLAY_DUTY times its own cost between redraws (about 20% of the run).
_OVERLAY_DUTY = 4.0


def _progress_stem(model_name=None, experiment_id=None):
    """``<model>_<tag>_optimization_progress``: the progress files are named like the profile plots, ``<model>_<tag>_profile_likelihood_*``."""
    return "_".join(t for t in (model_name, experiment_id, "optimization_progress") if t)


class _overlay_suspended:
    """No progress figure or JSON inside the block.

    For a point that is evaluated but is not part of a fit: the cached optimum re-evaluated before a profile, FIM or multi-start task
    reuses it, or x0 evaluated for a run that does not fit. Every task would otherwise write its own figure of "evaluation 1".
    """

    def __enter__(self):
        self._was = _progress_overlay_state["enabled"]
        _progress_overlay_state["enabled"] = False

    def __exit__(self, *exc):
        _progress_overlay_state["enabled"] = self._was
        return False


def _block_title_stats(tr, blocks):
    """The block's own term in the objective, for a panel title.

    *blocks* is the ``{(block_key, obs): [sse, n, known_sigma, sigma_floor]}``
    mapping the concentrated likelihood is summed over, and the trace carries
    which block it fed. Returns ``(n, sigma, term, tag)`` or None when the
    trace cannot be matched -- a legacy route with no blocks, for instance.
    """
    if not blocks or tr.get("block") is None:
        return None
    v = blocks.get(tuple(tr["block"]))
    if v is None:
        return None
    sse, n, ks, floor = _unpack_block(v)
    if n <= 0:
        return None
    sigma_used, _cost, state = _block_sigma_resolution(sse, n, ks, floor)
    if state == "declared":
        # n*log(sigma) is kept, as in concentrated_nll, so the panel terms add up to the objective and compare with
        # the floored panels; it is constant for a fixed sigma, which is the only reason it could be dropped.
        term = n * np.log(max(sigma_used, 1e-300)) + sse / (2.0 * sigma_used * sigma_used) + _block_log_sigma(v)
        tag = "sigma per point" if len(v) >= 5 else "sigma fixed"
    elif state in ("floored_binding", "floored_free"):
        term = n * np.log(sigma_used) + sse / (2.0 * sigma_used * sigma_used)
        tag = ("sigma floor (capped)" if state == "floored_binding"
               else "sigma floor (not binding)")
    elif state.startswith("clamped_"):
        # the objective's own term (block_term), so a clamped panel adds up to the objective
        term = block_term(v).value
        tag = {"clamped_free": "sigma within bounds", "clamped_lower": "sigma at lower bound",
               "clamped_upper": "sigma at upper bound", "clamped_fixed": "sigma fixed by bounds"}[state]
    else:
        s2 = max(sigma_used * sigma_used, _SIGMA2_FLOOR)
        term = 0.5 * n * np.log(s2)
        tag = "sigma fitted"
    return n, sigma_used, term, tag


def _write_progress_json(plot_path, stem, timestamp, param_names, param_values, total_loss, eval_n,
                         model_name=None, experiment_id=None, method=None):
    """Write ``<stem>_<timestamp>.json``: the best point so far of a fit that is still running (parameters and loss).

    The RoadRunner objective writes it with the progress plot; the AMICI LM fit, which has no per-evaluation traces to
    plot, writes only this file, each time an evaluation improves the best (``on_best`` of ``Fit_lm.lm_fit``).
    """
    import json
    from datetime import datetime

    parameters_dict = {}
    for name, val in zip(param_names, np.atleast_1d(param_values).tolist()):
        try:
            v = float(val)
            parameters_dict[name] = v if np.isfinite(v) else None
        except (TypeError, ValueError):
            parameters_dict[name] = None

    progress_json = {
        "metadata": {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_name": model_name or "",
            "experiment_id": experiment_id or "",
            "method": method or "",
            "success": False,
            "message": "Optimization in progress",
            "total_loss": float(total_loss) if np.isfinite(total_loss) else None,
            "nll_proper": None,
            "aic": None,
            "bic": None,
            "n_iterations": None,
            "n_fevals": int(eval_n),
        },
        "parameters": parameters_dict
    }

    json_out = os.path.join(plot_path, f"{stem}_{timestamp}.json")
    try:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(progress_json, f, indent=2)
        print(f"  [opt] Saved progress JSON to {json_out}")
    except Exception as e:
        print(f"  [opt] Warning: failed to save progress JSON: {e}")


def _render_progress_overlay(trace_collector, total_loss, best_loss, eval_n,
                             plot_path, min_interval_s=2.0,
                             param_names=None, param_values=None,
                             model_name=None, experiment_id=None, method=None,
                             blocks=None, force=False):
    """Save a multi-panel overlay (model curve + data points) per (replicate,
    observable) traced during an optimization eval. Reuses one Figure and
    overwrites a single PNG so the file refreshes in place.

    With *blocks* each panel is titled with the block's actual term in the
    objective -- its n, its sigma and its (n/2)log(SSE/n) or SSE/(2 sigma^2)
    -- rather than the trace's legacy per-point chi-square, which is scaled
    by a heuristic sigma and is not what the fit minimizes. On the
    aggregation spec that legacy number showed the centiloid block at 6e-6
    and MFL42 at 0.07 while the centiloid block, at n=501, was the one
    pinning the fit.
    """
    if not trace_collector or not plot_path or not _progress_overlay_state["enabled"]:
        return

    stem = _progress_stem(model_name, experiment_id)
    now = time.time()
    is_improved = (best_loss is not None) and (total_loss <= best_loss)
    if not is_improved and (now - _progress_overlay_state["last_render"]) < min_interval_s:
        return

    opt_timestamp = _progress_overlay_state.get("timestamp")
    if not opt_timestamp:
        from datetime import datetime
        opt_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        _progress_overlay_state["timestamp"] = opt_timestamp

    if is_improved and param_names is not None and param_values is not None:
        _write_progress_json(plot_path, stem, opt_timestamp, param_names, param_values, total_loss, eval_n,
                             model_name, experiment_id, method)


    if not force:
        if _progress_overlay_state["figure"] != "live":
            if is_improved:                      # remembered, drawn by flush_progress_overlay when the fit ends
                _progress_overlay_state["pending"] = dict(
                    trace_collector=trace_collector, total_loss=total_loss, best_loss=best_loss, eval_n=eval_n,
                    plot_path=plot_path, min_interval_s=min_interval_s, param_names=param_names,
                    param_values=param_values, model_name=model_name, experiment_id=experiment_id, method=method,
                    blocks=blocks)
            return
        if (now - _progress_overlay_state["last_render"]) < _OVERLAY_DUTY * _progress_overlay_state["last_cost"]:
            return

    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    keys = sorted(trace_collector.keys(), key=lambda k: (str(k[0]), str(k[1])))
    n = len(keys)

    rebuild = (
        _progress_overlay_state["fig"] is None
        or _progress_overlay_state["keys"] != keys
    )
    if rebuild:
        ncols = min(3, max(1, n))
        nrows = (n + ncols - 1) // ncols
        fig = Figure(figsize=(5.0 * ncols, 3.4 * nrows))
        FigureCanvasAgg(fig)
        axes = fig.subplots(nrows, ncols, squeeze=False)
        _progress_overlay_state.update({
            "fig": fig, "axes": axes, "keys": keys,
            "ncols": ncols, "nrows": nrows,
        })

    fig   = _progress_overlay_state["fig"]
    axes  = _progress_overlay_state["axes"]
    ncols = _progress_overlay_state["ncols"]
    nrows = _progress_overlay_state["nrows"]

    for i, key in enumerate(keys):
        ax = axes[i // ncols, i % ncols]
        ax.clear()
        tr = trace_collector[key]
        ax.plot(tr["t_sim"], tr["y_sim"], color="C0", lw=1.2, label="model")
        floor_obj = tr.get("floor")
        if floor_obj is not None:
            # Data-only smoother +/- its residual SD: the same values capping
            # this block's profiled sigma (see _sigma_floor_for), so this band
            # is exactly the noise floor the fit is being held to, not just an
            # illustration of it.
            ax.plot(floor_obj.x_fit, floor_obj.y_fit, color="C2", lw=1.0,
                    ls="--", alpha=0.8, zorder=2, label="data smoother")
            ax.fill_between(floor_obj.x_fit,
                            floor_obj.y_fit - floor_obj.sigma,
                            floor_obj.y_fit + floor_obj.sigma,
                            color="C2", alpha=0.15, zorder=1,
                            label="±1σ floor")
        ax.scatter(tr["t_data"], tr["y_data"], facecolors="none", edgecolors="black", s=10,
                   zorder=5, label="data")

        # Scale axes to the data extent (not the full simulation), so the model
        # curve is visible only over the windows where data exist.
        td = np.asarray(tr["t_data"])
        yd = np.asarray(tr["y_data"])
        td = td[np.isfinite(td)]
        yd = yd[np.isfinite(yd)]
        if td.size:
            tlo, thi = float(td.min()), float(td.max())
            pad = 0.05 * (thi - tlo) if thi > tlo else max(abs(thi), 1.0) * 0.05
            ax.set_xlim(tlo - pad, thi + pad)
        if yd.size:
            ylo, yhi = float(yd.min()), float(yd.max())
            pad = 0.10 * (yhi - ylo) if yhi > ylo else max(abs(yhi), 1.0) * 0.10
            ax.set_ylim(ylo - pad, yhi + pad)

        rep, obs = key
        stats_line = _block_title_stats(tr, blocks)
        if stats_line is not None:
            n_b, sig_b, term_b, tag_b = stats_line
            detail = (f"n={n_b:.0f}  sigma={sig_b:.3g} ({tag_b})"
                      f"  nll={term_b:+.4g}")
        else:
            detail = f"contrib={tr['contrib']:.4g}"
        ax.set_title(f"{_short_obs_label(rep, 28)} · {_short_obs_label(obs, 28)}"
                     f"\n{detail}", fontsize=9)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(fontsize=7, loc="best")

    for j in range(n, nrows * ncols):
        axes[j // ncols, j % ncols].set_visible(False)

    fig.suptitle(
        f"eval #{eval_n}  total_loss={total_loss:.5g}  best={best_loss:.5g}",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(plot_path, f"{stem}_{opt_timestamp}.png")
    fig.savefig(out, dpi=100, bbox_inches="tight")
    done = time.time()
    _progress_overlay_state["last_render"] = done
    _progress_overlay_state["last_cost"] = done - now


def flush_progress_overlay():
    """Draw the progress figure of the best point of the fit that just ended (figure mode "final"); a no-op otherwise."""
    pending, _progress_overlay_state["pending"] = _progress_overlay_state["pending"], None
    if pending is not None and _progress_overlay_state["enabled"]:
        _render_progress_overlay(force=True, **pending)


def _short_obs_label(obs, max_len=32):
    """Compact, stable display name for an observable.

    Observables may be bare column names, callables, or long inline
    expressions. Plot titles and checkpoint records want something readable, so
    long expressions are elided in the middle -- keeping both ends, which is
    where the distinguishing part of an expression usually lives.
    """
    name = getattr(obs, "__name__", None)
    if name:
        return name
    text = str(obs).strip()
    if len(text) <= max_len:
        return text
    keep = (max_len - 3) // 2
    return f"{text[:keep]}...{text[-keep:]}"


def _pool_label_source(obs, obs_cfg):
    """What names this observable's likelihood block: its ``"sigma_pool"`` if it has one, else the observable.

    A block is keyed ``(simulation or sigma_block, label)``, so by default every observable estimates its own
    sigma. Observables whose loss_config entries carry the same ``"sigma_pool"`` string get the same label and
    therefore ONE sigma, estimated from all their residuals together -- the PEtab case of a single noise
    parameter shared by every observable. Pass the result to ``_short_obs_label`` wherever a block key is
    built, so every site agrees on the key.
    """
    pool = obs_cfg.get("sigma_pool")
    return pool if pool else obs


def _observable_series(obs, result, param_dict):
    """One observable evaluated on one result table, as the loss does it: a callable of the table, a column name, or an
    expression over the columns (``[X]`` and ``X`` both work), the parameters and ``np``.

    ``LossGradient`` calls this on tables shifted along sensitivity directions, so that only the (cheap) observable is
    differentiated by finite differences and not the whole loss. It must stay equivalent to the evaluation inside
    ``loss_function_evaluated``; the gradient checks it against the loss's own prediction before it trusts it.
    """
    if callable(obs):
        return np.asarray(obs(result))
    if not isinstance(obs, str):
        raise ValueError(f"Invalid observable type: {type(obs)}")
    if hasattr(result, "colnames"):
        cols = result.colnames
    elif hasattr(result, "dtype") and result.dtype.names:
        cols = result.dtype.names
    else:
        cols = []
    if obs in cols:
        return np.asarray(result[obs])
    local_dict = {"np": np, "time": np.asarray(result["time"])}
    for col in cols:
        local_dict[col] = np.asarray(result[col])
        if col.startswith('[') and col.endswith(']'):
            local_dict[col[1:-1]] = np.asarray(result[col])
    local_dict.update(param_dict)
    expr = obs
    for col in cols:
        if col.startswith('[') and col.endswith(']'):
            expr = expr.replace(col, col[1:-1])
    return np.asarray(eval(expr, {}, local_dict))


class OptRoadRunnerProxy:
    def __init__(self, r, opt_param_names):
        self._r = r
        self._opt_param_names = set(opt_param_names)

    def __setitem__(self, key, value):
        if key in self._opt_param_names:
            return
        self._r[key] = value

    def __getitem__(self, key):
        return self._r[key]

    def __getattr__(self, name):
        return getattr(self._r, name)

    def __setattr__(self, name, value):
        if name in ["_r", "_opt_param_names"]:
            super().__setattr__(name, value)
        elif name in self._opt_param_names:
            return
        else:
            setattr(self._r, name, value)



# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _resolve_obs_df(df_dict, obs_cfg):
    """
    Return the DataFrame for one observable config entry, or None.

    Lookup order:
      1. If df_dict is a plain DataFrame, return it directly.
      2. If obs_cfg has "data_dict_key", use it as the dict key.
      3. Fall back to the first DataFrame whose columns contain both
         data_column and time_column.

    A replicate's ``Data`` function is what slices its rows out of a shared
    table: every ``load_*_data`` in Modules/Data.py already filters by the
    replicate's own keys before returning, so by the time a DataFrame reaches
    here it holds exactly the rows that replicate is scored against. Nothing
    model-specific belongs in this function.
    """
    d_col = obs_cfg["data_column"]
    t_col = obs_cfg["time_column"]
    if not isinstance(df_dict, dict):
        return df_dict if hasattr(df_dict, 'columns') else None
    data_key = obs_cfg.get("data_dict_key")
    if data_key is not None:
        return df_dict.get(data_key)
    return next(
        (v for v in df_dict.values()
         if hasattr(v, 'columns') and d_col in v.columns and t_col in v.columns),
        None,
    )


# ---------------------------------------------------------------------------
# Global parameters an event assigned survive r.reset()
# ---------------------------------------------------------------------------
#
# RoadRunner's reset() restores time, floating species and rate-rule values,
# but NOT a global parameter that an event assigned during the previous run.
# An arm whose events switch something on and leave it on -- a labelling
# fraction, a washout rate, a catheter drain -- therefore starts every
# simulation after the first from birth with that switch already thrown, and
# the objective stops being a function of the parameters alone: the first
# evaluation differs from every later one at the same point.
#
# Measured on a 48 h drug arm whose events set a labelling fraction, a drain
# and a washout rate: at the SAME parameter vector the first evaluation
# scored 216.798 and every later one 221.075. Nelder-Mead,
# believing x0 was 4.3 better than anything nearby, shrank onto it for 200
# iterations and reported x0 unchanged, while a direct scan showed the
# objective falling steeply away from it.
#
# The fix records each model's global parameter values once, when the Engine
# builds it, and run_all puts back any that differ after every reset(). Only
# parameters the run changed are touched, and assignment-rule parameters,
# which cannot be set, are skipped. A model built elsewhere is recorded the
# first time run_all sees it.

def remember_parameter_baseline(r):
    """Record r's settable global parameter values as its per-run start."""
    ids = list(r.getGlobalParameterIds())
    rules = set(r.getAssignmentRuleIds())
    idx = np.array([i for i, p in enumerate(ids) if p not in rules], dtype=int)
    vals = np.asarray(r.getGlobalParameterValues(), dtype=float)
    _model_cache.put(r, "_pyantigen_param_baseline", (ids, idx, vals[idx].copy()))


def restore_parameter_baseline(r):
    """Put back every settable global parameter that differs from the baseline.

    Returns the names restored (empty when nothing had changed).
    """
    base = _model_cache.get(r, "_pyantigen_param_baseline")
    if base is None:
        remember_parameter_baseline(r)
        return []
    ids, idx, vals = base
    cur = np.asarray(r.getGlobalParameterValues(), dtype=float)[idx]
    changed = np.flatnonzero(~((cur == vals) | (np.isnan(cur) & np.isnan(vals))))
    names = []
    for j in changed:
        name = ids[idx[j]]
        r[name] = float(vals[j])
        names.append(name)
    return names


def run_all(r, exp_num, experiment, df_dict, set_parameters=None, parameters=None,
            preequil_cache=None):
    """
    Run one simulation for *experiment* using the pre-built Tellurium model *r*
    and pre-loaded *df_dict*, optionally applying *parameters* first.

    With *preequil_cache* supplied, the leading untracked pre-dose block is
    resolved from the cache and the fitted parameters are applied *after* it
    rather than before. That reordering is what makes the block reusable, and it
    is sound only while those parameters cannot act before the first dose --
    which ``pyantigen.engine.Preequil_cache.verify_invariance`` establishes at startup and
    without which the cache is never enabled. With no cache the original order
    is used unchanged.

    Returns a results dict keyed by treatment label.
    """
    r.reset()
    # reset() leaves event-assigned global parameters at their end-of-run
    # values; see restore_parameter_baseline.
    restore_parameter_baseline(r)

    # Re-apply treatment-specific parameters which were wiped out by r.reset()
    update_params = experiment.get("Update_parameters")
    if update_params is not None:
        update_params(r, experiment)

    solver_settings  = experiment["Solver_settings"](experiment)
    observed_species = experiment["Observed_species"](r)
    label            = experiment.get("Label")

    # Must happen before the fitted parameters are applied: the cache key is the
    # pre-dose setup, which has to be free of them to be the same every
    # evaluation.
    if preequil_cache is not None:
        solver_settings = preequil_cache.apply(
            r, solver_settings, observed_species, label=label)

    if set_parameters is not None and parameters is not None:
        set_parameters(r, parameters)
        for hook in experiment.get("parameter_hooks", []):
            hook(r, parameters)

    # Propagate optimizer-dependent parameter relationships (e.g. a steady-state
    # coupling where two model parameters must move together but only one is
    # optimized). Update_parameters cannot do this — it runs at model-build
    # time, before the optimizer has chosen values, and it also sets initial
    # conditions we do not want to retouch every eval.
    update_opt = experiment.get("Update_opt_parameters")
    if update_opt is not None:
        update_opt(r, experiment, parameters)

    results = simulate(r, solver_settings, observed_species, label=label)

    return {label: {"results": results, "data": df_dict, "replicate": experiment}}


def set_parameters_from_dict(r, params):
    """Apply a name -> value dict to a Tellurium model."""
    for name, value in params.items():
        try:
            r[name] = value
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Concentrated (profile-out-sigma) Gaussian likelihood
# ---------------------------------------------------------------------------
#
# One objective serves both the fit and every diagnostic. For a block of n
# residuals with unknown sigma, the Gaussian NLL is
#
#     n*log(sigma) + SSE/(2 sigma^2) + (n/2) log(2 pi)
#
# which is minimized at the ML variance sigma^2 = SSE/n. Substituting that back
# eliminates sigma analytically and leaves
#
#     NLL = (n/2) * log(SSE/n)  +  (n/2) * (1 + log(2 pi))
#
# The second term depends only on n, so it cancels from every dNLL and shifts
# no minimum -- but it is a real part of the likelihood, so AIC/BIC and any
# cross-model comparison must add it back (``include_constant=True``).
#
# Why this is the right objective here:
#   * No chicken-and-egg. Older code fitted a weighted chi-square, estimated
#     sigma from the residuals at that optimum, then profiled a *different*
#     function -- so the reported optimum was not the minimizer of the curve
#     being profiled, and dNLL went negative.
#   * The log makes each block scale-free, which is the principled version of
#     "weight the experiments equally": a block measured in different units or
#     with a wider dynamic range can no longer dominate.
#   * dNLL is a genuine likelihood ratio, so the chi2(1)/2 = 1.9207 threshold
#     applies directly.
#
# Note the n_e/2 factor still means a 50-point block counts ten times a 5-point
# block. That is correct under a likelihood. Wanting them equal regardless of
# point count is a claim about correlated residuals within a block, and belongs
# in a correlated noise model -- not in a 1/n divide on a log-likelihood.

# Guards log(0) when a block fits exactly. Squared-residual units.
_SIGMA2_FLOOR = 1e-30

# Below this, a block's sigma is estimated from too little data to trust, and
# the (n/2)log(SSE/n) term is at risk of running away if the model can fit the
# block almost exactly. Warned about after the fit, not enforced.
_MIN_BLOCK_POINTS = 5


def _known_sigma_for(obs_cfg, obs_df=None, valid=None):
    """The sigma this observable *asserts*, or None to estimate it.

    Restores the explicit noise specifications as first-class known-sigma
    blocks. This is not a nicety: a block of one point cannot support a variance
    estimate at all -- its concentrated contribution is ``log|residual|``, which
    is unbounded below -- so a lone scalar constraint is only usable if its
    precision is asserted rather than inferred.

    Recognised, in priority order:
      * ``noise_column``  per-datapoint sigma from the data (PEtab style). The block is scored in units of those
                          sigmas, so its declared sigma is 1.0 (:func:`_point_sigma_for` supplies the per-point
                          values and :func:`_record_block` keeps ``sum ln sigma_i``);
      * ``noise_variable``  the sigma of each point is a column of the simulation (a model variable, e.g. an assignment rule
                          ``sigma_y := sd_abs + sd_rel * y``), read at the data times: scored like ``noise_column``, but the sigma
                          moves with the parameters (:func:`_model_sigma_for`; its derivative is in the AMICI gradient);
      * ``sigma_method="fixed"`` with ``sigma_value``.
    ``sigma_method="relative"`` is rejected (:func:`_reject_unsupported_noise`): it depends on the prediction, so it
    changes every evaluation and is not a fixed known sigma. Everything else estimates sigma.
    """
    if obs_cfg.get("noise_column") or obs_cfg.get("noise_variable"):
        return 1.0
    if obs_cfg.get("sigma_method") == "fixed":
        v = obs_cfg.get("sigma_value")
        if v is not None and float(v) > 0:
            return float(v)
    return None


def _point_sigma_for(obs_cfg, obs_df, valid):
    """The per-datapoint sigmas of an observable that names a ``noise_column``, aligned with the valid rows; None without one.

    Raises if the column is missing or any scored row has no usable sigma (not finite, or not positive): the likelihood
    is only the stated one if every point carries the sigma it was given, so there is nothing sensible to fall back to.
    """
    col = obs_cfg.get("noise_column")
    if not col:
        return None
    if obs_df is None or col not in getattr(obs_df, "columns", []):
        raise ValueError(
            f"loss_config observable {obs_cfg.get('observed_variable')!r}: noise_column {col!r} is not a column of its data. "
            "Fix the name or drop noise_column (the sigma is then estimated).")
    s = np.asarray(obs_df[col], dtype=float)
    if valid is not None:
        s = s[valid]
    bad = ~(np.isfinite(s) & (s > 0))
    if bad.any():
        raise ValueError(
            f"loss_config observable {obs_cfg.get('observed_variable')!r}: noise_column {col!r} has {int(bad.sum())} "
            f"scored row(s) that are not a positive finite sigma (first: {s[bad][0]!r}). Every scored point needs one.")
    return s


def _model_sigma_for(obs_cfg, result, t_sim, t_data, valid):
    """The per-datapoint sigmas of an observable that names a ``noise_variable``: that column of the simulation at the data times, on the valid
    rows. None without one.

    The sigma is a function of the parameters (PEtab's ``sd_abs + sd_rel * y`` with both estimated), so the scored block is ``0.5 sum w (r / sigma_i)^2 +
    sum w ln sigma_i`` with sigma_i of THIS evaluation. It is not a sum of squares of anything fixed: the residual form (Levenberg-Marquardt) refuses it.
    A sigma that is not positive and finite at some point makes the loss NaN there, as any failed evaluation does.
    """
    col = obs_cfg.get("noise_variable")
    if not col:
        return None
    if _RESIDUAL_SINK is not None:
        from pyantigen.engine.Analytic_gradient import AnalyticGradientError
        raise AnalyticGradientError(
            f"observable {obs_cfg.get('observed_variable')!r}: noise_variable={col!r} makes sigma depend on the parameters, so the loss is not a sum of "
            "squares and has no residual form; use L-BFGS-B or another gradient method")
    try:
        column = np.asarray(result[col], dtype=float)
    except Exception as exc:
        raise ValueError(f"loss_config observable {obs_cfg.get('observed_variable')!r}: noise_variable {col!r} is not a column of the simulation "
                         "(list it in the replicate's Observed_species)") from exc
    sigma = np.interp(t_data, t_sim, column)[valid]
    return np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nan)


def _reject_unsupported_noise(obs_cfg):
    """Raise for noise specifications the block objective cannot honour, instead of ignoring them.

    ``noise_formula`` (a model variable) and ``sigma_method="relative"`` (a fraction of the prediction) make sigma depend
    on the simulation, so the likelihood is not ``SSE / 2 sigma^2`` in a fixed sigma and its gradient has terms through
    sigma that the block objective, the exact gradient and the LM residual form do not have. They used to be accepted and
    to leave the objective every fit minimises unchanged, so a fit ran with the default noise model and nothing said so.
    """
    name = obs_cfg.get("observed_variable")
    if obs_cfg.get("noise_formula"):
        raise ValueError(
            f"loss_config observable {name!r}: noise_formula={obs_cfg['noise_formula']!r} is not supported by the likelihood "
            "blocks the fits minimise (a sigma that depends on the simulation is not implemented). Remove it, declare a "
            'sigma ("sigma_method": "fixed", "sigma_value"), or give a per-point sigma column ("noise_column").')
    if obs_cfg.get("sigma_method") == "relative":
        raise ValueError(
            f'loss_config observable {name!r}: sigma_method="relative" (sigma proportional to the prediction) is not '
            "supported by the likelihood blocks the fits minimise. Remove it, declare a sigma "
            '("sigma_method": "fixed", "sigma_value"), or give a per-point sigma column ("noise_column"), e.g. '
            "sigma_value times the measured value.")


def _sigma_floor_for(obs_cfg, t_data, y_data, y_sim_ref=None):
    """The data-derived sigma CAP this observable asserts, or ``(None, None)``.

    Unlike ``_known_sigma_for``, this does not replace the profiled sigma --
    see ``concentrated_nll`` -- it only bounds it above. The value is frozen
    the first time it is computed for a given observable and safe to look up
    on every objective evaluation thereafter; the lookup is cached in
    ``pyantigen.engine.Noise_floor`` so the LOOCV span search itself only ever runs
    once per observable.

    Must be called with ``t_data``/``y_data`` BEFORE any model-dependent mask
    (``valid = np.isfinite(y_pred) & ...``) is applied to them -- filtering by
    ``valid`` would leak model-dependence into a value that has to stay
    reusable across evaluations without depending on which parameter point
    produced this particular call.

    ``y_sim_ref``, if given, is the model's own predicted curve interpolated
    onto ``t_data`` (i.e. exactly ``y_pred`` at the call site, unfiltered).
    It is passed straight through to ``get_noise_floor``'s ``shape_reference``
    -- consulted only on the first (cache-miss) call for this observable, to
    calibrate the smallest LOESS window worth trusting against the model's
    own shape rather than the data's potentially-correlated noise; see that
    function and the ``pyantigen.engine.Noise_floor`` module docstring for why
    this one-time use doesn't reintroduce model-dependence into the frozen,
    per-evaluation value everything downstream actually reads.

    Returns ``(sigma_or_None, NoiseFloor_or_None)``. The ``NoiseFloor`` object
    carries the fitted curve for the progress-overlay plot; the fit only ever
    uses its ``.sigma``.
    """
    if not obs_cfg.get("sigma_floor_from_data"):
        return None, None
    key = (obs_cfg.get("data_dict_key"), obs_cfg.get("data_column"),
           obs_cfg.get("time_column"))
    nf = get_noise_floor(t_data, y_data, cache_key=key,
                         spans=obs_cfg.get("sigma_floor_spans"),
                         shape_reference=y_sim_ref)
    return (nf.sigma if nf is not None else None), nf


def _freeze_floor(known_sigma, sigma_floor, frozen_value):
    """Pin a floored block's sigma at *frozen_value* instead of re-concentrating.

    Used during profile-point evaluation, wired from :func:`evaluate_nll_fixed`
    down from :meth:`ParallelEvaluator.profile_batch`, so a floored block's
    sigma sits still for the whole nuisance re-optimization instead of being
    re-estimated at every point the profile visits -- that re-estimation is
    the self-forgiveness the floor exists to stop when it pushes sigma_hat
    *above* the floor, and is worth stopping just as much below it, where the
    floor itself has nothing to say.

    *frozen_value* is the block's own ``sigma_used`` at the fitted optimum
    (``min(sigma_hat_opt, floor)``; see :func:`block_sigmas`), not the raw
    floor constant. That matters: most floored blocks are *not* binding at a
    good optimum (``sigma_hat_opt`` already sits below the floor, which is
    exactly why the fit was allowed to reach it), and pinning those at the
    floor anyway would inflate every such block's term for the whole profile,
    not just far from the optimum where self-forgiveness is the actual risk --
    flattening the profile's true local sensitivity and reporting a large,
    spurious dNLL even a fraction of a Wald SE from the fitted value. Pinning
    at the block's own resolved value instead reproduces the concentrated
    likelihood exactly at the optimum (the anchor and the profile then agree
    there by construction) and only departs from it exactly where the block's
    fit genuinely degrades as the profiled parameter moves.

    The main fit and every other diagnostic (Wald, slice, Sobol) pass
    ``frozen_value=None`` and keep floored blocks profiled as before; only the
    profile passes supply one. A block with no floor (``sigma_floor is
    None``) is untouched either way, and a block with a true declared sigma
    (``known_sigma`` already set) is never overridden.
    """
    if known_sigma is None and sigma_floor is not None and sigma_floor_mode() == "fixed":
        # Fixed-sigma mode: a floored block is scored with the floor as a declared sigma, always. Its sigma then
        # depends on neither the parameters nor the profile (frozen_value is ignored: there is nothing to freeze),
        # so the fit, the profile and every diagnostic minimize one function. The floor itself is calibrated once
        # (pyantigen.engine.Noise_floor, against the model's shape at the first point) and must be shared between
        # processes with Noise_floor.export_cache / seed_cache.
        return float(sigma_floor), None
    if frozen_value is not None and known_sigma is None and sigma_floor is not None:
        return float(frozen_value), None
    return known_sigma, sigma_floor


def sigma_floor_mode():
    """How a data-floored block's sigma is resolved: ``"cap"`` (default) or ``"fixed"``.

    ``"cap"``: ``min(sigma_hat, floor)``, re-concentrated at every point (the floor only bounds it above).
    ``"fixed"``: the floor itself, as a known sigma. Set with the environment variable ``PYANTIGEN_SIGMA_FLOOR``
    (read at every call, so it reaches spawned workers too).
    """
    mode = os.environ.get("PYANTIGEN_SIGMA_FLOOR", "cap").strip().lower()
    return mode if mode in ("cap", "fixed") else "cap"


_SIGMA_FLOOR_MODES = ("cap", "fixed")


def _recalibrate_floors_at_optimum():
    """Forget the LOESS floors so the final re-evaluation recalibrates them at the fit, unless sigmas are fixed."""
    if sigma_floor_mode() != "fixed":
        _clear_noise_floor_cache()


def apply_sigma_floor_setting(optimizer_kwargs):
    """Make the spec's ``optimizer_kwargs["sigma_floor"]`` ("cap" | "fixed") the mode of this process and its workers.

    The spec is the source of truth: it is part of the fit's fingerprint and of the saved result. The mode itself
    travels in ``PYANTIGEN_SIGMA_FLOOR`` because that is what reaches spawned evaluator workers. An absent key leaves
    the environment as it is (so the variable alone still works, and the fingerprints see it either way); a key that
    contradicts a variable already set is an error, not a silent winner.

    "fixed" scores every data-floored block with its floor as a known sigma. The floor is calibrated once, against
    the model's shape at the first point evaluated, and then does not move: calibrate at x0 (or seed the cache with
    ``Noise_floor.seed_cache``) and the sigmas are those of x0. A different x0 is a different fit (x0 is in the fit
    fingerprint) and recalibrates the floors.
    """
    want = (optimizer_kwargs or {}).get("sigma_floor")
    if want is None:
        return sigma_floor_mode()
    want = str(want).strip().lower()
    if want not in _SIGMA_FLOOR_MODES:
        raise ValueError(f"optimizer_kwargs['sigma_floor'] must be one of {_SIGMA_FLOOR_MODES}, got {want!r}")
    have = os.environ.get("PYANTIGEN_SIGMA_FLOOR")
    if have is not None and have.strip().lower() in _SIGMA_FLOOR_MODES and have.strip().lower() != want:
        raise ValueError(f"optimizer_kwargs['sigma_floor'] is {want!r} but PYANTIGEN_SIGMA_FLOOR is {have!r}; "
                         "unset the variable or make them agree")
    os.environ["PYANTIGEN_SIGMA_FLOOR"] = want
    return want


def _apply_n_eff_scale(weights, n_eff_scale):
    """Rescale a block's per-point weights to state an effective sample size.

    A block contributes ``(n/2) log(SSE/n)`` to the concentrated NLL, where n is
    the sum of the per-point weights. Multiplying every weight by c leaves
    ``SSE/n`` untouched -- the mean squared residual, and so the estimated
    sigma, are unchanged -- and turns the multiplier into ``c*n/2``. So c is
    exactly a claim about how many INDEPENDENT observations the block carries,
    which is a coherent likelihood statement rather than an ad-hoc reweighting.

    ``n_eff_scale`` is read off a loss element:

      absent or 1.0   n independent points. The default, and the right answer
                      unless there is a reason.
      float c         c*n independent points. c < 1 says the residuals inside
                      this block are correlated, so it carries less information
                      than its point count suggests.
      "equalize"      the block counts as ONE observation whatever its n. This
                      is literally "divide this element's loss by its number of
                      data points": the multiplier becomes 1/2 for every block,
                      so a 60-point arm and a 6-point arm weigh the same.

    Read the caveat in the concentrated-likelihood note above before using
    "equalize". Under a likelihood more data SHOULD count for more, and once
    blocks no longer carry their own n the total is not a log-likelihood: dNLL
    can no longer be compared with 1.9207 and AIC/BIC lose their meaning. It is
    a legitimate thing to want when arms are not exchangeable -- a dense 60
    point time course and one steady-state number are not 60 versus 1 units of
    evidence about the same thing -- but it is bought at the cost of inference.
    """
    if n_eff_scale is None:
        return weights
    if isinstance(n_eff_scale, str):
        if n_eff_scale != "equalize":
            raise ValueError(
                f"n_eff_scale must be a positive number or 'equalize'; "
                f"got {n_eff_scale!r}")
        total = float(np.sum(weights))
        if total <= 0:
            return weights
        return np.asarray(weights, dtype=float) / total
    c = float(n_eff_scale)
    if c <= 0:
        raise ValueError(f"n_eff_scale must be positive; got {n_eff_scale!r}")
    return np.asarray(weights, dtype=float) * c


_RESIDUAL_SINK = None      # a list while LossGradient collects per-datum residuals sqrt(w)*r; None otherwise
_PREDICTION_SINK = None    # a list while LossGradient.gradient collects, per scored observable, what the chain rule needs


def _record_block(blocks, key, obs, residuals, weights, known_sigma=None,
                  sigma_floor=None, count_weights=None, log_sigma=None,
                  sigma_bounds=None, log_c=None):
    """Accumulate weighted SSE and effective count for one observable block.

    Entries are ``[weighted_sse, n_eff, known_sigma_or_None,
    sigma_floor_or_None]``. A block with a known sigma is scored with the
    plain Gaussian NLL and costs no parameter; one with a sigma_floor instead
    caps its profiled sigma at that data-derived value (see
    ``concentrated_nll``) and costs a parameter only while the cap does not
    bind; one with neither has its sigma fully profiled out.

    A block scored with a sigma on every datapoint (``noise_column``) passes ``weights = w / sigma_i^2`` (what multiplies
    ``r^2``, and what the residual and prediction sinks scale by), ``count_weights = w`` (what counts as data) and
    ``log_sigma = sum w ln sigma_i``, with ``known_sigma = 1``. Its entry then has a fifth element, ``log_sigma``, which
    :func:`concentrated_nll` adds: the block is ``0.5 sum w (r / sigma_i)^2 + sum w ln sigma_i`` exactly, which is what a
    PEtab likelihood with that noise is (up to ``n/2 ln 2 pi``). Such a block cannot be pooled with one that is not.

    A block whose sigma is estimated within bounds passes ``sigma_bounds`` (a :class:`SigmaBounds` or ``(lower, upper)``)
    and, when the sigma of its rows is ``c_i * s``, ``weights = w / c_i^2``, ``count_weights = w`` and
    ``log_c = sum w ln c_i``. The bounds go in the floor slot (the entry keeps four elements, so the per-point test on
    the fifth is unchanged) with ``log_c`` summed over the contributors. Every contributor of such a block must give the
    same bounds, and none may be pooled with a block that is not clamped.
    """
    if blocks is None:
        return
    count_w = weights if count_weights is None else count_weights
    bkey = (key, _short_obs_label(obs))
    if sigma_bounds is not None:
        if known_sigma is not None or sigma_floor is not None or log_sigma is not None:
            raise ValueError(f"block {bkey}: sigma_bounds (a sigma estimated within bounds) cannot be combined with a "
                             "declared sigma, a per-point sigma or a sigma floor")
        if not isinstance(sigma_bounds, SigmaBounds):
            sigma_bounds = make_sigma_bounds(*tuple(sigma_bounds)[:2])
        sigma_bounds = sigma_bounds._replace(log_c=0.0)
    acc = blocks.setdefault(bkey, [0.0, 0.0, known_sigma, sigma_bounds if sigma_bounds is not None else sigma_floor]
                            + ([0.0] if log_sigma is not None else []))
    if isinstance(acc[3], SigmaBounds) != (sigma_bounds is not None):
        raise ValueError(
            f"block {bkey} pools observables whose sigma is estimated within bounds (sigma_bounds) with observables whose "
            "sigma is not; a block has one noise rule, so give them separate sigma_pool / sigma_block names.")
    if sigma_bounds is not None and (acc[3].lower, acc[3].upper) != (sigma_bounds.lower, sigma_bounds.upper):
        raise ValueError(f"block {bkey} pools observables with different sigma_bounds: "
                         f"{(acc[3].lower, acc[3].upper)} and {(sigma_bounds.lower, sigma_bounds.upper)}")
    if (len(acc) >= 5) != (log_sigma is not None):
        raise ValueError(
            f"block {bkey} pools observables with a per-point sigma (noise_column) and observables without one; a block's "
            "sigma is either one number or one per point, so give the per-point ones their own sigma_block / sigma_pool.")
    acc[0] += float(np.dot(weights, np.asarray(residuals, dtype=float) ** 2))
    acc[1] += float(np.sum(count_w))
    if log_sigma is not None:
        acc[4] += float(log_sigma)
    if sigma_bounds is not None and log_c:
        acc[3] = acc[3]._replace(log_c=acc[3].log_c + float(log_c))
    if _RESIDUAL_SINK is not None:     # the residual form of the loss (Analytic_gradient.LossGradient.residual_jacobian)
        _RESIDUAL_SINK.append((bkey, np.sqrt(np.asarray(weights, dtype=float)) * np.asarray(residuals, dtype=float)))
    # Pooled blocks must agree: if any contributor asserts a sigma or a floor,
    # the pool keeps it. Mixing asserted/floored/estimated noise in one pool is
    # a spec error, so the first assertion of each kind wins and stays -- no
    # current loss_config pools a floored observable with a differently-
    # sourced one, so this is a documented caveat rather than a hardened rule.
    if acc[2] is None and known_sigma is not None:
        acc[2] = known_sigma
    if acc[3] is None and sigma_floor is not None:
        acc[3] = sigma_floor


def _block_log_sigma(v):
    """``sum w ln sigma_i`` of a per-point-sigma block (see :func:`_record_block`); 0 for every other block."""
    return float(v[4]) if len(v) >= 5 else 0.0


def _unpack_block(v):
    """(sse, n, known_sigma, sigma_floor) from a 2/3/4-element block entry."""
    if len(v) >= 4:
        return float(v[0]), float(v[1]), v[2], v[3]
    if len(v) >= 3:
        return float(v[0]), float(v[1]), v[2], None
    return float(v[0]), float(v[1]), None, None


# --- the per-block sigma terms -----------------------------------------------------------------------------------------
#
# A block whose sigma is estimated contributes -log L at its best sigma, without 1/2 ln 2 pi per row:
#
#   profiled_sigma_term   sigma over (0, inf):          0.5 n ln(SSE/n)                          (also without the n/2)
#   clamped_sigma_term    sigma over [lower, upper]:     n ln s* + SSE / (2 s*^2) + sum w ln c_i,   s* = clip(sqrt(SSE/n), lower, upper)
#
# The clamped value follows the declared-sigma and cap convention (n ln sigma + SSE / (2 sigma^2) kept), so inside its bounds it
# is the profiled value + n/2 (+ sum w ln c_i). include_constant=True adds what each leaves out -- n/2 (1 + ln 2 pi) for a profiled
# block, n/2 ln 2 pi for a clamped one -- so with it the two agree inside the bounds, and both are the PEtab / AMICI -log L.


SigmaBounds = namedtuple("SigmaBounds", ["lower", "upper", "log_c"], defaults=[0.0])
SigmaBounds.__doc__ = (
    "Bounds [lower, upper] (linear units) of a block's estimated sigma, and the block's sum w ln c_i when the sigma of its rows "
    "is c_i * s. Held in the sigma_floor slot of a block entry (a float there is a cap, a different rule; see block_term).")


def make_sigma_bounds(lower, upper, log_c=0.0, name=None):
    """A checked :class:`SigmaBounds`. ``None`` stands for 0 (lower) or infinity (upper).

    Raises ValueError for a lower bound that is negative or not finite, an upper bound that is NaN or not positive, and
    lower > upper. lower == upper is allowed: the sigma is then that number (state ``"clamped_fixed"``).
    """
    what = f" of {name!r}" if name is not None else ""
    lo = 0.0 if lower is None else float(lower)
    hi = np.inf if upper is None else float(upper)
    if not np.isfinite(lo) or lo < 0.0:
        raise ValueError(f"sigma_bounds{what}: the lower bound must be a finite number >= 0, got {lower!r}")
    if np.isnan(hi) or hi <= 0.0:
        raise ValueError(f"sigma_bounds{what}: the upper bound must be > 0 (None for no upper bound), got {upper!r}")
    if lo > hi:
        raise ValueError(f"sigma_bounds{what}: the lower bound {lo!r} is above the upper bound {hi!r}")
    return SigmaBounds(lo, hi, float(log_c))


def profiled_sigma_term(sse, n):
    """``(value, dvalue_dsse, sigma_hat)`` of a block whose sigma is profiled out over (0, inf): no bounds, no clamping.

    ``value = 0.5 n ln(max(SSE/n, 1e-30))`` (the n/2 that -log L at sigma_hat also has is left out, as it always was;
    ``include_constant=True`` adds it back). On the ``_SIGMA2_FLOOR`` plateau (SSE/n <= 1e-30) the value is constant and its
    derivative 0. *n* must be > 0.
    """
    s2 = max(sse / n, _SIGMA2_FLOOR)
    d = n / (2.0 * sse) if sse / n > _SIGMA2_FLOOR else 0.0
    return 0.5 * n * np.log(s2), d, float(np.sqrt(s2))


def clamped_sigma_term(sse, n, lower, upper, log_c_sum=0.0):
    """``(value, dvalue_dsse, sigma_used, state)`` of a block whose sigma is profiled out over ``[lower, upper]``.

    *sse* is ``sum w (r_i / c_i)^2`` (residuals scored with weights ``w / c_i^2``), *n* is ``sum w`` (rows, not weights),
    *log_c_sum* is ``sum w ln c_i`` (0 when every c_i is 1). Then ``sigma_used = clip(sqrt(max(SSE/n, 1e-30)), lower, upper)``
    and ``value = n ln sigma_used + SSE / (2 sigma_used^2) + log_c_sum``: -log L of the rows at sigma_used, without
    1/2 ln 2 pi per row. ``dvalue/dSSE = 1 / (2 sigma_used^2)`` in every state; value and derivative are continuous at both
    bounds (inside, sigma_used moves with SSE but the value is stationary in it; at a bound it does not move).

    ``state``: ``"clamped_free"`` (inside the bounds), ``"clamped_lower"`` / ``"clamped_upper"`` (at a bound),
    ``"clamped_fixed"`` (lower == upper: sigma is that number whatever the data). Inside the bounds the value is computed as
    ``0.5 n ln(max(SSE/n, 1e-30)) + n/2 + log_c_sum`` -- the expression and floor of :func:`profiled_sigma_term` -- so
    ``clamped_sigma_term(S, n, 0, None)`` is the profiled term + n/2 for every S >= 0, S = 0 included.

    SSE/n at or below the floor with a lower bound that does not hold sigma above it (lower = 0, say) warns: sigma is then the
    floor 1e-15, not an estimate. Raises ValueError for n <= 0 and for bounds :func:`make_sigma_bounds` refuses.
    """
    if not n > 0:
        raise ValueError(f"clamped_sigma_term: n must be > 0, got {n!r}")
    b = make_sigma_bounds(lower, upper)
    lo, hi = b.lower, b.upper
    if lo == hi:
        s = lo
        return n * np.log(s) + sse / (2.0 * s * s) + log_c_sum, 1.0 / (2.0 * s * s), s, "clamped_fixed"
    s2 = max(sse / n, _SIGMA2_FLOOR)
    sigma_hat = float(np.sqrt(s2))
    if sigma_hat < lo:
        s, state = lo, "clamped_lower"
    elif sigma_hat > hi:
        s, state = hi, "clamped_upper"
    else:
        if not sse / n > _SIGMA2_FLOOR:
            warnings.warn(f"clamped sigma: SSE/n = {sse / n!r} with lower bound {lo!r}, so sigma is the floor {sigma_hat!r}, "
                          "not an estimate; give the noise parameter a positive lower bound", RuntimeWarning, stacklevel=2)
            d = 0.0
        else:
            d = n / (2.0 * sse)
        return 0.5 * n * np.log(s2) + 0.5 * n + log_c_sum, d, sigma_hat, "clamped_free"
    return n * np.log(s) + sse / (2.0 * s * s) + log_c_sum, 1.0 / (2.0 * s * s), s, state


BlockTerm = namedtuple("BlockTerm", ["value", "dvalue_dsse", "sigma", "cost", "state", "constant"])


def block_term(v):
    """One block's term in :func:`concentrated_nll` and what is reported about it, or None for a block with no rows.

    Returns ``BlockTerm(value, dvalue_dsse, sigma, cost, state, constant)``. This is the one place the per-block formulas
    live: the objective, its SSE derivative (:func:`concentrated_nll_dsse`), the panel titles (:func:`_block_title_stats`),
    the clamped branches of :func:`describe_nll_terms` and the NLLTERM lines read it. ``constant`` is what
    ``include_constant=True`` adds: 1/2 ln 2 pi per row, plus n/2 for a profiled block (its value leaves that out).

    Branches, by the block's entry: a declared sigma (``known_sigma`` set); a clamped sigma (a :class:`SigmaBounds` in the
    floor slot, :func:`clamped_sigma_term`, costs 1 at a bound too); a cap (a float floor: ``min(sigma_hat, floor)``, costs 0
    while it binds); otherwise profiled (:func:`profiled_sigma_term`).
    """
    sse, n, ks, floor = _unpack_block(v)
    if n <= 0:
        return None
    c2pi = 0.5 * n * np.log(2.0 * np.pi)
    if ks is None and isinstance(floor, SigmaBounds):
        value, d, s, state = clamped_sigma_term(sse, n, floor.lower, floor.upper, floor.log_c)
        return BlockTerm(value, d, s, 1, state, c2pi)
    sigma, cost, state = _block_sigma_resolution(sse, n, ks, floor)
    if ks is not None:
        ks = max(float(ks), 1e-300)
        # n*log(ks) is unconditional, matching the floor branch below --
        # a genuinely declared sigma never depends on the fitted
        # parameters, so this is a true per-block constant that moves no
        # minimizer or gradient in the live fit (safe to always include).
        # A frozen-floor block also arrives in this branch (see
        # pyantigen.engine.Optimize._freeze_floor) with a sigma pinned from the
        # fit, not literally declared, so its n*log(sigma) is exactly the
        # term the floor branch would have kept had it not been
        # converted here -- dropping it (as this branch used to, behind
        # include_constant) silently detached the profile's frozen NLL
        # from the unfrozen one it is supposed to reproduce exactly at
        # the optimum, by sum(n*log(sigma_used)) over every floored
        # block -- thousands of nats on a spec with many tightly-floored
        # SILK blocks.
        return BlockTerm(n * np.log(ks) + sse / (2.0 * ks * ks) + _block_log_sigma(v),
                         1.0 / (2.0 * ks ** 2), sigma, cost, state, c2pi)
    if floor is not None:
        sigma_hat = np.sqrt(max(sse / n, _SIGMA2_FLOOR))
        fl = max(float(floor), 1e-300)
        sigma_used = min(sigma_hat, fl)
        if sigma_hat > fl:
            d = 1.0 / (2.0 * fl ** 2)
        else:
            d = n / (2.0 * sse) if sse / n > _SIGMA2_FLOOR else 0.0
        return BlockTerm(n * np.log(sigma_used) + sse / (2.0 * sigma_used * sigma_used), d, sigma, cost, state, c2pi)
    value, d, _sigma_hat = profiled_sigma_term(sse, n)
    return BlockTerm(value, d, sigma, cost, state, 0.5 * n * (1.0 + np.log(2.0 * np.pi)))


def _clamp_for(obs_cfg, obs_df, valid, count_weights, scored_weights, known_sigma, sigma_floor):
    """``(SigmaBounds or None, scored_weights, log_c)`` for one observable of a loss_config.

    ``"sigma_bounds": [lower, upper]`` (linear units; None for an open end) makes the observable's block a clamped one: its
    sigma is estimated within those bounds (:func:`clamped_sigma_term`). Observables that share one noise parameter share a
    block through ``sigma_pool`` and must give the same bounds. When the sigma of a row is ``c_i * s``, give
    ``"sigma_factor": c`` (one number for every row) or ``"sigma_factor_column": "<data column>"`` (one per row): the
    residuals are then scored with weights ``w / c_i^2`` while each row still counts ``w`` (the caller passes
    ``count_weights``), so ``sigma_hat = sqrt(sum w (r_i / c_i)^2 / sum w)``, and ``log_c = sum w ln c_i`` is added to the
    block's value. Without ``sigma_bounds`` nothing changes.
    """
    bounds = obs_cfg.get("sigma_bounds")
    name = obs_cfg.get("observed_variable")
    factor, factor_col = obs_cfg.get("sigma_factor"), obs_cfg.get("sigma_factor_column")
    if bounds is None:
        if factor is not None or factor_col:
            raise ValueError(f"loss_config observable {name!r}: sigma_factor / sigma_factor_column need sigma_bounds")
        return None, scored_weights, None
    if known_sigma is not None or sigma_floor is not None or obs_cfg.get("sigma_floor_from_data"):
        raise ValueError(
            f"loss_config observable {name!r}: sigma_bounds estimates the sigma within bounds, so it cannot be combined with a "
            "declared sigma (noise_column, noise_variable, sigma_method='fixed') or with sigma_floor_from_data (a cap)")
    try:
        lower, upper = bounds
    except (TypeError, ValueError):
        raise ValueError(f"loss_config observable {name!r}: sigma_bounds must be [lower, upper], got {bounds!r}") from None
    sb = make_sigma_bounds(lower, upper, name=name)
    if factor is not None and factor_col:
        raise ValueError(f"loss_config observable {name!r}: give sigma_factor or sigma_factor_column, not both")
    count_weights = np.asarray(count_weights, dtype=float)
    if factor_col:
        if obs_df is None or factor_col not in getattr(obs_df, "columns", []):
            raise ValueError(f"loss_config observable {name!r}: sigma_factor_column {factor_col!r} is not a column of its data")
        c = np.asarray(obs_df[factor_col], dtype=float)
        if valid is not None:
            c = c[valid]
    elif factor is not None:
        c = np.full(count_weights.shape, float(factor))
    else:
        return sb, scored_weights, 0.0
    bad = ~(np.isfinite(c) & (c > 0))
    if bad.any():
        raise ValueError(f"loss_config observable {name!r}: {int(bad.sum())} scored row(s) have a sigma factor that is not a "
                         f"positive finite number (first: {c[bad][0]!r})")
    return sb, np.asarray(scored_weights, dtype=float) / c ** 2, float(np.dot(count_weights, np.log(c)))


_SIGMA_BOUNDS_KEYS = ("sigma_bounds", "sigma_factor", "sigma_factor_column")


def _sigma_bounds_settings(groups, replicates):
    """``(group, element index, simulation, observable, {key: value})`` for every loss_config observable that sets any of
    ``sigma_bounds``, ``sigma_factor``, ``sigma_factor_column``. A loss_config that is a function of the replicate is read
    with the replicate of the element's first simulation that *replicates* holds, as :func:`Fit_cache.loss_fingerprint`
    reads it; an element with no such replicate is skipped."""
    out = []
    for g_name, g_config in sorted((groups or {}).items(), key=lambda kv: str(kv[0])):
        for i, elem in enumerate((g_config or {}).get("loss_elements", [])):
            sims = elem.get("simulations") or [elem.get("data_simulation") or elem.get("simulation")]
            sim = next((x for x in sims if x in (replicates or {})), sims[0] if sims else None)
            lc = elem.get("loss_config")
            if callable(lc):
                if replicates is None or sim not in replicates:
                    continue
                lc = lc(replicates[sim])
            for oc in (lc or {}).get("observables", []):
                cfg = {k: oc.get(k) for k in _SIGMA_BOUNDS_KEYS if oc.get(k) is not None}
                if cfg:
                    out.append((str(g_name), i, sim, oc.get("observed_variable"), cfg))
    return out


def _clamped_observables(groups, replicates):
    """``(simulation, observable)`` of every loss_config observable that declares ``sigma_bounds``."""
    return [(sim, obs) for _g, _i, sim, obs, cfg in _sigma_bounds_settings(groups, replicates) if "sigma_bounds" in cfg]


def sigma_bounds_fingerprint(groups, replicates):
    """Hash of the ``sigma_bounds`` / ``sigma_factor`` / ``sigma_factor_column`` settings of a loss configuration, or None
    when no observable sets any of them.

    Passed to :func:`Fit_cache.fit_fingerprint` and :func:`Profile_checkpoint.spec_fingerprint` as ``sigma_bounds_hash``.
    None leaves both hashes exactly as they were, so fits and profile points cached without clamped blocks stay valid;
    a change of bounds or factors gives a new hash, so a fit or point computed under other bounds is not reused.
    """
    import hashlib
    import json

    def _num(x):
        if x is None or isinstance(x, str):
            return x
        try:
            x = float(x)
        except (TypeError, ValueError):
            return repr(x)
        return round(x, 12) if np.isfinite(x) else repr(x)

    rows = []
    for g, i, sim, obs, cfg in _sigma_bounds_settings(groups, replicates):
        b = cfg.get("sigma_bounds")
        if isinstance(b, (list, tuple)):
            b = [_num(x) for x in b]
        elif b is not None:
            b = repr(b)
        rows.append([g, i, str(sim), str(obs), b, _num(cfg.get("sigma_factor")), cfg.get("sigma_factor_column")])
    if not rows:
        return None
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _block_sigma_resolution(sse, n, known_sigma, sigma_floor=None):
    """(sigma_used, param_cost, state) for one block -- the single place that
    decides what sigma a block actually uses and whether it costs a parameter.

    ``state`` is one of ``"estimated"``, ``"declared"``, ``"floored_binding"``
    or ``"floored_free"``. A binding floor costs 0 parameters: at the point
    being evaluated the model cannot reach the data's own noise floor, so
    nothing about sigma was estimated at the margin -- the same reasoning that
    makes a declared sigma free. A non-binding floor behaves exactly like an
    ordinary profiled sigma and costs 1. The binding test uses a small
    relative epsilon since this only affects display/AIC classification, never
    the value used in the live objective (``concentrated_nll`` uses ``min()``
    directly and needs no epsilon).

    A clamped block (*sigma_floor* a :class:`SigmaBounds`) is ``"clamped_free"``, ``"clamped_lower"``, ``"clamped_upper"``
    or ``"clamped_fixed"`` (:func:`clamped_sigma_term`) and costs 1 in every state: its noise parameter is estimated, and a
    bound it reaches is the estimate, not a value given in advance. This differs on purpose from a binding cap (cost 0).
    """
    sigma_hat = float(np.sqrt(max(sse / n, _SIGMA2_FLOOR))) if n > 0 else 0.0
    if known_sigma is not None:
        return float(known_sigma), 0, "declared"
    if isinstance(sigma_floor, SigmaBounds):
        if n <= 0:
            return 0.0, 1, "clamped_free"
        _value, _d, s, state = clamped_sigma_term(sse, n, sigma_floor.lower, sigma_floor.upper, sigma_floor.log_c)
        return s, 1, state
    if sigma_floor is not None:
        floor = float(sigma_floor)
        if sigma_hat > floor * (1.0 + 1e-9):
            return floor, 0, "floored_binding"
        return sigma_hat, 1, "floored_free"
    return sigma_hat, 1, "estimated"


def concentrated_nll(blocks, include_constant=False):
    """Gaussian NLL over *blocks*.

    Blocks without a declared sigma have theirs profiled out analytically
    (``(n/2)log(SSE/n)``); blocks with a known sigma get the plain Gaussian NLL
    (``SSE/(2*sigma^2)``). A block with a sigma_floor instead of a known sigma
    caps its profiled sigma at that data-derived value: ``sigma_used =
    min(sigma_hat, sigma_floor)``, the constrained-profile-likelihood solution
    (the unconstrained NLL is monotonically decreasing in sigma up to
    sigma_hat, so capping below it puts the constrained optimum exactly at the
    cap).

    That third branch is computed with its OWN inline formula -- it does not
    switch between the profiled and known formulas above. Those two strip
    different constants from the full NLL: the profiled branch's stripped
    ``n/2`` is a true constant only because it is always evaluated at
    sigma_hat; the known branch's stripped ``n*log(sigma)`` is a true constant
    only because sigma is fixed. sigma_used here is sometimes one, sometimes
    the other, so neither stripping is valid across the whole branch --
    switching between the two existing formulas at the cap boundary leaves a
    jump of ``n*(log(floor) - 0.5)`` nats exactly where a parameter could cross
    it mid-optimization. Keeping ``n*log(sigma_used)`` in the formula
    unconditionally is what keeps this branch continuous, in both value and
    derivative w.r.t. SSE, at the switch (and means a floored block that never
    binds still differs from the plain-profiled value by a constant ``+n/2``
    -- fixed for the life of the block, so it moves no minimizer or gradient).

    A block whose entry holds a :class:`SigmaBounds` has its sigma profiled
    out within those bounds (:func:`clamped_sigma_term`), with the cap's
    convention: ``n*log(s*) + SSE/(2*s*^2)``, so inside its bounds it is the
    profiled value ``+n/2``. Every branch is computed by :func:`block_term`.
    ``include_constant=True`` adds each block's ``constant`` (1/2 ln 2 pi
    per row and, for a profiled block, the n/2 its value leaves out), so the
    result is the full -log L and a clamped block inside its bounds equals
    the profiled one.

    *blocks* maps a key to ``[weighted_sse, n_eff, known_sigma_or_None,
    sigma_floor_or_None]``. Returns ``0.0`` for an empty mapping so a spec with
    no resolvable data does not silently produce ``nan``.
    """
    total = 0.0
    for key, v in blocks.items():
        t = block_term(v)
        if t is None:
            if isinstance(_unpack_block(v)[3], SigmaBounds):
                warnings.warn(f"clamped block {key} has no scored rows: it adds nothing to the objective and is not "
                              "counted in k", RuntimeWarning, stacklevel=2)
            continue
        total += t.value
        if include_constant:
            total += t.constant
    return float(total)


def concentrated_nll_dsse(blocks):
    """``{block: dNLL/dSSE}``: how each block's term in :func:`concentrated_nll` moves with its weighted SSE.

    Mirrors ``concentrated_nll`` branch by branch, so the two cannot drift apart silently (tests compare them):
    a declared sigma gives ``1/(2 sigma^2)``; a profiled sigma ``n/(2 SSE)`` (zero on the ``_SIGMA2_FLOOR`` plateau);
    a floored block is profiled until the cap binds, and ``1/(2 floor^2)`` from then on; a clamped block
    ``1/(2 sigma_used^2)`` (:func:`clamped_sigma_term`). Read from :func:`block_term`.
    """
    out = {}
    for key, v in blocks.items():
        t = block_term(v)
        out[key] = 0.0 if t is None else t.dvalue_dsse
    return out


def block_sigmas(blocks):
    """Sigma per block: the ML estimate, the declared value, or the
    floor-capped estimate, whichever applies (see ``_block_sigma_resolution``).

    The ML estimate is deliberately not degrees-of-freedom corrected -- a
    corrected sigma substituted back into the concentrated form would no longer
    be the profile likelihood, and the 1.9207 threshold would stop being exact.
    """
    out = {}
    for key, v in blocks.items():
        sse, n, ks, floor = _unpack_block(v)
        if n <= 0:
            continue
        sigma_used, _cost, _state = _block_sigma_resolution(sse, n, ks, floor)
        out[key] = sigma_used
    return out


def known_sigma_blocks(blocks):
    """Keys whose sigma was declared rather than estimated.

    Declared-only, deliberately: this is used to exempt blocks from the
    "unbounded below as SSE -> 0" warning below, and a sigma_floor bounds
    sigma from ABOVE, not below -- it gives no protection against that failure
    mode, so a floor-capped block (even a binding one) stays out of this set.
    Use ``zero_cost_sigma_blocks`` for "does this block cost a parameter."
    """
    return {k for k, v in blocks.items() if _unpack_block(v)[2] is not None}


def zero_cost_sigma_blocks(blocks):
    """Keys that cost no parameter in ``effective_k``: a declared sigma, or a
    currently-binding sigma_floor. Built from the same resolution
    ``effective_k`` uses, so the two numbers can never drift apart."""
    out = set()
    for k, v in blocks.items():
        sse, n, ks, floor = _unpack_block(v)
        if n <= 0:
            continue
        _sigma, cost, _state = _block_sigma_resolution(sse, n, ks, floor)
        if cost == 0:
            out.add(k)
    return out


def block_sigma_states(blocks):
    """{key: state} per block -- "estimated", "declared", "floored_binding" or
    "floored_free" -- for display (progress-plot tags, fit-summary printout)."""
    out = {}
    for k, v in blocks.items():
        sse, n, ks, floor = _unpack_block(v)
        if n <= 0:
            continue
        _sigma, _cost, state = _block_sigma_resolution(sse, n, ks, floor)
        out[k] = state
    return out


def total_points(blocks):
    """Effective number of data points across every block."""
    return float(sum(_unpack_block(v)[1] for v in blocks.values()))


def effective_k(param_names, blocks):
    """Parameters an information criterion must charge for.

    The estimated parameters *plus* one sigma for every block whose sigma is
    estimated AT THE MARGIN -- ordinary profiled blocks, and floor-capped
    blocks whose cap is not currently binding. Profiling sigma out
    analytically makes it invisible in the objective but does not make it
    free -- it is still fitted from the same data. A block with a declared
    sigma, or a floor-capped block whose cap IS binding, costs nothing:
    nothing about sigma was estimated from the data at that point.
    """
    n_est = 0
    for v in blocks.values():
        sse, n, ks, floor = _unpack_block(v)
        if n <= 0:
            continue
        _sigma, cost, _state = _block_sigma_resolution(sse, n, ks, floor)
        n_est += cost
    return len(param_names) + n_est


def collect_loss_blocks(
    sim_results, groups, replicates, param_names, p_lin, p_dict,
    trace_collector=None, loss_components=None, seen=None,
    frozen_sigmas=None,
):
    """Walk every loss element in *groups* and return ``{block: [sse, n]}``.

    Mirrors :func:`accumulate_group_nll`'s traversal so the concentrated
    likelihood and the legacy weighted objective always see the same elements,
    but keys blocks by the element's own identity rather than by any display
    label -- the fit and the diagnostics must agree on block identity or their
    sigmas would not correspond.

    **Pooling.** A loss element may declare ``"sigma_block": "<name>"`` to share
    one estimated sigma with every other element carrying the same name. Default
    is one block per simulation, which is right when each simulation has its own
    noise process -- but wrong, and sometimes catastrophically so, when several
    arms of one trial were measured on one assay:

      * A block's contribution is ``(n/2)log(SSE/n)``, which runs to -inf as
        SSE -> 0. Blocks of 1-3 points are easy for a flexible model to fit
        almost exactly, so they can hijack the objective. Pooling them raises n
        and removes the cliff.
      * Every block costs a parameter in AIC/BIC. A spec with 12 two-point
        blocks spends 12 parameters on noise alone, which can approach the total
        number of data points.

    Pooling arms that genuinely share a noise process fixes both at once, and is
    the more defensible model besides.

    **Pooling observables.** The same applies to observables of one simulation:
    each observable entry of a loss_config is its own block (its own sigma) unless
    it declares ``"sigma_pool": "<name>"``. Entries with the same name -- within
    a loss_config, or across the elements of one ``sigma_block`` -- share ONE
    sigma, estimated from all their residuals together. That is PEtab's single
    noise parameter in every ``noiseFormula``, and the fix for many observables
    with a handful of points each. The two options compose: ``sigma_block`` pools
    one observable across simulations, ``sigma_pool`` pools observables, and
    both together pool everything. Blocks are keyed ``(element or sigma_block,
    pool name or observable)``; see :func:`_pool_label_source`.

    If *seen* is a set, the pre-pooling ``(element, observable)`` identity of
    every contributing block is added to it. Block count cannot measure data
    coverage once elements share a sigma_block, so coverage checks must count
    these instead.

    ``frozen_sigmas`` is passed straight through to every element's sigma
    resolution -- see :func:`_freeze_floor`.
    """
    blocks = {}
    for g_name, g_config in groups.items():
        for idx, elem in enumerate(g_config.get("loss_elements", [])):
            lc_fn = elem.get("loss_config")
            is_composite = elem.get("type") == "composite" or "simulations" in elem

            if is_composite:
                sub_sims = elem.get("simulations", [])
                sub_results = [
                    {
                        "results": sim_results[s]["results"],
                        "replicate": replicates[s],
                        "df_dict": sim_results[s]["data"],
                    }
                    for s in sub_sims if s in sim_results
                ]
                data_sim = elem.get("data_simulation") or (sub_sims[0] if sub_sims else None)
                if not sub_results or data_sim not in sim_results:
                    continue
                lc = lc_fn(replicates[data_sim]) if callable(lc_fn) else lc_fn
                key = f"{g_name}_composite_{idx}"
                loss_val = loss_function_composite(
                    p_lin, sub_results, sim_results[data_sim]["data"],
                    key, elem, param_names, loss_config=lc,
                    trace_collector=trace_collector, blocks=blocks,
                    block_key=elem.get("sigma_block") or key, seen=seen,
                    n_eff_scale=elem.get("n_eff_scale"),
                    frozen_sigmas=frozen_sigmas,
                )
            else:
                sim = elem.get("simulation")
                if sim not in sim_results:
                    continue
                lc = lc_fn(replicates[sim]) if callable(lc_fn) else lc_fn
                key = sim
                loss_val = loss_function_evaluated(
                    p_dict, {f"{g_name} · {sim}": sim_results[sim]}, param_names,
                    loss_config=lc, trace_collector=trace_collector,
                    blocks=blocks, block_key=elem.get("sigma_block") or key,
                    seen=seen, n_eff_scale=elem.get("n_eff_scale"),
                    frozen_sigmas=frozen_sigmas,
                )

            if loss_components is not None:
                loss_components[key] = loss_val

    return blocks


def loss_function_evaluated(
    param_dict,
    results_dict,
    param_names,
    loss_config=None,
    fixed_sigmas=None,
    debug=False,
    trace_collector=None,
    blocks=None,
    block_key=None,
    seen=None,
    n_eff_scale=None,
    frozen_sigmas=None,
):
    """
    Evaluate the loss for already simulated results.

    If *blocks* is a dict, the weighted sum of squared residuals and the
    effective point count are recorded into it under
    ``(block_key or exp_id, observable_label)``.  That is everything
    :func:`concentrated_nll` needs, and it is captured before any sigma branch
    runs, so it does not depend on ``loss_type`` or on which sigma heuristic
    fired.  *block_key* lets the caller pin a stable identity for the element
    even when ``results_dict`` is keyed by a display label.

    *frozen_sigmas*, when given, is a ``{(block_key_or_exp_id, obs_label):
    sigma_used}`` lookup (see :func:`block_sigmas`) consulted for every
    floored observable -- see :func:`_freeze_floor`.
    """
    loss_config = loss_config or {}
    observables_config = loss_config.get("observables", [])
    if not observables_config:
        raise ValueError(
            "loss_config must provide an 'observables' list specifying how to "
            "map Tellurium output to data columns.\n"
        )

    total_loss = 0.0
    for label, item in results_dict.items():
        result   = item["results"]
        item_df  = item["data"]
        exp_id   = label

        t_sim = np.asarray(result["time"])
        _eval_cache = {"local_dict": None, "cols": None}

        def _ensure_eval_context():
            if _eval_cache["local_dict"] is not None:
                return _eval_cache["local_dict"], _eval_cache["cols"]
            local_dict = {"np": np, "time": t_sim}
            if hasattr(result, "colnames"):
                cols = result.colnames
            elif hasattr(result, "dtype") and result.dtype.names:
                cols = result.dtype.names
            else:
                cols = []
            for col in cols:
                local_dict[col] = np.asarray(result[col])
                if col.startswith('[') and col.endswith(']'):
                    local_dict[col[1:-1]] = np.asarray(result[col])
            local_dict.update(param_dict)
            _eval_cache["local_dict"] = local_dict
            _eval_cache["cols"] = cols
            return local_dict, cols

        for obs_cfg in observables_config:
            obs   = obs_cfg["observed_variable"]
            d_col = obs_cfg["data_column"]
            t_col = obs_cfg["time_column"]

            obs_df = _resolve_obs_df(item_df, obs_cfg)
            if obs_df is None:
                continue

            if d_col not in obs_df.columns or t_col not in obs_df.columns:
                continue

            y_data = np.asarray(obs_df[d_col])
            t_data = np.asarray(obs_df[t_col])

            obs_col = None      # the result column, when the observable IS one (then d(prediction)/d(theta) is that column's)
            try:
                if callable(obs):
                    y_sim = np.asarray(obs(result))
                elif isinstance(obs, str):
                    local_dict, cols = _ensure_eval_context()
                    if obs in cols:
                        obs_col = obs
                        y_sim = np.asarray(result[obs])
                    else:
                        eval_obs = str(obs)
                        for col in cols:
                            if col.startswith('[') and col.endswith(']'):
                                eval_obs = eval_obs.replace(col, col[1:-1])
                        y_sim = np.asarray(eval(eval_obs, {}, local_dict))
                else:
                    raise ValueError(f"Invalid observable type: {type(obs)}")
            except Exception as e:
                raise RuntimeError(f"Failed to evaluate observable '{obs}': {e}") from e

            y_pred = np.interp(t_data, t_sim, y_sim)

            w_col = obs_cfg.get("weight_column")
            if w_col and w_col in obs_df.columns:
                obs_weights = np.asarray(obs_df[w_col], dtype=float)
            else:
                obs_weights = np.ones(len(y_data))

            valid = np.isfinite(y_pred) & np.isfinite(y_data)
            if not valid.any():
                continue
            y_data_v      = y_data[valid]
            y_pred_v      = y_pred[valid]
            obs_weights_v = obs_weights[valid]
            residuals     = y_data_v - y_pred_v

            obs_weights_v = _apply_n_eff_scale(obs_weights_v, n_eff_scale)
            n_eff = obs_weights_v.sum()
            loss_type = obs_cfg.get("loss_type", "nll")

            block_id = block_key if block_key is not None else exp_id
            point_sigma, model_sigma = None, None
            if blocks is not None:
                _reject_unsupported_noise(obs_cfg)
                point_sigma = _point_sigma_for(obs_cfg, obs_df, valid)
                if obs_cfg.get("noise_variable"):
                    point_sigma = model_sigma = _model_sigma_for(obs_cfg, result, t_sim, t_data, valid)
            scored_weights, log_sigma = obs_weights_v, None
            if point_sigma is not None:      # a sigma on every point: weights w / sigma^2 and the constant sum w ln sigma
                scored_weights = obs_weights_v / point_sigma ** 2
                log_sigma = float(np.dot(obs_weights_v, np.log(point_sigma)))
            known_sigma = _known_sigma_for(obs_cfg, obs_df, valid)
            sigma_floor, floor_obj = (
                _sigma_floor_for(obs_cfg, t_data, y_data, y_sim_ref=y_pred)
                if known_sigma is None else (None, None))
            sigma_bounds, scored_weights, log_c = _clamp_for(obs_cfg, obs_df, valid, obs_weights_v, scored_weights,
                                                             known_sigma, sigma_floor)
            pobs = _pool_label_source(obs, obs_cfg)
            frozen_value = (frozen_sigmas.get((block_id, _short_obs_label(pobs)))
                           if frozen_sigmas else None)
            known_sigma, sigma_floor = _freeze_floor(
                known_sigma, sigma_floor, frozen_value)
            _record_block(blocks, block_id,
                          pobs, residuals, scored_weights,
                          known_sigma=known_sigma, sigma_floor=sigma_floor,
                          count_weights=obs_weights_v, log_sigma=log_sigma,
                          sigma_bounds=sigma_bounds, log_c=log_c)
            if _PREDICTION_SINK is not None:      # Analytic_gradient.LossGradient._exact_gradient
                _PREDICTION_SINK.append({"block": (block_id, _short_obs_label(pobs)), "result": result, "column": obs_col,
                                         "predict": (lambda tab, _o=obs, _p=param_dict: _observable_series(_o, tab, _p)),
                                         "y_pred": y_pred, "t_data": t_data, "valid": valid, "weights": scored_weights,
                                         "residuals": residuals,
                                         # a sigma that is a model column: its derivative enters the gradient (Analytic_gradient._exact_gradient)
                                         "sigma_column": obs_cfg.get("noise_variable") if model_sigma is not None else None,
                                         "sigma": model_sigma, "plain_weights": obs_weights_v})
            if seen is not None:
                # Pre-pooling identity. Block count cannot measure data coverage
                # once several elements share a sigma_block, so record which
                # (element, observable) pairs actually contributed residuals.
                seen.add((str(exp_id), _short_obs_label(obs)))

            if loss_type == "ssr":
                contrib = np.dot(obs_weights_v, residuals ** 2) / n_eff
            elif fixed_sigmas is not None and (exp_id, obs) in fixed_sigmas:
                sigma = fixed_sigmas[(exp_id, obs)]
                contrib = -np.sum(obs_weights_v * stats.norm.logpdf(y_data_v, loc=y_pred_v, scale=sigma))
            else:
                # priority 1: per-datapoint sigma from data column (PEtab measurement-table style)
                noise_column = obs_cfg.get("noise_column")
                if noise_column and noise_column in obs_df.columns:
                    sigma_arr = np.maximum(
                        np.asarray(obs_df[noise_column], dtype=float)[valid], 1e-6
                    )
                    contrib = 0.5 * np.dot(obs_weights_v, (residuals / sigma_arr) ** 2) / n_eff
                    sigma   = float(np.mean(sigma_arr))
                else:
                    # priority 2: noise_formula (model-variable sigma, existing path)
                    sigma_config = obs_cfg.get("noise_formula", None)
                    sigma_ns = _ensure_eval_context()[0] if sigma_config else None
                    if sigma_config and sigma_ns is not None and sigma_config in sigma_ns:
                        sigma = float(sigma_ns[sigma_config])
                        contrib = -np.sum(obs_weights_v * stats.norm.logpdf(y_data_v, loc=y_pred_v, scale=sigma)) / n_eff
                    else:
                        # priority 3: sigma_method (dataset-level heuristic)
                        n_pts = y_data_v.size
                        sigma_method = obs_cfg.get("sigma_method", "max_mean_std")
                        sigma_arr = None
                        if sigma_method == "mean_y_data":
                            sigma = max(float(np.mean(np.abs(y_data_v))) if n_pts else 0.0, 1e-6)
                        elif sigma_method == "std_y_data":
                            sigma = max(
                                float(np.std(y_data_v)) if n_pts > 1 else
                                float(np.abs(y_data_v[0])) if n_pts == 1 else 0.0,
                                1e-6,
                            )
                        elif sigma_method == "fixed":
                            sigma = max(float(obs_cfg.get("sigma_value", 1.0)), 1e-6)
                        elif sigma_method == "relative":
                            sigma_frac = float(obs_cfg.get("sigma_value", 0.1))
                            sigma_arr  = np.maximum(np.abs(y_pred_v) * sigma_frac, 1e-6)
                            sigma      = float(np.mean(sigma_arr))
                        else:  # "max_mean_std" — current default
                            mean_abs = float(np.mean(np.abs(y_data_v))) if n_pts else 0.0
                            std_val  = float(np.std(y_data_v)) if n_pts > 1 else 0.0
                            sigma    = max(mean_abs, std_val, 1e-6)
                        s = sigma_arr if sigma_arr is not None else sigma
                        contrib = 0.5 * np.dot(obs_weights_v, (residuals / s) ** 2) / n_eff

            total_loss += contrib

            if trace_collector is not None:
                obs_label = _short_obs_label(obs)
                trace_collector[(str(exp_id), obs_label)] = {
                    "t_data":  np.asarray(t_data),
                    "y_data":  np.asarray(y_data),
                    "t_sim":   np.asarray(t_sim),
                    "y_sim":   np.asarray(y_sim),
                    "contrib": float(contrib),
                    # Which likelihood block this trace fed, keyed exactly as
                    # _record_block keys it, so the overlay can show the
                    # block's real term rather than the legacy contrib.
                    "block":   (block_key if block_key is not None else exp_id,
                                _short_obs_label(pobs)),
                    "floor":   floor_obj,
                }

            if debug:
                obs_label = _short_obs_label(obs)
                print(f"  [loss] rep={exp_id}  obs='{obs_label}'")
                print(f" Params: {param_dict}")
                print(f"    t_sim : [{t_sim.min():.6g}, {t_sim.max():.6g}]  n={len(t_sim)}")
                print(f"    t_data: {np.array2string(t_data, precision=6, max_line_width=120)}")
                print(f"    y_data (valid): {np.array2string(y_data_v, precision=5, max_line_width=120)}")
                print(f"    y_pred (valid): {np.array2string(y_pred_v, precision=5, max_line_width=120)}")
                y_sim_finite = y_sim[np.isfinite(y_sim)]
                sim_range = (f"[{y_sim_finite.min():.4g}, {y_sim_finite.max():.4g}]"
                             if len(y_sim_finite) > 0 else "[all NaN/inf]")
                print(f"    y_sim range {sim_range}  ({valid.sum()}/{len(valid)} points valid)")
                if loss_type == "ssr":
                    print(f"    loss_type=ssr  contrib={contrib:.4g}")
                else:
                    sigma_tag = obs_cfg.get("noise_column") or obs_cfg.get("sigma_method", "max_mean_std")
                    print(f"    sigma={sigma:.4g}  [{sigma_tag}]  nll={contrib:.4g}")

    return float(total_loss)


def loss_function_composite(
    params,
    results_list,
    df_dict,
    exp_id,
    composite_elem,
    param_names,
    loss_config=None,
    fixed_sigmas=None,
    debug=False,
    trace_collector=None,
    blocks=None,
    block_key=None,
    seen=None,
    n_eff_scale=None,
    frozen_sigmas=None,
):
    """
    Evaluate aggregated composite loss across multiple simulated results.

    *blocks* / *block_key* behave exactly as in :func:`loss_function_evaluated`.
    """
    loss_config = loss_config or {}
    observables_config = loss_config.get("observables", [])
    if not observables_config:
        raise ValueError(
            "loss_config must provide an 'observables' list specifying how to "
            "map Tellurium output to data columns.\n"
        )

    if isinstance(params, dict):
        param_dict = params
    else:
        param_dict = dict(zip(param_names, np.atleast_1d(params).tolist()))

    total_loss = 0.0

    for obs_cfg in observables_config:
        obs   = obs_cfg["observed_variable"]
        d_col = obs_cfg["data_column"]
        t_col = obs_cfg["time_column"]

        obs_df = _resolve_obs_df(df_dict, obs_cfg)
        if obs_df is None:
            continue

        if d_col not in obs_df.columns or t_col not in obs_df.columns:
            continue

        y_data = np.asarray(obs_df[d_col])
        t_data = np.asarray(obs_df[t_col])

        y_pred_subs = []
        subs_info = []              # per contributing simulation: what LossGradient needs to differentiate its prediction
        for item in results_list:
            if isinstance(item, dict) and "results" in item:
                result = item["results"]
                rep = item["replicate"]
                df_dict_s = item["df_dict"]
            else:
                result = item
                rep = None
                df_dict_s = df_dict

            t_sim = np.asarray(result["time"])

            lc_fn = composite_elem.get("loss_config")
            if callable(lc_fn) and rep is not None:
                lc_s = lc_fn(rep)
                obs_cfg_s = None
                for oc in lc_s.get("observables", []):
                    if oc.get("data_column") == d_col:
                        obs_cfg_s = oc
                        break
                if obs_cfg_s is None:
                    obs_cfg_s = obs_cfg
            else:
                obs_cfg_s = obs_cfg

            obs_s = obs_cfg_s["observed_variable"]
            obs_df_s = _resolve_obs_df(df_dict_s, obs_cfg_s)
            if obs_df_s is None or d_col not in obs_df_s.columns or t_col not in obs_df_s.columns:
                continue

            t_data_s = np.asarray(obs_df_s[t_col])
            _eval_cache = {"local_dict": None, "cols": None}

            def _ensure_eval_context():
                if _eval_cache["local_dict"] is not None:
                    return _eval_cache["local_dict"], _eval_cache["cols"]
                local_dict = {"np": np, "time": t_sim}
                if hasattr(result, "colnames"):
                    cols = result.colnames
                elif hasattr(result, "dtype") and result.dtype.names:
                    cols = result.dtype.names
                else:
                    cols = []
                for col in cols:
                    local_dict[col] = np.asarray(result[col])
                    if col.startswith('[') and col.endswith(']'):
                        local_dict[col[1:-1]] = np.asarray(result[col])
                local_dict.update(param_dict)
                _eval_cache["local_dict"] = local_dict
                _eval_cache["cols"] = cols
                return local_dict, cols

            obs_col_s = None
            try:
                if callable(obs_s):
                    y_sim = np.asarray(obs_s(result))
                elif isinstance(obs_s, str):
                    local_dict, cols = _ensure_eval_context()
                    if obs_s in cols:
                        obs_col_s = obs_s
                        y_sim = np.asarray(result[obs_s])
                    else:
                        eval_obs = str(obs_s)
                        for col in cols:
                            if col.startswith('[') and col.endswith(']'):
                                eval_obs = eval_obs.replace(col, col[1:-1])
                        y_sim = np.asarray(eval(eval_obs, {}, local_dict))
                else:
                    raise ValueError(f"Invalid observable type: {type(obs_s)}")
            except Exception as e:
                raise RuntimeError(f"Failed to evaluate observable '{obs_s}': {e}") from e

            y_pred_sub = np.interp(t_data_s, t_sim, y_sim)
            y_pred_subs.append(y_pred_sub)
            subs_info.append({"result": result, "column": obs_col_s, "t_data": t_data_s, "y_pred": y_pred_sub,
                              "predict": (lambda tab, _o=obs_s, _p=param_dict: _observable_series(_o, tab, _p))})

        if not y_pred_subs:
            continue

        aggregation = composite_elem.get("aggregation", "mean")
        if aggregation == "mean":
            y_pred = np.mean(y_pred_subs, axis=0)
        elif aggregation == "median":
            y_pred = np.median(y_pred_subs, axis=0)
        elif aggregation == "sum":
            y_pred = np.sum(y_pred_subs, axis=0)
        elif callable(aggregation):
            y_pred = aggregation(y_pred_subs)
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation}")

        w_col = obs_cfg.get("weight_column")
        if w_col and w_col in obs_df.columns:
            obs_weights = np.asarray(obs_df[w_col], dtype=float)
        else:
            obs_weights = np.ones(len(y_data))

        valid = np.isfinite(y_pred) & np.isfinite(y_data)
        if not valid.any():
            continue
        y_data_v      = y_data[valid]
        y_pred_v      = y_pred[valid]
        obs_weights_v = obs_weights[valid]
        residuals     = y_data_v - y_pred_v

        obs_weights_v = _apply_n_eff_scale(obs_weights_v, n_eff_scale)
        n_eff = obs_weights_v.sum()
        loss_type = obs_cfg.get("loss_type", "nll")

        block_id = block_key if block_key is not None else exp_id
        point_sigma = None
        if blocks is not None:
            _reject_unsupported_noise(obs_cfg)
            if obs_cfg.get("noise_variable"):
                raise ValueError(f"loss_config observable {obs_cfg.get('observed_variable')!r}: noise_variable cannot be combined with a composite "
                                 "(aggregated) observable")
            point_sigma = _point_sigma_for(obs_cfg, obs_df, valid)
        scored_weights, log_sigma = obs_weights_v, None
        if point_sigma is not None:      # a sigma on every point: weights w / sigma^2 and the constant sum w ln sigma
            scored_weights = obs_weights_v / point_sigma ** 2
            log_sigma = float(np.dot(obs_weights_v, np.log(point_sigma)))
        known_sigma = _known_sigma_for(obs_cfg, obs_df, valid)
        sigma_floor, floor_obj = (
            _sigma_floor_for(obs_cfg, t_data, y_data, y_sim_ref=y_pred)
            if known_sigma is None else (None, None))
        sigma_bounds, scored_weights, log_c = _clamp_for(obs_cfg, obs_df, valid, obs_weights_v, scored_weights,
                                                         known_sigma, sigma_floor)
        pobs = _pool_label_source(obs, obs_cfg)
        frozen_value = (frozen_sigmas.get((block_id, _short_obs_label(pobs)))
                       if frozen_sigmas else None)
        known_sigma, sigma_floor = _freeze_floor(
            known_sigma, sigma_floor, frozen_value)
        _record_block(blocks, block_id,
                      pobs, residuals, scored_weights,
                      known_sigma=known_sigma, sigma_floor=sigma_floor,
                      count_weights=obs_weights_v, log_sigma=log_sigma,
                      sigma_bounds=sigma_bounds, log_c=log_c)
        if _PREDICTION_SINK is not None:          # an aggregate of simulations: differentiated sub by sub, then through the aggregation
            _PREDICTION_SINK.append({"block": (block_id, _short_obs_label(pobs)), "column": None, "result": None,
                                     "composite": {"subs": subs_info, "aggregation": aggregation,
                                                   "y_pred_subs": y_pred_subs},
                                     "y_pred": y_pred, "t_data": t_data, "valid": valid, "weights": scored_weights,
                                     "residuals": residuals})
        if seen is not None:
            seen.add((str(exp_id), _short_obs_label(obs)))

        if loss_type == "ssr":
            contrib = np.dot(obs_weights_v, residuals ** 2) / n_eff
        elif fixed_sigmas is not None and (exp_id, obs) in fixed_sigmas:
            sigma = fixed_sigmas[(exp_id, obs)]
            contrib = -np.sum(obs_weights_v * stats.norm.logpdf(y_data_v, loc=y_pred_v, scale=sigma))
        else:
            # priority 1: per-datapoint sigma from data column (PEtab measurement-table style)
            noise_column = obs_cfg.get("noise_column")
            if noise_column and noise_column in obs_df.columns:
                sigma_arr = np.maximum(
                    np.asarray(obs_df[noise_column], dtype=float)[valid], 1e-6
                )
                contrib = 0.5 * np.dot(obs_weights_v, (residuals / sigma_arr) ** 2) / n_eff
                sigma   = float(np.mean(sigma_arr))
            else:
                # priority 2: noise_formula (model-variable sigma, existing path)
                sigma_config = obs_cfg.get("noise_formula", None)
                sigma_ns = None
                if sigma_config and len(results_list) > 0:
                    result_first = results_list[0]["results"] if isinstance(results_list[0], dict) else results_list[0]
                    t_sim_first = np.asarray(result_first["time"])
                    local_dict_first = {"np": np, "time": t_sim_first}
                    cols_first = (result_first.colnames if hasattr(result_first, "colnames")
                                  else (result_first.dtype.names if hasattr(result_first, "dtype") else []))
                    for col in cols_first:
                        local_dict_first[col] = np.asarray(result_first[col])
                        if col.startswith('[') and col.endswith(']'):
                            local_dict_first[col[1:-1]] = np.asarray(result_first[col])
                    local_dict_first.update(param_dict)
                    sigma_ns = local_dict_first

                if sigma_config and sigma_ns is not None and sigma_config in sigma_ns:
                    sigma = float(sigma_ns[sigma_config])
                    contrib = -np.sum(obs_weights_v * stats.norm.logpdf(y_data_v, loc=y_pred_v, scale=sigma)) / n_eff
                else:
                    # priority 3: sigma_method (dataset-level heuristic)
                    n_pts = y_data_v.size
                    sigma_method = obs_cfg.get("sigma_method", "max_mean_std")
                    sigma_arr = None
                    if sigma_method == "mean_y_data":
                        sigma = max(float(np.mean(np.abs(y_data_v))) if n_pts else 0.0, 1e-6)
                    elif sigma_method == "std_y_data":
                        sigma = max(
                            float(np.std(y_data_v)) if n_pts > 1 else
                            float(np.abs(y_data_v[0])) if n_pts == 1 else 0.0,
                            1e-6,
                        )
                    elif sigma_method == "fixed":
                        sigma = max(float(obs_cfg.get("sigma_value", 1.0)), 1e-6)
                    elif sigma_method == "relative":
                        sigma_frac = float(obs_cfg.get("sigma_value", 0.1))
                        sigma_arr  = np.maximum(np.abs(y_pred_v) * sigma_frac, 1e-6)
                        sigma      = float(np.mean(sigma_arr))
                    else:  # "max_mean_std" — current default
                        mean_abs = float(np.mean(np.abs(y_data_v))) if n_pts else 0.0
                        std_val  = float(np.std(y_data_v)) if n_pts > 1 else 0.0
                        sigma    = max(mean_abs, std_val, 1e-6)
                    s = sigma_arr if sigma_arr is not None else sigma
                    contrib = 0.5 * np.dot(obs_weights_v, (residuals / s) ** 2) / n_eff

        total_loss += contrib

        if trace_collector is not None:
            obs_label = _short_obs_label(obs)
            res_0 = results_list[0]["results"] if results_list and isinstance(results_list[0], dict) else (results_list[0] if results_list else None)
            t_sim_first = np.asarray(res_0["time"]) if res_0 is not None else t_data
            trace_collector[(str(exp_id), obs_label)] = {
                "t_data":  np.asarray(t_data),
                "y_data":  np.asarray(y_data),
                "t_sim":   np.asarray(t_sim_first),
                "y_sim":   np.interp(t_sim_first, t_data, y_pred),
                "contrib": float(contrib),
                "block":   (block_key if block_key is not None else exp_id,
                            _short_obs_label(pobs)),
                "floor":   floor_obj,
            }

        if debug:
            obs_label = _short_obs_label(obs)
            print(f"  [composite loss] group={exp_id}  obs='{obs_label}'")
            print(f" Params: {param_dict}")
            print(f"    t_data: {np.array2string(t_data, precision=6, max_line_width=120)}")
            print(f"    y_data (valid): {np.array2string(y_data_v, precision=5, max_line_width=120)}")
            print(f"    y_pred (valid): {np.array2string(y_pred_v, precision=5, max_line_width=120)}")
            sigma_tag = obs_cfg.get("noise_column") or obs_cfg.get("sigma_method", "max_mean_std")
            print(f"    sigma={sigma:.4g}  [{sigma_tag}]  loss={contrib:.4g}")

    return float(total_loss)


def loss_function(
    params,
    r,
    exp_num,
    experiment,
    df_dict,
    param_names,
    loss_config=None,
    fixed_sigmas=None,
    debug=False,
    trace_collector=None,
):
    """
    Run *experiment* with the given parameters and return a scalar NLL loss.
    """
    if isinstance(params, dict):
        param_dict = params
    else:
        param_dict = dict(zip(param_names, np.atleast_1d(params).tolist()))

    try:
        p_vals = np.asarray(list(param_dict.values()))
        if np.any(p_vals <= 0):
            return 1e10
    except Exception:
        pass

    def set_params(r, p):
        set_parameters_from_dict(r, p)

    try:
        results_dict = run_all(r, exp_num, experiment, df_dict,
                               set_parameters=set_params, parameters=param_dict)
    except Exception as e:
        print(f"    [loss_function] Warning: Simulation failed for replicate '{exp_num}' with parameters {param_dict}: {e}")
        return 1e10

    return loss_function_evaluated(
        param_dict,
        results_dict,
        param_names,
        loss_config=loss_config,
        fixed_sigmas=fixed_sigmas,
        debug=debug,
        trace_collector=trace_collector,
    )


# ---------------------------------------------------------------------------
# Group-structured NLL (module level so worker processes can call it)
# ---------------------------------------------------------------------------

def simulate_active_replicates(
    p_dict, models, replicates, param_names,
    model_text=None, paths=None, events_dynamic=False,
):
    """Run every replicate in *replicates* at *p_dict*; return {name: result item}.

    Returns None if any simulation fails, which callers translate into the
    failure sentinel. Kept module level so both the in-process path and pool
    workers run byte-identical code -- if these ever diverged, a parallel run
    would silently disagree with a serial one.
    """
    results = {}
    for sim_name, replicate in replicates.items():
        m = models[sim_name]
        try:
            if events_dynamic:
                r_ic = m["r_ic"]
                r_ic.reset()
                set_parameters_from_dict(r_ic, p_dict)
                try:
                    events_str = replicate["Events"](replicate, m["df_dict"], r_ic=r_ic)
                except TypeError:
                    events_str = replicate["Events"](replicate, m["df_dict"])
                r_to_use = TelluriumGen(model_text + "\n" + events_str, paths)
                r_proxy = OptRoadRunnerProxy(r_to_use, param_names)
                replicate["Update_parameters"](r_proxy, replicate)
                attach_event_times(replicate, r_to_use)
            else:
                m["r"].reset()
                r_to_use = m["r"]
            # Only the persistent per-arm model carries a cache. The dynamic
            # branch above compiles a fresh RoadRunner every evaluation, so
            # there is nothing to reuse and nothing to key on.
            run_res = run_all(r_to_use, sim_name, replicate, m["df_dict"],
                              set_parameters=set_parameters_from_dict,
                              parameters=p_dict,
                              preequil_cache=(None if events_dynamic
                                              else m.get("preequil_cache")))
            results[sim_name] = run_res[sim_name]
        except Exception as e:
            print(f"Error evaluating fixed simulation '{sim_name}': {e}")
            return None
    return results


def accumulate_group_nll(
    sim_results, groups, group_normalization, replicates, param_names,
    p_lin, p_dict, fixed_sigmas=None, trace_collector=None, loss_components=None,
    use_weights=True,
):
    """Combine per-simulation losses into a single scalar.

    Two different quantities are built here, and conflating them was a real bug:

    * **The fitting objective** (``use_weights=True`` with the spec's
      ``group_normalization``). Averaging over loss elements stops the optimizer
      chasing whichever condition contributed the most replicates, and the
      element/group weights express the author's judgement about relative
      importance. Both are legitimate ways to shape a fit.
    * **The joint log-likelihood** (``use_weights=False`` and
      ``group_normalization="sum_over_groups"``). Inference needs the plain sum
      of per-observable NLL terms. Averaging divides every dNLL by the number of
      loss elements, and weights scale it arbitrarily, so a dNLL built from the
      objective cannot be compared with the chi-square threshold of 1.9207 --
      the confidence intervals come out too wide by roughly the square root of
      that factor, and AIC/BIC and the Wald standard errors are shifted with them.

    Use :func:`evaluate_nll_fixed` with ``for_inference=True`` to get the second.
    """
    total = 0.0
    for g_name, g_config in groups.items():
        g_loss_sum = 0.0
        g_weight_sum = 0.0
        for idx, elem in enumerate(g_config.get("loss_elements", [])):
            elem_weight = elem.get("weight", 1.0) if use_weights else 1.0
            lc_fn = elem.get("loss_config")

            is_composite = elem.get("type") == "composite" or "simulations" in elem
            if is_composite:
                sub_sims = elem.get("simulations", [])
                sub_results = [
                    {
                        "results": sim_results[s]["results"],
                        "replicate": replicates[s],
                        "df_dict": sim_results[s]["data"],
                    }
                    for s in sub_sims if s in sim_results
                ]
                data_sim = elem.get("data_simulation") or (sub_sims[0] if sub_sims else None)
                if not sub_results or data_sim not in sim_results:
                    continue
                lc = lc_fn(replicates[data_sim]) if callable(lc_fn) else lc_fn
                key = f"{g_name}_composite_{idx}"
                loss_val = loss_function_composite(
                    p_lin, sub_results, sim_results[data_sim]["data"],
                    key, elem, param_names,
                    loss_config=lc, fixed_sigmas=fixed_sigmas,
                    trace_collector=trace_collector,
                )
            else:
                sim = elem.get("simulation")
                if sim not in sim_results:
                    continue
                lc = lc_fn(replicates[sim]) if callable(lc_fn) else lc_fn
                key = sim
                loss_val = loss_function_evaluated(
                    p_dict, {sim: sim_results[sim]}, param_names,
                    loss_config=lc, fixed_sigmas=fixed_sigmas,
                    trace_collector=trace_collector,
                )

            if loss_components is not None:
                loss_components[key] = loss_val * elem_weight
            g_loss_sum += loss_val * elem_weight
            g_weight_sum += elem_weight

        if g_weight_sum > 0:
            g_loss = (g_loss_sum / g_weight_sum
                      if group_normalization == "mean_over_groups" else g_loss_sum)
        else:
            g_loss = 0.0
        total += g_loss * (g_config.get("group_weight", 1.0) if use_weights else 1.0)
    return total


_RSS_PROBE = int(os.environ.get("PYANTIGEN_RSS_PROBE") or 0)
_PROBE_N = [0]


def _rss_gb():
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9


def _rss_probe(every):
    """Diagnostic (``PYANTIGEN_RSS_PROBE=N``): every N evaluations print this worker's resident size, then the size
    after gc and malloc_trim -- a drop means allocator fragmentation, no drop means objects or native memory kept alive."""
    _PROBE_N[0] += 1
    n = _PROBE_N[0]
    if n % every:
        return
    import gc
    before = _rss_gb()
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    print(f"  [rss {os.getpid()}] eval {n}: {before:.2f} GB, after gc+trim {_rss_gb():.2f} GB", flush=True)


def evaluate_nll_fixed(
    p, models, replicates, param_names, scales, groups, group_normalization,
    fixed_sigmas, model_text=None, paths=None, events_dynamic=False,
    failure_value=1e10, for_inference=True, concentrated=True,
    include_constant=False, frozen_sigmas=None,
):
    """Joint NLL at *p* (optimizer space).

    This is the function every diagnostic consumes -- Wald, slice, profile,
    Sobol, AIC/BIC -- and the one the parallel pool evaluates in workers.

    ``concentrated=True`` (the default) evaluates the concentrated Gaussian
    likelihood, with each block's sigma profiled out analytically. It is the
    *same* function the fit minimizes, which is what makes the reported optimum
    the minimizer of the curve being profiled and lets dNLL be compared with
    1.9207 directly. ``fixed_sigmas`` is unused on this path.

    ``concentrated=False`` reproduces the older frozen-sigma behaviour, where
    ``fixed_sigmas`` carries sigmas estimated once at the optimum. Retained for
    comparison against archived runs; it is not the inference path.

    ``frozen_sigmas``, when given, pins every data-floored block found in it
    at its own ``sigma_used`` from the fit (see :func:`block_sigmas`), instead
    of letting it re-concentrate (up to its floor) at this particular point --
    see :func:`_freeze_floor`. Only the profile passes supply this; every
    other diagnostic leaves it None.
    """
    if _RSS_PROBE:
        _rss_probe(_RSS_PROBE)
    p_lin = _to_linear(p, scales)
    p_dict = dict(zip(param_names, p_lin.tolist()))
    sim_results = simulate_active_replicates(
        p_dict, models, replicates, param_names,
        model_text=model_text, paths=paths, events_dynamic=events_dynamic,
    )
    if sim_results is None:
        return failure_value

    if concentrated:
        blocks = collect_loss_blocks(
            sim_results, groups, replicates, param_names, p_lin, p_dict,
            frozen_sigmas=frozen_sigmas,
        )
        if not blocks:
            return failure_value
        return concentrated_nll(blocks, include_constant=include_constant)

    if for_inference:
        group_normalization = "sum_over_groups"
    return accumulate_group_nll(
        sim_results, groups, group_normalization, replicates, param_names,
        p_lin, p_dict, fixed_sigmas=fixed_sigmas,
        use_weights=not for_inference,
    )


# ---------------------------------------------------------------------------
# NLL decomposition (what is dNLL actually made of?)
# ---------------------------------------------------------------------------

def describe_nll_terms(p_vec, models, replicates, param_names, scales, groups,
                       group_normalization=None, fixed_sigmas=None):
    """Per-block breakdown of the concentrated NLL at *p_vec*.

    Answers the question that matters when a dNLL looks wrong: which block is
    driving it? Under the concentrated likelihood a block contributes exactly

        (n/2) * log(SSE/n)

    so its whole influence is summarised by its ML sigma and its point count.
    A block that fits badly shows a large sigma; a block with many points
    carries more weight for the same sigma. A clamped block (sigma_bounds)
    contributes its objective term, :func:`clamped_sigma_term`.

    ``group_normalization`` and ``fixed_sigmas`` are accepted and ignored --
    neither enters the likelihood any more. They are kept in the signature so
    existing call sites do not break.

    Returns a list of dicts, one per (block, observable).
    """
    p_lin = _to_linear(p_vec, scales)
    p_dict = dict(zip(param_names, p_lin.tolist()))
    sim_results = simulate_active_replicates(p_dict, models, replicates, param_names)
    if sim_results is None:
        return []

    blocks = collect_loss_blocks(
        sim_results, groups, replicates, param_names, p_lin, p_dict,
    )
    total = concentrated_nll(blocks)

    rows = []
    for (block_key, obs_label), v in sorted(blocks.items()):
        sse, n, known, floor = _unpack_block(v)
        if n <= 0:
            rows.append({"block": block_key, "obs": obs_label, "n": 0,
                         "status": "no-valid-points"})
            continue
        sigma, _cost, state = _block_sigma_resolution(sse, n, known, floor)
        if state == "declared":
            contrib = sse / (2.0 * sigma * sigma) + _block_log_sigma(v)
        elif state in ("floored_binding", "floored_free"):
            contrib = n * np.log(sigma) + sse / (2.0 * sigma * sigma)
        elif state.startswith("clamped_"):
            contrib = block_term(v).value
        else:
            contrib = 0.5 * n * np.log(max(sigma * sigma, _SIGMA2_FLOOR))
        rows.append({
            "block": block_key,
            "obs": obs_label,
            "n": int(round(n)),
            "sigma": sigma,
            "sigma_source": state,
            "sum_sq": float(sse),
            "mean_sq": float(sse / n),
            "rms": float(np.sqrt(sse / n)),
            "contrib": float(contrib),
            "share": float(contrib / total) if total else float("nan"),
            "status": "ok",
        })

    # Which observables the spec asked for but no block covered: a silent miss
    # here means a whole dataset is contributing nothing to the fit.
    expected = set()
    for g_cfg in groups.values():
        for elem in g_cfg.get("loss_elements", []):
            sim = elem.get("simulation")
            if sim is None or sim not in replicates:
                continue
            lc_fn = elem.get("loss_config")
            lc = lc_fn(replicates[sim]) if callable(lc_fn) else lc_fn
            for oc in (lc or {}).get("observables", []):
                expected.add((sim, _short_obs_label(_pool_label_source(oc["observed_variable"], oc))))
    for key in sorted(expected - set(blocks)):
        rows.append({"block": key[0], "obs": key[1], "n": 0,
                     "status": "unresolved-data"})
    return rows


# Hessian utilities
# ---------------------------------------------------------------------------

def compute_hessian_numdifftools(func, params):
    try:
        hessian_func = nd.Hessian(func, method='central', step=1e-5)
        return hessian_func(params)
    except Exception as e:
        warnings.warn(f"Error computing Hessian with numdifftools: {e}")
        return compute_hessian_manual(func, params)

# Central-difference step for a log10 coordinate, in decades. See
# _finite_difference_steps: 0.02 keeps the noise term 4*sigma/h^2 near 0.1 for
# objective noise anywhere from 1e-7 to 1e-4 nats, while the truncation term
# H*h^2/12 stays near 0.003 for curvatures of order 100. Two decades of margin
# either side, which is what a numerically noisy objective needs. It is the
# starting and largest step: compute_hessian_batched shrinks it per parameter
# where the curvature is too high for it (see _FD_TARGET_RISE).
_LOG_FD_STEP = 0.02


def _finite_difference_steps(params, epsilon=1e-4, abs_floor=None, scales=None,
                             log_step=_LOG_FD_STEP):
    """Per-parameter step for central differences.

    For a **linear** coordinate the step is *relative*, not absolute. The
    obvious rule -- ``eps * max(|p|, 1.0)``, which compute_hessian_manual uses
    -- degenerates into a fixed 1e-5 step for every parameter below 1.0. PBPK
    rate constants routinely sit at 1e-8 or smaller (AGGREGATION_BOUNDS reaches
    1e-12), so that step is many orders of magnitude larger than the parameter:
    it pushes the value negative, trips the ``p <= 0`` guard, and the stencil
    comes back as a wall of 1e10 sentinels.

    For a **log10** coordinate the step is *absolute*, in decades, and a
    relative rule is actively wrong. In log space the coordinate is log10(p),
    so ``epsilon * |log10(p)|`` scales the step by the parameter's distance
    from 1.0, which means nothing: on silk_appfull it spread the steps 55-fold
    and handed the smallest one to IDE_Kcat_ISF_base purely because its value
    happens to sit near 1. A parameter at exactly 1.0 would get a step of zero.
    Log space exists to make coordinates comparable; the step should be too.

    ``log_step`` is also much larger than epsilon on purpose. The classic
    "h ~ macheps^(1/4)" balance behind epsilon=1e-4 assumes the only noise is
    machine epsilon. A central second difference divides by h^2, so an
    objective with numerical noise sigma carries an error of about 4*sigma/h^2
    into every Hessian diagonal -- and an adaptive ODE solve is noisy at around
    1e-5 nats, not 1e-16. At h=3e-4 that is an error near 450 against curvatures
    of order 100: the Hessian becomes noise, the matrix stops being positive
    definite, and sqrt(diag(inv(H))) returns NaN.

    For log10 coordinates this is only the starting step. A parameter whose
    SE is comparable to it is probed outside its quadratic region, and
    compute_hessian_batched shrinks the step for it (_calibrate_log_steps).
    """
    params = np.atleast_1d(np.asarray(params, dtype=float))
    if abs_floor is None:
        # Only a guard against a literally zero step -- it must never exceed a
        # relative step, or it reintroduces the absolute-step bug it replaced.
        abs_floor = np.finfo(float).tiny
    steps = epsilon * np.abs(params)
    # Parameters sitting exactly at zero have no scale of their own; fall back
    # to the typical magnitude of the rest of the vector.
    nonzero = np.abs(params[np.abs(params) > 0])
    fallback = epsilon * (float(np.median(nonzero)) if nonzero.size else 1.0)
    steps[steps <= 0] = max(fallback, abs_floor)
    steps = np.maximum(steps, abs_floor)

    if scales is not None:
        for i, s in enumerate(scales[:steps.size]):
            if s == "log10":
                steps[i] = float(log_step)
    return steps


# A log10 step is sized so that one diagonal probe raises the NLL by about this
# many nats. _LOG_FD_STEP alone is a single compromise for every parameter, and
# it fails in the tight direction: on the Example spec two parameters with SEs
# near 0.01 decades sat 2 SEs from the centre at a 0.02-decade step, outside
# the quadratic region, and came back with SEs 12% and 18% off and a
# correlation of -0.25 instead of -0.55. Sizing by the rise instead balances
# both errors for every parameter at once: truncation is set by how far past
# quadratic the probe reaches, which a rise of a tenth of a nat keeps small,
# and the noise term 4*sigma/h^2 relative to the curvature is about
# 2*sigma/rise, ~2e-4 at sigma = 1e-5 nats. At 0.1 the Example's log10 SEs
# land within 0.3% of the exact values; at 0.2, within 0.5%.
_FD_TARGET_RISE = 0.1
# Smallest log10 step the calibration may choose, in decades. Below this the
# noise term takes over again on an ODE objective.
_LOG_FD_STEP_MIN = 1e-4


def _check_stencil_values(vals, failure_value, what):
    """Raise if any stencil value is non-finite or the failure sentinel."""
    # The failure sentinel is finite, so a stencil point that failed to
    # integrate would otherwise pass straight through as a curvature of order
    # 1e10/h^2 and come out the other side as a plausible-looking SE.
    bad = ~np.isfinite(vals) | (vals >= failure_value)
    if np.any(bad):
        raise ValueError(
            f"{int(bad.sum())}/{vals.size} {what} point(s) failed to evaluate "
            f"(failure sentinel or non-finite NLL); the Hessian would be "
            f"meaningless.")


def _calibrate_log_steps(nll_batch, params, steps, scales, failure_value,
                         target=_FD_TARGET_RISE, min_step=_LOG_FD_STEP_MIN,
                         max_passes=4):
    """Shrink each log10 step until one probe raises the NLL by ~*target* nats.

    A pilot pass evaluates the centre and +/- the default step for every
    log10 parameter. Its mean rise r approximates H_ii h^2 / 2, so the step
    that gives a rise of *target* is h * sqrt(target / r). A step is accepted
    once its rise is at most twice *target*.

    That estimate is taken from a probe that is, by construction, too far out,
    and on a likelihood shaped like (n/2) log(SSE) -- which flattens away from
    the optimum -- it underestimates the curvature, so a single rescaling can
    still land a probe at a rise of a nat or more. Parameters whose new step
    still rises too far are therefore probed again, up to *max_passes* passes
    in all; each extra pass costs 2 evaluations per such parameter only.

    Steps only shrink: a parameter whose default probe rises less than the
    limit is inside its quadratic region, and there the larger step is the
    better defence against integration noise. A rise that is not positive -- a
    flat or noisy direction -- also keeps the default, as does a step that has
    reached *min_step*.

    Returns ``(steps, known)``: the calibrated steps, and the pilot values
    ``{point_key: value}`` evaluated at them, so the stencil does not evaluate
    the same point twice.
    """
    pending = [i for i, s in enumerate(scales or [])
               if s == "log10" and i < params.size]
    if not pending:
        return steps, {}

    steps = np.array(steps, dtype=float, copy=True)
    known = {}
    for _ in range(max_passes):
        points = [] if known else [params.copy()]
        for i in pending:
            p_plus = params.copy(); p_plus[i] += steps[i]
            p_minus = params.copy(); p_minus[i] -= steps[i]
            points += [p_plus, p_minus]
        vals = np.asarray(nll_batch(points, label="hessian-step"), dtype=float)
        _check_stencil_values(vals, failure_value, "Hessian step-calibration")
        if not known:
            known[("c",)] = float(vals[0])
            vals = vals[1:]
        f0 = known[("c",)]

        still = []
        for k, i in enumerate(pending):
            f_plus, f_minus = float(vals[2 * k]), float(vals[2 * k + 1])
            rise = 0.5 * (f_plus + f_minus) - f0
            if rise > 2.0 * target and steps[i] > min_step:
                steps[i] = max(min_step, steps[i] * np.sqrt(target / rise))
                still.append(i)
            else:
                known[("d", i, +1)] = f_plus
                known[("d", i, -1)] = f_minus
        pending = still
        if not pending:
            break
    return steps, known


def compute_hessian_batched(nll_batch, params, epsilon=1e-4, scales=None,
                            failure_value=1e10):
    """Central-difference Hessian evaluated as one batch.

    The stencil is fixed in advance -- 1 centre, 2k diagonal points and 4 points
    per off-diagonal pair -- so every evaluation can be submitted at once
    instead of trickling through numdifftools one call at a time. That is
    2k^2 + 1 evaluations with no dependencies, which is exactly what the pool
    is for.

    Log10 steps are calibrated first (see :func:`_calibrate_log_steps`). Its
    pilot values are reused for the final steps, so a parameter whose default
    step already fits costs nothing extra, and one that had to shrink costs 2
    evaluations per calibration pass.
    """
    params = np.atleast_1d(np.asarray(params, dtype=float))
    n = params.size
    steps = _finite_difference_steps(params, epsilon, scales=scales)
    steps, known = _calibrate_log_steps(nll_batch, params, steps, scales,
                                        failure_value)

    # Every stencil point by key; the ones the calibration already evaluated
    # are filled in from it, the rest go to the pool in one batch.
    keys, points = [("c",)], [params.copy()]
    for i in range(n):
        for sign in (+1, -1):
            p = params.copy(); p[i] += sign * steps[i]
            keys.append(("d", i, sign)); points.append(p)
    for i in range(n):
        for j in range(i + 1, n):
            for si, sj in ((+1, +1), (+1, -1), (-1, +1), (-1, -1)):
                p = params.copy(); p[i] += si * steps[i]; p[j] += sj * steps[j]
                keys.append(("o", i, j, si, sj)); points.append(p)

    todo = [k for k, key in enumerate(keys) if key not in known]
    fresh = np.asarray(nll_batch([points[k] for k in todo], label="hessian"),
                       dtype=float)
    _check_stencil_values(fresh, failure_value, "Hessian stencil")
    val = dict(known)
    val.update({keys[k]: float(v) for k, v in zip(todo, fresh)})
    f0 = val[("c",)]

    hessian = np.zeros((n, n))
    for i in range(n):
        hessian[i, i] = (val[("d", i, +1)] - 2.0 * f0
                         + val[("d", i, -1)]) / (steps[i] ** 2)
    for i in range(n):
        for j in range(i + 1, n):
            h_ij = (val[("o", i, j, +1, +1)] - val[("o", i, j, +1, -1)]
                    - val[("o", i, j, -1, +1)] + val[("o", i, j, -1, -1)]
                    ) / (4.0 * steps[i] * steps[j])
            hessian[i, j] = hessian[j, i] = h_ij
    return hessian


def compute_hessian_manual(func, params, epsilon=1e-4):
    n = len(params)
    hessian = np.zeros((n, n))
    f0 = func(params)
    steps = _finite_difference_steps(params, epsilon)
    for i in range(n):
        params_plus  = np.array(params, copy=True)
        params_minus = np.array(params, copy=True)
        step = steps[i]
        params_plus[i]  += step
        params_minus[i] -= step
        hessian[i, i] = (func(params_plus) - 2*f0 + func(params_minus)) / (step**2)
    for i in range(n):
        for j in range(i+1, n):
            pp = np.array(params, copy=True); pm = np.array(params, copy=True)
            mp = np.array(params, copy=True); mm = np.array(params, copy=True)
            si = steps[i]
            sj = steps[j]
            pp[i] += si; pp[j] += sj
            pm[i] += si; pm[j] -= sj
            mp[i] -= si; mp[j] += sj
            mm[i] -= si; mm[j] -= sj
            hessian[i, j] = (func(pp) - func(pm) - func(mp) + func(mm)) / (4 * si * sj)
            hessian[j, i] = hessian[i, j]
    return hessian

def compute_parameter_correlations(cov_matrix):
    """Correlation matrix from a covariance matrix.

    A negative variance on the diagonal is not a numerical curiosity to be
    silenced -- it says the Hessian was not positive definite at the anchor, so
    that direction is not a minimum. Left alone it surfaces as a bare
    ``RuntimeWarning: invalid value encountered in sqrt``, which names neither
    the cause nor the parameters. Say it plainly instead.
    """
    if cov_matrix is None:
        return None
    try:
        diag = np.diag(np.asarray(cov_matrix, dtype=float))
        bad = int(np.sum(~(diag > 0)))
        if bad:
            print(f"[Wald] {bad}/{diag.size} parameter(s) have a non-positive "
                  f"variance, so the Hessian is not positive definite here and "
                  f"their SE and correlations come back NaN. Two usual causes: "
                  f"the anchor is not actually a minimum (check the fit, or that "
                  f"--no-fit was given the fitted x0), or the finite-difference "
                  f"step sits below the objective's numerical noise floor, which "
                  f"makes the Hessian noise.")
        with np.errstate(invalid="ignore"):
            std_devs = np.sqrt(diag)
            return cov_matrix / np.outer(std_devs, std_devs)
    except Exception as e:
        print(f"Error computing correlation matrix: {e}")
        return None


def compute_wald_uncertainty(nll_func, x, bounds=None, loss_scale=1.0, alpha=0.05,
                             nll_batch=None, scales=None):
    """
    Wald standard errors and confidence intervals from the numerically
    differentiated Hessian of *nll_func* at *x*.

    The Hessian of the negative log-likelihood is the observed Fisher
    information, so the covariance matrix is its inverse.  A non-positive-
    definite Hessian means at least one direction in parameter space is flat or
    confounded; rather than giving up entirely we fall back to a pseudo-inverse,
    which keeps usable SEs for the well-determined parameters and produces huge
    or NaN SEs for the degenerate ones.  That is the informative answer — a
    parameter whose SE cannot be computed is itself the finding.

    Parameters
    ----------
    nll_func : callable(array) -> float
        Proper joint NLL, i.e. ``nll_func_fixed`` with sigmas frozen at the
        optimum.  Passing the optimizer's rescaled objective instead would give
        SEs in the wrong units.
    x : array
        Parameter vector at the optimum, in whatever space *nll_func* expects.
    bounds : sequence of (lo, hi) or None
        Used only to clip the reported CIs; a clipped bound is reported so the
        caller can tell a genuinely tight interval from a truncated one.
    loss_scale : float
        Divides the Fisher information.  Leave at 1.0 when *nll_func* is a true
        NLL; set it when the objective is a known multiple of the NLL.
    alpha : float
        1 - confidence level.  0.05 gives the 95% interval.

    Returns
    -------
    (cov, se, ci)
        ``cov`` is the (k, k) covariance matrix or None; ``se`` is a length-k
        array (entries may be NaN) or None; ``ci`` is always a length-k list of
        (lo, hi) tuples, NaN-filled where the SE is unavailable.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    k = x.size
    nan_ci = [(float("nan"), float("nan"))] * k

    n_evals = 2 * k * k + 2 * k + 1
    print(f"\n[Wald] Computing Hessian for {k} parameter(s) "
          f"(~{n_evals} silent NLL evaluations, plus a short step-calibration "
          f"pass for log10 parameters)...")

    if nll_batch is None:
        # Serial runs (no worker pool) go through the same stencil as pooled
        # ones, evaluated one point at a time. The numdifftools route used to
        # be taken here, with a fixed absolute step of 1e-5 and no knowledge of
        # parameter scales: far below the ODE objective's numerical noise for a
        # log10 coordinate, and larger than the parameter itself for a small
        # linear rate constant -- the two failures _finite_difference_steps
        # exists to prevent. It also bypassed the failure-sentinel check, and
        # made a serial run's SEs incomparable with a pooled run's.
        def nll_batch(xs, label=None):
            return [nll_func(np.asarray(xi, dtype=float)) for xi in xs]

    try:
        hessian_raw = compute_hessian_batched(nll_batch, x, scales=scales)
    except Exception as exc:
        print(f"[Wald] Hessian computation failed: {exc}")
        return None, None, nan_ci

    hessian = np.asarray(hessian_raw, dtype=float)
    if hessian.shape != (k, k):
        print(f"[Wald] Hessian has unexpected shape {hessian.shape}, expected {(k, k)}.")
        return None, None, nan_ci
    if not np.all(np.isfinite(hessian)):
        print("[Wald] Hessian contains non-finite entries — the NLL is probably "
              "hitting a failure sentinel near the optimum. Cannot compute SEs.")
        return None, None, nan_ci

    # Symmetrize: finite differences make H slightly asymmetric.
    fisher = 0.5 * (hessian + hessian.T) / float(loss_scale)

    eigvals, eigvecs = np.linalg.eigh(fisher)
    scale_ref = max(float(np.max(np.abs(eigvals))), 1e-300)
    # Directions whose curvature is negligible relative to the stiffest one are
    # unconstrained by the data: flat or exactly confounded.
    null_mask = eigvals <= 1e-8 * scale_ref
    unconstrained = np.zeros(k, dtype=bool)

    if np.any(null_mask):
        print(f"[Wald] Hessian is NOT positive definite / is rank deficient "
              f"(min eigenvalue {eigvals.min():.4g}, largest {scale_ref:.4g}) — "
              f"{int(null_mask.sum())} of {k} direction(s) are flat or confounded.")
        # A pseudo-inverse would hand back a finite, minimum-norm variance for
        # those directions, which reads as a tight CI for a parameter the data
        # cannot pin down at all. Identify which parameters participate in the
        # null space and report no SE for them instead.
        involvement = np.sqrt(np.sum(eigvecs[:, null_mask] ** 2, axis=1))
        unconstrained = involvement > 0.1
        cov = np.linalg.pinv(fisher)
    else:
        try:
            cov = np.linalg.inv(fisher)
        except np.linalg.LinAlgError as exc:
            print(f"[Wald] Hessian inversion failed ({exc}); using pseudo-inverse.")
            cov = np.linalg.pinv(fisher)

    diag = np.asarray(np.diag(cov), dtype=float)
    se = np.full(k, np.nan)
    negative = diag < 0
    if np.any(negative):
        print(f"[Wald] Negative variance for parameter index/indices "
              f"{np.flatnonzero(negative).tolist()} — no SE for those.")
    if np.any(unconstrained):
        print(f"[Wald] Parameter index/indices {np.flatnonzero(unconstrained).tolist()} "
              f"lie in a flat/confounded direction — reporting no SE rather than a "
              f"pseudo-inverse value that would look deceptively tight.")
    ok = ~negative & ~unconstrained & np.isfinite(diag)
    se[ok] = np.sqrt(diag[ok])

    cv = stats.norm.ppf(1.0 - alpha / 2.0)
    ci = []
    clipped = []
    for i in range(k):
        if not np.isfinite(se[i]):
            ci.append((float("nan"), float("nan")))
            continue
        lo = x[i] - cv * se[i]
        hi = x[i] + cv * se[i]
        if bounds is not None and i < len(bounds) and bounds[i] is not None:
            b_lo, b_hi = bounds[i]
            if b_lo is not None and lo < b_lo:
                lo = b_lo
                clipped.append(i)
            if b_hi is not None and hi > b_hi:
                hi = b_hi
                clipped.append(i)
        ci.append((float(lo), float(hi)))

    if clipped:
        print(f"[Wald] CI clipped at the declared bounds for parameter "
              f"index/indices {sorted(set(clipped))} — the interval is at least "
              f"this wide, so widen the bounds if you need the true extent.")

    return cov, se, ci


def _make_anchor_cache(paths, tag, param_names, x_opt, groups, scales,
                       model_text, fixed_sigmas, bounds, enabled=True,
                       sigma_bounds_hash=None):
    """An :class:`AnchorCache` beside this run's profile checkpoints, or None.

    Keyed on exactly what the Hessian depends on, so it is shared with the
    profile's own checkpoint directory and invalidated by the same changes.
    Never raises: a cache that cannot be built just means the Hessian is
    recomputed, which is what happened before it existed.
    """
    try:
        from pyantigen.engine.Profile_checkpoint import spec_fingerprint, default_run_id
        from pyantigen.engine.Anchor_cache import AnchorCache, bounds_fingerprint

        root = paths.get("plot_path") if enabled else None
        if not root:
            return None
        model_hash, spec_hash = spec_fingerprint(
            param_names, x_opt, groups, scales, model_text,
            fixed_sigmas=fixed_sigmas, sigma_bounds_hash=sigma_bounds_hash,
        )
        return AnchorCache(
            root, default_run_id(tag, model_hash, spec_hash),
            model_hash, spec_hash, bounds_fingerprint(bounds),
            n_params=len(param_names), enabled=True,
        )
    except Exception as exc:
        print(f"[Wald] no Hessian cache ({exc}); it will be recomputed.")
        return None


def _attach_wald_stats(out, nll_func, x, bounds, param_names=None, scales=None,
                       nll_batch=None, cache=None):
    """Compute Wald statistics and store them in ``out["stats"]``.

    Shared by all optimization routes so they cannot drift apart again.  When
    *scales* is given the Hessian is taken in the optimizer's (possibly log10)
    space and the results are converted back to linear units for reporting —
    see :func:`_transform_wald_to_linear`.

    With a *cache*, the whole block is reloaded rather than recomputed when the
    model, spec, optimum, scaling and bounds are unchanged. On the SILK APP
    spec that is 513 evaluations at 116 s each -- about 25 minutes of a
    four-hour link, paid again by every link of a chain.
    """
    if cache is not None:
        cached = cache.load()
        if cached is not None:
            out["stats"].update(cached)
            print(f"[Wald] reusing the Hessian cached at {cache.path} "
                  f"(same model, spec, optimum, scaling and bounds).")
            return

    try:
        cov, se, ci = compute_wald_uncertainty(nll_func, x, bounds=bounds,
                                               nll_batch=nll_batch, scales=scales)
        corr = compute_parameter_correlations(cov) if cov is not None else None
        # Kept in the optimizer's own space, before the transform below. The
        # profile and slice walkers place their grids as ``p_opt +/- span*se``
        # with p_opt in opt space, so they need the SE in that space too. The
        # reported ``wald_se`` is in linear units, and handing that to a
        # log10-fitted parameter is a units error with a spectacular failure
        # mode: on PK_Aducanumab it made the grid ~1e4 times too narrow, so
        # every side "ran out of extension steps" a fraction of a percent from
        # the optimum and the interval came back open. It stayed hidden until
        # parameter_scale switched to "auto" on 2026-08-27, because before that
        # these parameters were linear and the two spaces coincided.
        out["stats"]["wald_se_opt"] = se
        if scales is not None:
            se, ci = _transform_wald_to_linear(se, ci, x, scales)
        out["stats"]["wald_cov"] = cov
        out["stats"]["wald_se"] = se
        out["stats"]["wald_ci"] = ci
        if corr is not None:
            out["stats"]["wald_correlation"] = corr
        if se is not None and param_names is not None:
            n_bad = int(np.sum(~np.isfinite(np.asarray(se, dtype=float))))
            if n_bad:
                bad_names = [
                    p for p, s in zip(param_names, np.asarray(se, dtype=float))
                    if not np.isfinite(s)
                ]
                print(f"[Wald] No usable SE for {n_bad} parameter(s): {bad_names}")
        if cache is not None:
            cache.save(out["stats"])
    except Exception as e:
        print(f"Error computing Wald statistics: {e}")


# ---------------------------------------------------------------------------
# Parameter scaling (linear / log10)
# ---------------------------------------------------------------------------
#
# PBPK/QSP rate constants routinely span many orders of magnitude, and the
# bounds in Optimizer_settings.py are multiplicative (val/10, val*10).  Fitting
# log10(p) instead of p makes those bounds symmetric, conditions the problem so
# Nelder-Mead and L-BFGS-B both behave, makes a "+/-10%" probe scale-free, and
# removes the p <= 0 cliff entirely because 10**q is positive by construction.
#
# The optimizer, the Hessian, the slice and the profile walkers all work in
# "opt space"; everything reported to the user -- opt["x"], plots, CIs, CSV and
# JSON -- is converted back to linear units first.  Default is "lin" so specs
# that say nothing behave exactly as before.

_VALID_SCALES = ("lin", "log10")
# "auto" is an input only; it is resolved per parameter before anything else
# sees the list, so every consumer still deals in _VALID_SCALES.
_SCALE_INPUTS = _VALID_SCALES + ("auto",)
_LN10 = np.log(10.0)

# A range spanning at least this many decades between two positive numbers is
# taken as multiplicative. Bounds written as (v/10, v*10) span exactly two.
_AUTO_MIN_DECADES = 1.0

_VALID_FIT_MODES = ("optimize", "evaluate_x0")

# Keys authors may place in optimizer_kwargs that configure the engine rather
# than scipy. They must be stripped before any call to scipy.optimize.
_ENGINE_ONLY_OPTIMIZER_KEYS = (
    "events_depend_on_opt_param",
    "profile_without_opt",      # deprecated, superseded by run_settings["fit_mode"]
    "profile_method",
    "profile_optimizer_kwargs",
    "profile_grid",             # read by pyantigen.engine.Model_optimize._profile_kwargs
    "profile_walk",             # WalkSettings fields for the AMICI profile: see pyantigen.engine.Profile_amici.settings_from_spec
    # Multi-start as its own stage: see _resolve_multistart_stage.
    "multistart_method",
    "multistart_optimizer_kwargs",
    "multistart_limits",
    "multistart_triage",
    "multistart_gradient",
    # The fit's gradient from AMICI sensitivities: see pyantigen.engine.Analytic_gradient.
    "analytic_gradient",
    # What to do when the bounds reach parameters a schedule cannot be integrated at.
    "schedule_bounds",
    # How a data-floored block's sigma is resolved, "cap" (default) or "fixed": see apply_sigma_floor_setting.
    "sigma_floor",
)


def _resolve_fit_mode(fit_mode, optimizer_kwargs):
    """Decide whether to run the optimizer or just evaluate the starting point.

    ``fit_mode`` belongs to run_settings -- it is a per-run decision ("today,
    skip the fit and just profile the stored parameters"), not a property of the
    optimization spec, and it is not a scipy argument.  The old
    ``profile_without_opt`` key inside optimizer_kwargs is still honoured, with a
    notice, so existing specs keep working.
    """
    legacy = bool((optimizer_kwargs or {}).get("profile_without_opt", False))
    if fit_mode is None:
        if legacy:
            print("[opt] NOTE: 'profile_without_opt' in optimizer_kwargs is deprecated. "
                  "Set run_settings[\"fit_mode\"] = \"evaluate_x0\", or pass --no-fit, "
                  "so the choice lives with the run rather than the spec.")
            return "evaluate_x0"
        return "optimize"
    if fit_mode not in _VALID_FIT_MODES:
        raise ValueError(
            f"Unknown fit_mode {fit_mode!r}; expected one of {_VALID_FIT_MODES}"
        )
    if legacy and fit_mode == "optimize":
        print("[opt] NOTE: fit_mode='optimize' from run_settings overrides the "
              "deprecated profile_without_opt=True in this spec.")
    return fit_mode


def _resolve_profile_optimizer(method, optimizer_kwargs):
    """Method and kwargs for the profile-likelihood nuisance re-optimization.

    Defaults to the spec's own ``method`` rather than a hardcoded L-BFGS-B: a
    gradient method reads the 1e10 failure sentinel as a cliff and stalls at the
    start point, which looks exactly like an unidentifiable parameter.  Override
    per spec with ``profile_method`` / ``profile_optimizer_kwargs`` inside
    optimizer_kwargs.
    """
    kw = optimizer_kwargs or {}
    explicit = kw.get("profile_method")
    profile_method = explicit or method or "Nelder-Mead"
    # A global search is how the FIT finds its basin; it is not what a profile
    # point's nuisance minimization wants. Every point is a local minimization
    # started at a known good place, and running differential evolution on each
    # of them would multiply the cost by a population and search a box the
    # profile has no use for. Inheriting the fit's method is right for every
    # local method and wrong for these, so they fall back to Nelder-Mead unless a
    # spec asks otherwise in profile_method.
    if not explicit and profile_method.lower() in _GLOBAL_METHODS:
        profile_method = "Nelder-Mead"
    profile_kwargs = kw.get("profile_optimizer_kwargs") or {}
    return profile_method, profile_kwargs


def _resolve_multistart_stage(method, optimizer_kwargs):
    """Method and kwargs for a separate multi-start stage, or (None, {}).

    Absent ``multistart_method`` in optimizer_kwargs, multi-start is what it
    always was: every start is fitted with the spec's own method and options and
    the best of them IS the fit.

    Present, multi-start becomes a stage that runs BEFORE the fit. Each start is
    run with this method and ``multistart_optimizer_kwargs`` -- typically a
    bounds-respecting method with a small iteration cap, since the point is to
    find the basin, not to converge -- and the best point it reaches is where
    the standard fit then starts. A global method is not accepted here: it would
    search the box the starts are meant to sample.
    """
    kw = optimizer_kwargs or {}
    ms_method = kw.get("multistart_method")
    if not ms_method:
        return None, {}
    if str(ms_method).lower() in _GLOBAL_METHODS:
        raise ValueError(
            f"multistart_method {ms_method!r} is a global method; the multi-start "
            f"stage runs a local method from each sampled start.")
    return ms_method, dict(kw.get("multistart_optimizer_kwargs") or {})


# What a multi-start evaluation may spend, and what a failure costs.
#   max_attempts   safe_simulate attempts per simulation, the first included.
#   max_depth      levels of time-span subdivision after those fail; 0 = none.
#   failure_dnll   a failed evaluation is scored at the worst finite NLL among
#                  the screened starts PLUS this, instead of 1e10.
# 1e10 is a cliff: a gradient method that steps into it reads a slope of
# ~1e10/step, shrinks to nothing and stalls. A finite, merely large penalty is
# something the line search can step back from. It is fixed once, from the
# screen, so the surface does not move under the optimizer while it runs.
_MULTISTART_LIMIT_DEFAULTS = {"max_attempts": 4, "max_depth": 0, "failure_dnll": 1000.0}


def _resolve_multistart_limits(optimizer_kwargs):
    """The multi-start stage's evaluation limits: defaults overlaid by the spec's
    ``multistart_limits``. An unknown key is an error, not a silent no-op."""
    given = dict((optimizer_kwargs or {}).get("multistart_limits") or {})
    unknown = sorted(set(given) - set(_MULTISTART_LIMIT_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown multistart_limits key(s) {unknown}; expected a "
                         f"subset of {sorted(_MULTISTART_LIMIT_DEFAULTS)}")
    out = {**_MULTISTART_LIMIT_DEFAULTS, **given}
    if out["failure_dnll"] is not None and not float(out["failure_dnll"]) > 0:
        raise ValueError("multistart_limits['failure_dnll'] must be positive, or "
                         "None to keep the 1e10 failure value")
    return out


def _resolve_named(value, param_names, label):
    """Normalize a per-parameter spec value (``x0`` or ``bounds``) to a list
    aligned with ``param_names``.

    Accepts a ``{name: value}`` dict or an explicit sequence already aligned
    with ``param_names`` position-for-position -- the same duality
    ``_resolve_scales`` already gives ``parameter_scale``, for the same
    reason: ``param_names``, ``x0`` and ``bounds`` are three separately
    authored per-parameter lists that today have no cross-check that they
    actually correspond, so reordering or editing one without the matching
    edit to the others is a silent misalignment, not an error. A dict closes
    that off structurally.

    Unlike ``parameter_scale``'s dict, where an unlisted name safely defaults
    to "lin", there is no safe default for a missing x0 or bounds entry -- so
    both an unknown name (a typo, or a name that's no longer in param_names)
    and a missing one (an omission) raise, naming the parameter, rather than
    silently doing something plausible-looking with the wrong one or falling
    back to unbounded.
    """
    if value is None:
        return None
    if isinstance(value, dict):
        names = set(param_names)
        unknown = sorted(set(value) - names)
        missing = sorted(names - set(value))
        if unknown or missing:
            problems = []
            if unknown:
                problems.append(f"unknown name(s) {unknown}")
            if missing:
                problems.append(f"missing name(s) {missing}")
            raise ValueError(
                f"{label} dict does not match param_names: "
                + "; ".join(problems)
            )
        return [value[name] for name in param_names]
    values = list(value)
    if len(values) != len(param_names):
        raise ValueError(
            f"{label} has {len(values)} entries but there are "
            f"{len(param_names)} parameters"
        )
    return values


def _resolve_bounds(bounds, param_names):
    """``bounds`` as a ``{name: (lo, hi)}`` dict or an aligned sequence,
    normalized to the list every downstream consumer (``_param_bounds``,
    ``_multistart_points``, the Wald Hessian, the profile grid, ``EvalSpec``,
    checkpoint fingerprinting) already expects. ``None`` means unbounded and
    passes through unchanged -- see ``_resolve_named``.
    """
    return _resolve_named(bounds, param_names, "bounds")


def _resolve_x0(x0, param_names):
    """``x0`` as a ``{name: value}`` dict or an aligned sequence, normalized
    the same way as ``_resolve_bounds``. Unlike bounds, x0 is required --
    ``None`` is a spec error, not "no starting point".
    """
    resolved = _resolve_named(x0, param_names, "x0")
    if resolved is None:
        raise ValueError("x0 is required and was None")
    return resolved


def _auto_scale(value, bound, search_decades=None,
                min_decades=_AUTO_MIN_DECADES):
    """Pick 'log10' or 'lin' for one parameter.

    ``search_decades`` is consulted first and ``bounds`` only as a fallback.
    That ordering is the point: the radius states how the author thinks of the
    parameter, multiplicatively or not, while bounds are meant to carry
    physics. Reading the scale off bounds alone means dropping a physical limit
    silently reverts the fit to linear, which is the outcome this prevents.

    Fitting a multiplicative parameter linearly is what makes a single absolute
    ``xatol`` incomparable across a vector whose magnitudes differ by decades,
    and what drives the Hessian's dynamic range past what float64 can invert --
    which is why every Wald SE on the larger specs here comes back None.

    Anything that can reach zero or go negative stays linear: log10 has no
    meaning there, and _to_opt_space would raise.

    WHAT CHANGED 2026-09-09, and why. This used to return log10 only when
    ``2*search_decades >= min_decades``, i.e. only for a radius of at least
    half a decade. That tied two unrelated decisions together: how wide to
    scatter multi-start points, and whether the parameter is multiplicative.
    Wanting a tighter scatter is an ordinary thing to want, and at
    search_decades below 0.5 it silently switched EVERY parameter to linear --
    the one outcome the docstring above says this function exists to prevent,
    triggered by a field whose name says nothing about scaling.

    A radius expressed in DECADES is already a declaration that the author
    thinks multiplicatively; how many decades is a separate question about
    search width. So any positive, finite ``search_decades`` now means log10,
    and ``min_decades`` governs only the bounds fallback, where a span is
    genuinely evidence about the parameter's nature.
    """
    if value is None or not np.isfinite(value) or value <= 0:
        return "lin"

    if search_decades is not None:
        try:
            d = float(search_decades)
        except (TypeError, ValueError):
            d = None
        if d is not None and np.isfinite(d) and d > 0:
            return "log10"

    if bound is None:
        return "lin"
    lo, hi = bound
    if lo is None or hi is None or lo <= 0 or hi <= lo:
        return "lin"
    return "log10" if np.log10(hi / lo) >= min_decades else "lin"


def _resolve_scales(parameter_scale, param_names, bounds=None, x0=None,
                    search_decades=None):
    """Normalize a ``parameter_scale`` spec to a list of per-parameter scales.

    Accepts None (all linear), a single string applied to every parameter, a
    {name: scale} dict (unlisted names default to "lin"), or an explicit
    per-parameter sequence.

    The string "auto" -- alone, or per parameter in a dict or sequence -- defers
    to ``_auto_scale``, which reads the decision off that parameter's bounds.
    """
    k = len(param_names)
    if parameter_scale is None:
        return ["lin"] * k
    if isinstance(parameter_scale, str):
        scales = [parameter_scale] * k
    elif isinstance(parameter_scale, dict):
        unknown = set(parameter_scale) - set(param_names)
        if unknown:
            raise ValueError(
                f"parameter_scale names not in param_names: {sorted(unknown)}"
            )
        scales = [parameter_scale.get(name, "lin") for name in param_names]
    else:
        scales = list(parameter_scale)
        if len(scales) != k:
            raise ValueError(
                f"parameter_scale has {len(scales)} entries but there are "
                f"{k} parameters"
            )
    bad = [s for s in scales if s not in _SCALE_INPUTS]
    if bad:
        raise ValueError(
            f"Unknown parameter scale(s) {bad}; valid options are {_SCALE_INPUTS}"
        )
    if "auto" in scales:
        vals = list(x0) if x0 is not None else [None] * k
        bnds = list(bounds) if bounds is not None else [None] * k
        if len(vals) != k or len(bnds) != k:
            raise ValueError(
                "parameter_scale='auto' needs x0 and bounds aligned with "
                f"param_names ({k} entries); got {len(vals)} and {len(bnds)}"
            )
        scales = [
            _auto_scale(vals[i], bnds[i], search_decades) if s == "auto" else s
            for i, s in enumerate(scales)
        ]
    return scales


_START_SAMPLERS = ("lhs", "sobol")


def _multistart_points(x0, bounds, scales, n_starts, search_decades=None,
                       seed=None, verbose=True, sampler="lhs"):
    """Starting points for a multi-start fit, in opt space.

    Point 0 is always the declared x0, so a multi-start run can never come back
    worse than the single fit it replaces.  The rest are a Latin hypercube over
    a radius *around* x0 -- ``search_decades`` in opt units for a log-scaled
    parameter, which makes the perturbation multiplicative and therefore the
    right shape for a rate constant.

    ``sampler`` is "lhs" (default, Latin hypercube) or "sobol" (scrambled Sobol
    sequence).  Sobol fills the box more evenly in higher dimension, but its
    balance properties hold only when the number of points is a power of two,
    so ``n_starts - 1`` should be 2, 4, 8, ... (n_starts = 3, 5, 9, 17).  Any
    other count still runs, with a warning from scipy.

    Sampling a radius rather than the whole declared box is the part that pays.
    On the NfL fit, drawing log-uniformly across its (1e-9, 1) bound put three
    of ten starts nine decades below the answer and they converged to a basin
    11 nats worse; the same budget spent within two decades of x0 found the
    global optimum three times in ten.
    """
    x0 = np.asarray(x0, dtype=float)
    k = len(x0)
    try:
        n = max(1, int(n_starts))
    except (TypeError, ValueError):
        n = 1
    if n == 1 or k == 0:
        return [x0.copy()]

    lo = np.empty(k)
    hi = np.empty(k)
    for i in range(k):
        lb, ub = _param_bounds(bounds, i)
        if search_decades and scales[i] == "log10":
            # opt space is log10(p), so a radius in decades is a radius here.
            r = float(search_decades)
        elif search_decades and np.isfinite(x0[i]) and x0[i] != 0.0:
            # A linear parameter has no decades; spread it relatively instead.
            r = abs(x0[i]) * 0.5
        elif np.isfinite(lb) and np.isfinite(ub):
            r = (ub - lb) / 2.0
        else:
            r = max(abs(x0[i]), 1.0) * 0.5
        lo[i] = max(x0[i] - r, lb)
        hi[i] = min(x0[i] + r, ub)
        if not hi[i] > lo[i]:          # bound collapsed the range to a point
            lo[i] = hi[i] = x0[i]

    sampler = str(sampler or "lhs").lower()
    if sampler not in _START_SAMPLERS:
        raise ValueError(f"start_sampler must be one of {_START_SAMPLERS}, "
                         f"got {sampler!r}")
    how = "Sobol" if sampler == "sobol" else "Latin hypercube"
    try:
        from scipy.stats import qmc
        if sampler == "sobol":
            unit = qmc.Sobol(d=k, scramble=True, seed=seed).random(n - 1)
        else:
            unit = qmc.LatinHypercube(d=k, seed=seed).random(n - 1)
    except Exception:
        how = "uniform random"
        unit = np.random.default_rng(seed).random((n - 1, k))

    pts = [x0.copy()] + [lo + row * (hi - lo) for row in unit]
    if verbose:
        print(f"[opt] multi-start: {n} starts ({how}); start 1 is the spec's x0")
    return pts


def _run_multistart(objective, starts, method, bounds, opt_kw, scales,
                    screen=True, failure_value=1e10, verbose=True,
                    failure_dnll=None, penalty_reference=None,
                    cluster_radius=0.15, report_dnll=1.0, summary=None,
                    resume=None, on_fit=None, stop_check=None,
                    fd=None, grad_batch=None, gradient_where="serial", analytic=None):
    """Fit from every start, keep the best, and report the spread.

    Gradient methods (see ``Multistart.GRADIENT_METHODS``) take their gradient
    from ``Multistart.FDObjective`` when *fd* (``resolve_gradient``'s dict, scheme
    not "scipy") is given: x and its perturbed points are evaluated as ONE batch,
    by ``grad_batch(points) -> values`` (the worker pool) or, without one, in this
    process. Each record then says how the gradient was taken, and its ``nfev`` is
    the number of objective evaluations rather than scipy's call count.

    *analytic*, a callable ``x -> d objective / dx`` (opt space), replaces the finite
    differences altogether for a gradient method: ``Multistart.AnalyticObjective``
    takes the value from the objective and the gradient from it.

    Resumable, for a stage that can be killed between fits: ``resume`` is a list
    aligned with *starts* holding each fit's record from an earlier launch (or
    None where it never finished), which is used as it stands instead of fitting
    again; ``on_fit(i, record)`` is called as each fit finishes, so the caller can
    keep it; ``stop_check(n_remaining)`` is called before each new fit and may
    raise to stop the run. A kill INSIDE one fit loses that fit and no other.

    The spread is as much the point as the best value.  If every start lands on
    the same NLL the objective is unimodal in that region and one start will do
    from here on.  If they scatter, the fit is start-dependent, and a profile or
    confidence interval anchored on any single one of them is measuring the
    wrong basin -- which the engine can otherwise only discover much later, via
    ``profile_anchor_gap`` finding a point better than the reported optimum.

    ``failure_dnll``: when given, an evaluation that fails (the objective's
    ``failure_value``, or a non-finite NLL) is scored at the worst finite NLL
    seen in the screen plus this, for the fits. The fits then see a large but
    finite wall rather than a 1e10 cliff, which a gradient method such as
    L-BFGS-B can step back from. The reference is fixed once, so the surface
    does not move while the optimizer runs. ``penalty_reference`` supplies that
    reference when the caller has already scored the starts (the triage), so
    nothing is evaluated again here.

    The spread is reported as BASINS: fits whose end points lie within
    ``cluster_radius`` (RMS decades per parameter, log10 space) share one, and
    only a basin at least ``report_dnll`` worse than the best is called a
    different optimum. ``summary``, a dict, is filled with the result.
    """
    from scipy.optimize import minimize

    from pyantigen.engine.Multistart import GRADIENT_METHODS, AnalyticObjective, FDObjective

    starts = [np.asarray(s, dtype=float) for s in starts]

    # Screen with one evaluation each before committing to whole fits. Any
    # sampler will eventually propose a point where the model cannot be
    # integrated, and a Nelder-Mead run started there spends dozens of failed
    # integrations -- each dragging safe_simulate's retry ladder behind it --
    # to learn what a single evaluation already said. The screen still pays for
    # one such evaluation; if that is happening often, the search radius is too
    # wide for the model rather than the screen being at fault.
    #
    # Start 1 is never screened out. It is the spec's own x0, and if that
    # cannot be integrated the caller needs to see the failure, not a silent skip.
    def _eval(s):
        try:
            return float(objective(s))
        except Exception:
            return float("inf")

    from scipy.optimize import OptimizeResult

    seen = []          # finite NLLs from the screen: the failure penalty's reference
    if penalty_reference is not None and np.isfinite(penalty_reference):
        seen.append(float(penalty_reference))
    if screen and len(starts) > 1:
        kept, dropped = [], 0
        for i, s in enumerate(starts):
            if i == 0 and failure_dnll is None:
                kept.append(s)
                continue
            v = _eval(s)
            ok = np.isfinite(v) and v < failure_value
            if ok:
                seen.append(v)
            if i == 0 or ok:
                kept.append(s)
            else:
                dropped += 1
        if dropped and verbose:
            print(f"  [opt] {dropped}/{len(starts) - 1} sampled start(s) dropped: "
                  f"the model does not integrate there.")
        starts = kept

    fit_objective, failed, penalty = objective, [0], None
    if failure_dnll is not None:
        if not seen and starts:
            v = _eval(starts[0])
            if np.isfinite(v) and v < failure_value:
                seen.append(v)
        if seen:
            penalty = max(seen) + float(failure_dnll)

            def fit_objective(x):
                v = _eval(x)
                if np.isfinite(v) and v < failure_value:
                    return v
                failed[0] += 1
                return penalty

            if verbose:
                print(f"  [opt] a failed evaluation scores {penalty:.6g} "
                      f"(worst scored nll {max(seen):.6g} + {float(failure_dnll):g}) "
                      f"during the multi-start fits.")
        elif verbose:
            print("  [opt] no screened start evaluated, so failed evaluations keep "
                  "their 1e10 value in the multi-start fits.")

    records, best, best_i = [], None, -1
    for i, s in enumerate(starts):
        s = np.asarray(s, dtype=float)

        # A fit finished in an earlier launch comes back as it was recorded.
        saved = resume[i] if resume is not None and i < len(resume) else None
        if saved is not None:
            ok_saved = saved.get("x") is not None and saved.get("fun") is not None
            r = (OptimizeResult(x=_to_opt_space(saved["x"], scales), fun=float(saved["fun"]),
                                success=bool(saved.get("success")),
                                message=str(saved.get("message", "")),
                                nfev=saved.get("nfev")) if ok_saved else None)
            fun = float(saved["fun"]) if ok_saved else float("inf")
            records.append(dict(saved))
            if r is not None and (best is None or fun < best.fun):
                best, best_i = r, i
            if verbose:
                mark = "  <-- best so far" if i == best_i else ""
                print(f"  [opt] start {i + 1}/{len(starts)}: nll={fun:.6g}  "
                      f"(finished in an earlier launch){mark}", flush=True)
            continue

        if stop_check is not None:
            stop_check(len(starts) - i)
        fdo, gradient_info = None, None
        try:
            if ((analytic is not None or (fd is not None and fd.get("scheme") != "scipy"))
                    and str(method).lower() in GRADIENT_METHODS):
                import time as _time
                if analytic is not None:
                    fdo = AnalyticObjective(fit_objective, analytic, bounds, scales,
                                            failure_value=failure_value, penalty=penalty)
                    gradient_info = {"scheme": "analytic", "step": None, "where": "serial"}
                else:
                    batch = grad_batch if grad_batch is not None else (
                        lambda pts: [_eval(p) for p in pts])
                    fdo = FDObjective(batch, bounds, scales, step=fd["step"],
                                      scheme=fd["scheme"], failure_value=failure_value,
                                      penalty=penalty)
                    gradient_info = {"scheme": fd["scheme"], "step": fd["step"],
                                     "where": gradient_where}
                t_fit0, n_iter = _time.time(), [0]

                def _progress_line(_xk, _fdo=fdo, _t0=t_fit0, _n=n_iter):
                    _n[0] += 1
                    if verbose:
                        print(f"      iteration {_n[0]}: last nll {_fdo.last_f:.6g}, "
                              f"{_fdo.n_evals} evaluation(s), {_time.time() - _t0:.0f} s",
                              flush=True)

                r = minimize(fdo, s, jac=True, method=method, bounds=bounds or None,
                             callback=_progress_line, **opt_kw)
            else:
                r = minimize(fit_objective, s, method=method,
                             bounds=bounds or None, **opt_kw)
            fun = float(r.fun)
            ok, msg = bool(r.success), str(r.message)
            if penalty is not None and fun >= penalty:
                # Ended on the failure plateau: not an optimum of anything.
                fun, ok = float("inf"), False
                msg = "ended where the model does not integrate (failure penalty)"
        except Exception as exc:
            r, fun, ok = None, float("inf"), False
            msg = f"{type(exc).__name__}: {exc}"
        records.append({
            "start": _to_linear(s, scales).tolist(),
            "fun": fun if np.isfinite(fun) else None,
            "success": ok,
            "message": msg,
            "nfev": (fdo.n_evals if fdo is not None
                     else getattr(r, "nfev", None) if r is not None else None),
            "x": (_to_linear(r.x, scales).tolist()
                  if r is not None and np.isfinite(fun) else None),
        })
        if fdo is not None:
            records[-1]["nit"] = getattr(r, "nit", None) if r is not None else None
            records[-1]["gradient"] = {**gradient_info, "n_gradients": fdo.n_calls,
                                       "n_retried": fdo.n_retried,
                                       "n_zeroed_components": fdo.n_zeroed}
            if analytic is not None:
                records[-1]["gradient"]["n_fallback"] = fdo.n_fallback
                records[-1]["gradient"]["last_error"] = fdo.last_error
        if on_fit is not None:
            on_fit(i, records[-1])
        if r is not None and np.isfinite(fun) and (best is None or fun < best.fun):
            best, best_i = r, i
        if verbose:
            mark = "  <-- best so far" if i == best_i else ""
            print(f"  [opt] start {i + 1}/{len(starts)}: nll={fun:.6g}{mark}",
                  flush=True)

    if verbose and failed[0]:
        print(f"  [opt] {failed[0]} evaluation(s) failed during the multi-start fits "
              f"and were scored at the failure penalty.")

    from pyantigen.engine.Multistart import basins as _basins
    done = [i for i, rec in enumerate(records) if rec["x"] is not None]
    found, verdict, text = _basins(
        [records[i]["x"] for i in done] or np.zeros((0, 1)),
        [records[i]["fun"] for i in done], cluster_radius, report_dnll)
    # Basin members are indices into `done`; report them as start numbers.
    for b in found:
        b["members"] = [done[m] for m in b["members"]]
    if summary is not None:
        summary.update({"basins": found, "verdict": verdict, "n_fits": len(records),
                        "n_failed_evals": int(failed[0])})
    if verbose and records:
        print(f"\n[opt] multi-start: {len(records)} fit(s)"
              + (f", best {best.fun:.6g} from start {best_i + 1}" if best is not None else "")
              + f". {text}")
        if len(found) > 1:
            for n_b, b in enumerate(found, 1):
                print(f"        basin {n_b}: nll {b['nll']:.6g}, "
                      f"start(s) {[m + 1 for m in b['members']]}")
    return best, records, best_i


def _persist_stage_result(fit_cache, report, records, staged_start, x0_lin, scales):
    """Keep what the multi-start stage found, so a kill after it costs nothing.

    Two records, in this order:

    * the report (see ``FitCache.save_multistart``), so a relaunch can still say
      how the starting point was found;
    * the stage's best point as the fit's partial. The standard fit starts from
      whatever partial is on record, and this is what makes that the stage's
      choice. ``cal_x_lin`` is x0, not the stage's best: the stage scores x0
      first, so the noise floors were calibrated THERE, and a resume must
      re-evaluate that point before anything else to score against the same
      floors again (see ``FitCache.save_partial``).

    The FIT's partial is not written while the stage runs -- the objective's own
    best-point writes are switched off for it -- so a kill DURING the stage leaves
    no partial; what it leaves is the stage's own checkpoint (see
    ``_run_multistart_stage``), which the relaunch continues from.
    """
    if fit_cache is None or report is None:
        return
    fit_cache.save_multistart({**report, "starts": records})
    if staged_start is not None and report.get("best_fun") is not None:
        fit_cache.save_partial(
            _to_linear(staged_start, scales), report["best_fun"], n_evals=0,
            force=True, cal_x_lin=np.asarray(x0_lin, dtype=float))
        # The result is on record, so the checkpoint that led to it is not
        # needed. Cleared only AFTER the partial, so a kill between the two
        # leaves both and the relaunch skips the stage on the partial. When no
        # fit finished there is no partial and the checkpoint stays: a relaunch
        # then finds every fit recorded and reaches the same verdict at once.
        fit_cache.clear_stage()


def _load_saved_multistart(fit_cache):
    """(report, records) the fit cache kept from the launch that ran the stage,
    or (None, None). The report is marked ``"from_cache": True`` so a result
    never presents a stage it did not run in this process as if it had."""
    saved = fit_cache.load_multistart() if fit_cache is not None else None
    if not saved:
        return None, None
    report = {k: v for k, v in saved.items() if k != "starts"}
    report["from_cache"] = True
    return report, saved.get("starts")


def _now():
    """The clock the stage's timings read; a seam for tests."""
    import time
    return time.time()


def _stage_signature(candidates, tri, limits, ms_method, ms_kw, n_fits, gradient=None, analytic=False):
    """Identity of what a stage checkpoint holds scores for.

    The fit cache's own key already covers the spec, so a checkpoint cannot
    normally meet a different stage; this is the check that does not rely on
    that. Where the candidates are scored, or the gradients evaluated (the pool or
    here), is left out: it changes how long they take, not what they are. The
    gradient's step and scheme ARE in it: they change where a fit ends.
    """
    import hashlib
    import json
    blob = json.dumps({
        "candidates": [[round(float(v), 12) for v in np.atleast_1d(c)] for c in candidates],
        "triage": {k: tri[k] for k in sorted(tri) if k != "parallel"},
        "limits": limits, "method": str(ms_method), "kw": ms_kw, "n_fits": int(n_fits),
        "gradient": ({k: gradient[k] for k in sorted(gradient) if k != "parallel"}
                     if gradient else None),
        **({"analytic_gradient": True} if analytic else {}),
    }, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class _PoolHolder:
    """The worker pool a stage may use, built on first use and closed once.

    The fast pass and the local fits' gradients share ONE pool: building it costs
    every worker a spawn and a compile of every model, so it is paid once for the
    stage. If the builder cannot make one (or it breaks), ``get`` returns None
    from then on and the callers score serially.
    """

    def __init__(self, builder):
        self.builder, self.ev, self.tried = builder, None, False

    def get(self):
        if self.ev is None and self.builder is not None and not self.tried:
            self.tried = True
            self.ev = self.builder()
        return self.ev

    @property
    def n_workers(self):
        return int(getattr(self.ev, "n_workers", 1) or 1) if self.ev is not None else 1

    def drop(self):
        ev, self.ev = self.ev, None
        if ev is not None:
            try:
                ev.shutdown()
            except Exception:
                pass

    close = drop


def _run_multistart_stage(objective, candidates, x0, bounds, scales, ms_method,
                          ms_kw_raw, tri, limits, *, n_fits, method, fast=False,
                          verbose=True, pool_builder=None, n_workers_hint=None,
                          fit_cache=None, budget=None, gradient=None, analytic=None):
    """The multi-start stage; see :func:`_run_multistart_stage_body`.

    This wrapper owns the worker pool's lifetime: whatever the body does, the pool
    it used is shut down when the stage ends, even on a kill-like exception.
    """
    holder = _PoolHolder(pool_builder)
    try:
        return _run_multistart_stage_body(
            objective, candidates, x0, bounds, scales, ms_method, ms_kw_raw, tri, limits,
            n_fits=n_fits, method=method, fast=fast, verbose=verbose, holder=holder,
            n_workers_hint=n_workers_hint, fit_cache=fit_cache, budget=budget,
            gradient=gradient, analytic=analytic)
    finally:
        holder.close()


def _run_multistart_stage_body(objective, candidates, x0, bounds, scales, ms_method,
                               ms_kw_raw, tri, limits, *, n_fits, method, fast=False,
                               verbose=True, holder=None, n_workers_hint=None,
                               fit_cache=None, budget=None, gradient=None, analytic=None):
    """The multi-start stage: triage the candidates, then fit from the survivors.

    *candidates* are opt-space points, row 0 the spec's x0 (see
    ``_multistart_points``). The steps and what they are for are in
    ``pyantigen.engine.Multistart``; this function owns what that module cannot,
    the objective and the solver settings.

      fast pass     one evaluation per candidate, at relaxed tolerances and under
                    the limited retry ladder (a failure raises at once and
                    counts as infeasible).
      triage        prune, rank, cluster, pick one leader per niche.
      fits          ``ms_method`` from x0 and the leaders, at the CONFIGURED
                    tolerances but still under the limited ladder, with a failed
                    evaluation scored at a finite wall (see ``_run_multistart``).

    RESUMABLE. With a *fit_cache* the stage keeps a checkpoint, rewritten after
    every candidate scored (every chunk, on the pool) and every fit finished. A
    relaunch after a kill skips what is recorded: candidates already scored are
    not scored again, the reference set is recomputed from the scores (it is
    deterministic), and fits already finished are used as they stand. What a kill
    costs is the evaluation, or the one local fit, that was in flight. x0 is the
    exception: it is ALWAYS scored again, first, because it is where the noise
    floors are calibrated and so must be in the process that goes on to score
    the rest; the score it gives is also checked against the recorded one.

    With a *budget* that has a stop time, the stage stops between candidates,
    chunks and fits, saves, and raises
    :class:`~pyantigen.engine.Deadline.DeadlineReached`. On a preemptible
    partition there is no stop time and only the kill-and-resume path applies.

    Returns ``(start, records, report)``: the best point reached in opt space
    (None if every fit failed), one record per fit, and a plain-data report of
    what the stage did and found.
    """
    import time

    from pyantigen.engine.Deadline import DeadlineReached
    from pyantigen.engine.Multistart import json_safe
    from pyantigen.engine.Multistart import triage as _triage
    from pyantigen.engine.Simulate import relaxed_tolerances, retry_limits

    ms_kw = _prepare_optimizer_kwargs(ms_method, ms_kw_raw, fast, None, None)
    cand_lin = np.array([_to_linear(s, scales) for s in candidates])
    n = len(candidates)
    n_cand = n - 1
    if verbose:
        print(f"[opt] multi-start stage: triage {n_cand} candidate(s) + x0 at "
              f"{tri['tolerance_factor']:g}x relaxed tolerances; fit from at most "
              f"{n_fits} with {ms_method}, then the standard fit ({method}) from "
              f"the best. Per evaluation: {limits['max_attempts']} solver "
              f"attempt(s), subdivision depth {limits['max_depth']}.", flush=True)

    def _finite(v):
        return v if np.isfinite(v) and v < 1e10 else np.inf

    # -- the checkpoint -------------------------------------------------------
    sig = _stage_signature(candidates, tri, limits, ms_method, ms_kw, n_fits, gradient,
                           analytic=analytic is not None)
    st = None
    if fit_cache is not None:
        saved = fit_cache.load_stage()
        if saved is not None and saved.get("version") == 1 and saved.get("signature") == sig:
            st = saved
            st["launches"] = int(st.get("launches", 1)) + 1
        elif saved is not None and verbose:
            print("[opt] a multi-start checkpoint from an earlier launch does not "
                  "match this stage (different candidates or settings); starting "
                  "the stage over.", flush=True)
    if st is None:
        st = {"version": 1, "signature": sig, "launches": 1, "scores": {}, "fits": {},
              "seconds": {"triage": 0.0, "fits": 0.0}}
    prior = {"scores": len([k for k in st["scores"] if k != "0"]), "fits": len(st["fits"])}
    phase = {"name": "triage", "base": float(st["seconds"].get("triage", 0.0)), "t0": _now()}

    def _tick():
        st["seconds"][phase["name"]] = phase["base"] + (_now() - phase["t0"])

    def _save():
        if fit_cache is not None:
            _tick()
            fit_cache.save_stage(json_safe(st))

    def _stop(n_remaining, label):
        if budget is not None and budget.is_limited and time.time() >= budget.work_deadline():
            _save()
            raise DeadlineReached(n_remaining, label=label)

    def _score_here(i):
        """Candidate i, scored in this process: relaxed tolerances, limited ladder."""
        with retry_limits(limits["max_attempts"], limits["max_depth"]), \
                relaxed_tolerances(tri["tolerance_factor"]):
            try:
                v = _finite(float(objective(candidates[i])))
            except Exception:
                v = np.inf
        st["scores"][str(i)] = float(v) if np.isfinite(v) else None

    # 1-2. Fast pass. A failure under the limited ladder raises, which the
    # objective turns into its failure value; either way it is infeasible here.
    #
    # x0 goes first, serially, in this process and at the CONFIGURED tolerances.
    # Whatever the objective calibrates on first use (the noise floors) is then
    # calibrated from the spec's own x0 on the real model, and a pool built
    # afterwards is seeded from that rather than from whichever candidate each
    # worker happens to draw first. It also makes x0's score exact -- and on a
    # relaunch it is the same calibration the interrupted launch scored under.
    t_fast0 = _now()
    t0 = _now()
    v0 = np.inf
    with retry_limits(limits["max_attempts"], limits["max_depth"]):
        try:
            v0 = _finite(float(objective(candidates[0])))
        except Exception:
            pass
    t_x0 = _now() - t0
    before = st["scores"].get("0")
    if before is not None and np.isfinite(v0) and abs(v0 - before) > 1e-4 * (1.0 + abs(v0)):
        # Not the objective the checkpoint was written under. The cache key is
        # meant to rule that out, so do not build on what it holds.
        print(f"[opt] WARNING: x0 scores {v0:.6g} now but {before:.6g} in the "
              f"checkpoint; the objective has changed, so the checkpoint is "
              f"discarded and the stage starts over.", flush=True)
        st["scores"], st["fits"] = {}, {}
        st["launches"] = 1
        st["seconds"] = {"triage": 0.0, "fits": 0.0}
        phase["base"] = 0.0
        prior = {"scores": 0, "fits": 0}
    st["scores"]["0"] = float(v0) if np.isfinite(v0) else None
    _save()
    if prior["scores"] and verbose:
        print(f"  [opt] resuming the multi-start stage (launch {st['launches']}): "
              f"{prior['scores']}/{n_cand} candidate(s) and {prior['fits']} fit(s) "
              f"are on record.", flush=True)

    # Where the rest is scored. "auto" times ONE warm candidate here -- x0's own
    # time is mostly cold start, which is what each worker would pay, not what
    # an evaluation costs -- and sends the batch to the pool only when that
    # clearly beats scoring it here (see Multistart.prefer_pool).
    decision = {"parallel": tri["parallel"], "used_pool": False}
    pooled, n_workers_used = False, 1
    t_eval = None                      # a WARM evaluation, once something has measured one
    todo = [i for i in range(1, n) if str(i) not in st["scores"]]
    if not todo:
        decision["skipped"] = "every candidate was scored in an earlier launch"
    else:
        use_pool = holder.builder is not None and tri["parallel"] is not False
        if use_pool and tri["parallel"] == "auto":
            from pyantigen.engine.Evaluator import default_worker_count
            from pyantigen.engine.Multistart import prefer_pool
            _stop(len(todo), "multi-start fast pass")
            t1 = _now()
            _score_here(todo[0])
            _save()
            t_eval = _now() - t1
            todo = todo[1:]
            w = default_worker_count(n_workers_hint)
            use_pool, est_serial, est_pool = prefer_pool(len(todo), t_x0, t_eval, w)
            decision.update({"t_x0_s": round(t_x0, 1), "t_eval_s": round(t_eval, 1),
                             "workers": w, "serial_estimate_s": round(est_serial, 1),
                             "pool_estimate_s": round(est_pool, 1)})
            if verbose:
                print(f"  [opt] fast pass: x0 {t_x0:.0f} s (cold), one candidate "
                      f"{t_eval:.1f} s warm; {len(todo)} more would take ~{est_serial:.0f} s "
                      f"here against ~{est_pool:.0f} s on {w} workers -> "
                      f"{'worker pool' if use_pool else 'serial'}.", flush=True)

        evaluator = holder.get() if (use_pool and todo) else None
        if evaluator is not None:
            try:
                w_pool = int(getattr(evaluator, "n_workers", 1) or 1)
                # Chunks, so that a kill costs one chunk rather than the batch:
                # the pool persists across them, so the start-up is paid once.
                chunk = max(2 * w_pool, 8)
                mode = {"retry_limits": (limits["max_attempts"], limits["max_depth"]),
                        "relax": tri["tolerance_factor"]}
                for k in range(0, len(todo), chunk):
                    part = todo[k:k + chunk]
                    _stop(len(todo) - k, "multi-start fast pass")
                    vals = evaluator.evaluate_batch(
                        [candidates[i] for i in part], label="multistart triage", eval_mode=mode)
                    for i, v in zip(part, vals):
                        v = _finite(float(v))
                        st["scores"][str(i)] = float(v) if np.isfinite(v) else None
                    _save()
                pooled, n_workers_used = True, w_pool
                decision["used_pool"] = True
            except DeadlineReached:
                raise
            except Exception as exc:
                # A broken pool must not cost the stage: score the rest here
                # instead, and leave the fits to do the same. What the pool did
                # score is already recorded.
                print(f"  [opt] the worker pool failed during the fast pass "
                      f"({type(exc).__name__}: {exc}); scoring the rest serially.",
                      flush=True)
                holder.drop()
        left = [i for i in todo if str(i) not in st["scores"]]
        for k, i in enumerate(left):
            _stop(len(left) - k, "multi-start fast pass")
            _score_here(i)
            _save()
    t_fast = _now() - t_fast0

    scores = np.full(n, np.inf)
    for key, v in st["scores"].items():
        scores[int(key)] = np.inf if v is None else float(v)

    # 3-5. Threshold, niche, reference set.
    rep = _triage(cand_lin, scores, keep_fraction=tri["keep_fraction"],
                  cluster_radius=tri["cluster_radius"], max_fits=n_fits)
    finite = scores[np.isfinite(scores)]
    if verbose:
        print(f"  [opt] triage ({t_fast:.0f} s, "
              + (f"{n_workers_used} workers" if pooled else "serial")
              + f"): {rep['n_feasible']}/{rep['n_candidates']} "
              f"feasible ({rep['n_pruned']} pruned: the model does not integrate); "
              f"kept the best {tri['keep_fraction']:.0%} = {rep['n_kept']}"
              + (f" (nll {scores[rep['kept']].min():.6g} .. {scores[rep['kept']].max():.6g}"
                 f", of {finite.min():.6g} .. {finite.max():.6g} overall)"
                 if rep['n_kept'] else "")
              + f"; {rep['n_clusters']} niche(s) within {tri['cluster_radius']:g} "
              f"decade(s) RMS; reference set x0 + {len(rep['starts']) - 1}"
              + (f" ({rep['n_duplicates_of_x0']} niche leader(s) duplicated x0)"
                 if rep['n_duplicates_of_x0'] else "") + ".", flush=True)
    if not np.isfinite(scores[0]) and verbose:
        print("  [opt] WARNING: x0 itself did not integrate under the limited "
              "fast pass. It is still fitted from; check the model there.")

    # Local fits from the reference set.
    _tick()
    phase.update(name="fits", base=float(st["seconds"].get("fits", 0.0)), t0=_now())
    _save()
    fit_idx = list(rep["starts"])
    fit_starts = [candidates[i] for i in fit_idx]
    penalty_ref = float(finite.max()) if len(finite) else None
    summary = {}

    def _on_fit(k, rec):
        idx = fit_idx[k]
        rec["candidate"] = int(idx)
        rec["triage_nll"] = float(scores[idx]) if np.isfinite(scores[idx]) else None
        st["fits"][str(idx)] = json_safe(rec)
        _save()

    # How the local fits take their gradient. A gradient method's cost is the
    # gradient: k + 1 evaluations an iteration, one after another unless they are
    # sent to the pool together (see Multistart.FDObjective). Whether that is
    # worth the pool is a different question from the fast pass's, because the
    # batch is only k + 1 wide and the iterations are sequential.
    from pyantigen.engine.Multistart import GRADIENT_METHODS, prefer_pool_gradient
    use_fd = (gradient is not None and gradient["scheme"] != "scipy" and analytic is None
              and str(ms_method).lower() in GRADIENT_METHODS)
    gdecision = {"scheme": ("analytic" if analytic is not None
                            else (gradient or {}).get("scheme", "scipy" if gradient is None else None)),
                 "step": (gradient or {}).get("step"), "used_pool": False}
    grad_batch, gradient_where = None, "serial"
    fits_left = [i for i in fit_idx if str(i) not in st["fits"]]
    if use_fd and fits_left:
        k_par = len(candidates[0])
        n_points = k_par * (2 if gradient["scheme"] == "central" else 1) + 1
        max_iter = int((ms_kw.get("options") or {}).get("maxiter") or 50)
        want = gradient["parallel"]
        gdecision.update({"parallel": want, "points_per_gradient": n_points,
                          "iteration_cap": max_iter})
        use_pool_g = holder is not None and holder.builder is not None and want is not False
        if use_pool_g and want == "auto":
            from pyantigen.engine.Evaluator import default_worker_count
            if t_eval is None:
                # Nothing has timed a warm evaluation yet (the fast pass was skipped
                # or ran on a pool): re-score x0, which is warm now.
                t1 = _now()
                with retry_limits(limits["max_attempts"], limits["max_depth"]):
                    try:
                        objective(candidates[0])
                    except Exception:
                        pass
                t_eval = _now() - t1
            w_g = holder.n_workers if holder.ev is not None else default_worker_count(n_workers_hint)
            use_pool_g, est_serial, est_pool = prefer_pool_gradient(
                max_iter * len(fits_left), n_points, t_x0, t_eval, w_g,
                pool_ready=holder.ev is not None)
            gdecision.update({"t_eval_s": round(t_eval, 1), "workers": w_g,
                              "serial_estimate_s": round(est_serial, 1),
                              "pool_estimate_s": round(est_pool, 1)})
            if verbose:
                print(f"  [opt] local fits: {n_points} evaluation(s) per gradient, up to "
                      f"{max_iter} iteration(s) x {len(fits_left)} fit(s), {t_eval:.1f} s an "
                      f"evaluation: ~{est_serial / 60:.0f} min one at a time against "
                      f"~{est_pool / 60:.0f} min on {w_g} workers -> "
                      f"{'worker pool' if use_pool_g else 'serial'}.", flush=True)
        if use_pool_g:
            ev_g = holder.get()
            if ev_g is not None:
                gradient_where = "pool"
                gdecision.update({"used_pool": True, "workers": holder.n_workers})
                g_mode = {"retry_limits": (limits["max_attempts"], limits["max_depth"])}
                g_state = {"ev": ev_g}

                def grad_batch(points):
                    ev = g_state["ev"]
                    if ev is not None:
                        try:
                            return ev.evaluate_batch(list(points), label="multistart gradient",
                                                     eval_mode=g_mode)
                        except Exception as exc:
                            print(f"  [opt] the worker pool failed during a gradient "
                                  f"({type(exc).__name__}: {exc}); taking the rest "
                                  f"serially.", flush=True)
                            g_state["ev"] = None
                            holder.drop()
                    out = []
                    for p in points:
                        try:
                            out.append(float(objective(p)))
                        except Exception:
                            out.append(float("inf"))
                    return out
        if verbose and not use_pool_g and gdecision.get("used_pool") is False and "workers" not in gdecision:
            print(f"  [opt] local fits: {n_points} evaluation(s) per gradient taken one at a "
                  f"time (step {gradient['step']:g}, {gradient['scheme']}).", flush=True)

    with retry_limits(limits["max_attempts"], limits["max_depth"]):
        res, records, best_i = _run_multistart(
            objective, fit_starts, ms_method, bounds, ms_kw, scales, screen=False,
            failure_dnll=limits["failure_dnll"], penalty_reference=penalty_ref,
            cluster_radius=tri["cluster_radius"], summary=summary, verbose=verbose,
            resume=[st["fits"].get(str(i)) for i in fit_idx], on_fit=_on_fit,
            stop_check=lambda n_left: _stop(n_left, "multi-start fits"),
            fd=(gradient if use_fd else None), grad_batch=grad_batch,
            gradient_where=gradient_where, analytic=analytic)
    _tick()

    for rec, idx in zip(records, fit_idx):
        rec["candidate"] = int(idx)
        rec["triage_nll"] = float(scores[idx]) if np.isfinite(scores[idx]) else None

    # Every candidate's score and what became of it, for a waterfall plot. The
    # fit_nll column is where each local fit ended (None for a fit that failed).
    from pyantigen.engine.Multistart import candidate_table
    table = candidate_table(cand_lin, scores, rep,
                            {int(r["candidate"]): r["fun"] for r in records})
    kept_scores = scores[rep["kept"]] if rep["kept"] else np.array([])

    report = {
        "mode": "triage",
        **{k: rep[k] for k in ("n_candidates", "n_pruned", "n_feasible", "n_kept",
                               "n_clusters", "n_duplicates_of_x0", "cutoff")},
        "keep_fraction": float(tri["keep_fraction"]),
        "cluster_radius": float(tri["cluster_radius"]),
        "tolerance_factor": float(tri["tolerance_factor"]),
        "triage_workers": n_workers_used if pooled else 1,
        "triage_decision": decision,
        # How the local fits took their gradient (scheme, step, and whether the
        # points went to the pool).
        "gradient": gdecision,
        "reference_set": [{"candidate": int(i),
                           "triage_nll": (float(scores[i]) if np.isfinite(scores[i]) else None)}
                          for i in fit_idx],
        # The worst score the ranked threshold let through: the line a waterfall
        # plot draws where "kept" ends.
        "kept_threshold_nll": float(kept_scores.max()) if len(kept_scores) else None,
        "candidates": table,
        # Summed over every launch that worked on this stage.
        "seconds": {"triage": round(st["seconds"]["triage"], 1),
                    "fits": round(st["seconds"]["fits"], 1)},
        "launches": int(st["launches"]),
        **summary,
    }
    if st["launches"] > 1:
        report["resumed"] = {
            "candidates_scored_in_earlier_launches": prior["scores"],
            "fits_finished_in_earlier_launches": prior["fits"],
        }

    # The best point the stage reached, in linear units, for the caller to keep.
    report["best_fun"] = float(res.fun) if res is not None else None
    report["best_x"] = _to_linear(res.x, scales).tolist() if res is not None else None

    # Plain JSON data from here on: this goes into the fit cache and the result
    # snapshot, which is written with allow_nan=False.
    report, records = json_safe(report), json_safe(records)

    if res is None:
        if verbose:
            print("[opt] every multi-start fit failed; the standard fit starts "
                  "from the spec's x0.")
        return None, records, report
    if verbose:
        print(f"[opt] multi-start stage best nll {float(res.fun):.6g} (fit "
              f"{best_i + 1} of {len(records)}); the standard fit starts there.")
    return np.asarray(res.x, dtype=float), records, report


def _any_log(scales):
    return any(s == "log10" for s in scales)


def _to_opt_space(x_lin, scales):
    """Linear parameter values -> optimizer space."""
    x_lin = np.atleast_1d(np.asarray(x_lin, dtype=float))
    out = np.array(x_lin, dtype=float, copy=True)
    for i, s in enumerate(scales):
        if s == "log10":
            if x_lin[i] <= 0:
                raise ValueError(
                    f"Parameter index {i} has value {x_lin[i]!r}, which cannot be "
                    f"fitted on a log10 scale. Use scale 'lin' for parameters "
                    f"that can reach zero or go negative."
                )
            out[i] = np.log10(x_lin[i])
    return out


def _to_linear(x_opt, scales):
    """Optimizer space -> linear parameter values."""
    x_opt = np.atleast_1d(np.asarray(x_opt, dtype=float))
    out = np.array(x_opt, dtype=float, copy=True)
    for i, s in enumerate(scales):
        if s == "log10":
            out[i] = 10.0 ** x_opt[i]
    return out


def _bounds_to_opt_space(bounds, scales):
    """Transform a scipy-style bounds list into optimizer space."""
    if bounds is None:
        return None
    out = []
    for i, b in enumerate(bounds):
        if b is None:
            out.append(None)
            continue
        lo, hi = b
        if scales[i] == "log10":
            if lo is not None and lo <= 0:
                raise ValueError(
                    f"Parameter index {i} has lower bound {lo!r}, which is invalid "
                    f"on a log10 scale. Raise the bound above zero or use 'lin'."
                )
            lo = None if lo is None else np.log10(lo)
            hi = None if hi is None else np.log10(hi)
        out.append((lo, hi))
    return out


def _transform_wald_to_linear(se_opt, ci_opt, x_opt, scales):
    """Convert Wald SEs and CIs from optimizer space to linear units.

    SEs use the delta method: for q = log10(p), dp/dq = p * ln(10), so
    se_p = se_q * p * ln(10).  CI endpoints are transformed directly (10**q),
    which is exact rather than a local approximation and keeps the interval
    positive and asymmetric as it should be on a log scale.
    """
    if not _any_log(scales):
        return se_opt, ci_opt

    x_lin = _to_linear(x_opt, scales)

    se_lin = None
    if se_opt is not None:
        se_lin = np.array(np.asarray(se_opt, dtype=float), copy=True)
        for i, s in enumerate(scales):
            if s == "log10" and np.isfinite(se_lin[i]):
                se_lin[i] = se_lin[i] * x_lin[i] * _LN10

    ci_lin = None
    if ci_opt is not None:
        ci_lin = []
        for i, (lo, hi) in enumerate(ci_opt):
            if scales[i] == "log10":
                lo = 10.0 ** lo if np.isfinite(lo) else lo
                hi = 10.0 ** hi if np.isfinite(hi) else hi
            ci_lin.append((float(lo), float(hi)))

    return se_lin, ci_lin


# ---------------------------------------------------------------------------
# Global optimization dispatcher (Enhancement 8)
# ---------------------------------------------------------------------------

_GLOBAL_METHODS = frozenset({
    "differential_evolution",
    "basin_hopping",
    "dual_annealing",
    "shgo",
})


def _prepare_optimizer_kwargs(method, optimizer_kwargs, fast, maxiter, tol):
    """Integrate fast, maxiter, and tol settings into optimizer_kwargs."""
    kwargs = dict(optimizer_kwargs or {})
    # Engine-level keys live in the same dict for author convenience but are not
    # scipy arguments, so strip them all in one place.
    for _engine_key in _ENGINE_ONLY_OPTIMIZER_KEYS:
        kwargs.pop(_engine_key, None)
    m = method.lower()
    
    if fast:
        maxi = maxiter if maxiter is not None else 50
        t = tol if tol is not None else 1e-2
    else:
        maxi = maxiter
        t = tol
        
    if m in _GLOBAL_METHODS:
        if "options" in kwargs:
            opts = kwargs.pop("options")
            for k, v in opts.items():
                if k not in kwargs:
                    kwargs[k] = v
        if t is not None:
            kwargs["tol"] = t
        if maxi is not None:
            if m == "basin_hopping":
                kwargs["niter"] = maxi
            else:
                kwargs["maxiter"] = maxi
    else:
        if t is not None:
            kwargs["tol"] = t
        if maxi is not None:
            opts = dict(kwargs.get("options", {}))
            opts["maxiter"] = maxi
            kwargs["options"] = opts
            
    return kwargs


SCHEDULE_BOUNDS_MODES = ("warn", "error", "clip", "ignore")


def _apply_schedule_bounds(active_replicates, models, param_names, x0_lin, bounds_lin, mode="warn"):
    """Check the fit's box against the InputSchedule of every simulation that has one.

    A schedule can only be integrated while its switches keep their order (see
    ``InputSchedule.validate``); a point outside that region is a failed evaluation, which a
    gradient method reads as a cliff. This tells the author, before the first evaluation, whether
    the bounds reach such points, and where.

    mode : "warn" (the default) prints what it found; "error" raises ``ScheduleError``; "clip" cuts the
        bounds of the parameters that move a switch time toward x0 until the box is feasible
        (``InputSchedule.shrink_box``) and returns the cut bounds; "ignore" does nothing. A starting
        point x0 that is itself infeasible raises in every mode but "ignore": no fit can start there.

    Only simulations whose solver settings carry a ``schedule`` are checked. The fitted names are
    taken as the schedule's parameters; a parameter a hook derives from them is not followed.
    """
    mode = str(mode or "warn").lower()
    if mode not in SCHEDULE_BOUNDS_MODES:
        raise ValueError(f"optimizer_kwargs['schedule_bounds'] must be one of {SCHEDULE_BOUNDS_MODES}")
    if mode == "ignore" or not bounds_lin:
        return bounds_lin
    from pyantigen.generate.input_schedule import ScheduleError
    new = [None if b is None else tuple(b) for b in bounds_lin]
    x0 = dict(zip(param_names, [float(v) for v in x0_lin]))
    for sim, rep in active_replicates.items():
        sched = rep["Solver_settings"](rep).get("schedule")
        if sched is None:
            continue
        r = models[sim]["r"]
        base = {p: float(r[p]) for p in sched.params}
        base.update({n: v for n, v in x0.items() if n in sched.params})
        box = {n: new[i] for i, n in enumerate(param_names)
               if n in sched.switch_parameters() and new[i] is not None}
        try:
            report = sched.check_box(box, params=base)
        except ScheduleError as exc:
            raise ScheduleError(f"{sim}: the starting point is outside the region the schedule can be "
                                f"integrated in: {exc}") from exc
        if report["feasible"]:
            continue
        shown = "; ".join(f"{ {k: round(v, 6) for k, v in pt.items()} }" for pt, _m in report["failures"])
        text = (f"{sim}: the bounds of {sorted(box)} reach parameter sets where the schedule's switches change "
                f"order, e.g. {shown}. Those evaluations fail. Tighten the bounds, or set "
                f"optimizer_kwargs['schedule_bounds']='clip'.")
        if mode == "error":
            raise ScheduleError(text)
        if mode == "clip":
            cut, alpha = sched.shrink_box(box, params=base)
            for n, b in cut.items():
                new[param_names.index(n)] = tuple(b)
            print(f"[opt] {sim}: the bounds of {sorted(box)} were cut to {alpha:.1%} of the way from x0 to "
                  f"stay where the schedule can be integrated: "
                  f"{ {n: tuple(round(v, 6) for v in cut[n]) for n in cut} }", flush=True)
        else:
            print(f"[opt] WARNING {text}", flush=True)
    return new


def _local_minimize(objective, x_start, method, bounds, opt_kw, analytic, scales):
    """``scipy.optimize.minimize``, taking the gradient from *analytic* when there is one.

    A gradient method with a provider gets ``Multistart.AnalyticObjective`` (value from the
    objective, gradient from the provider) and ``jac=True``; the result's ``nfev`` is the
    number of objective evaluations. Anything else is the plain scipy call it always was.
    """
    from scipy.optimize import minimize
    from pyantigen.engine.Multistart import GRADIENT_METHODS, AnalyticObjective
    if analytic is None or str(method).lower() not in GRADIENT_METHODS:
        return minimize(objective, x_start, method=method, bounds=bounds or None, **opt_kw)
    ao = AnalyticObjective(objective, analytic, bounds, scales)
    res = minimize(ao, x_start, jac=True, method=method, bounds=bounds or None, **opt_kw)
    res.nfev = ao.n_evals
    res.gradient = {"scheme": "analytic", "n_gradients": ao.n_calls, "n_fallback": ao.n_fallback,
                    "last_error": ao.last_error}
    if ao.n_fallback:
        print(f"  [opt] the analytic gradient failed {ao.n_fallback} time(s) and was replaced by "
              f"finite differences there (last: {ao.last_error}).", flush=True)
    return res


def _run_global_optimization(objective, x0, bounds, method, kwargs):
    """
    Dispatch to a scipy global optimizer and return a result compatible with
    scipy.optimize.OptimizeResult (has .x, .fun, .success, .message).

    Parameters
    ----------
    objective : callable(x) -> float
    x0        : initial parameter vector (used by basin_hopping / dual_annealing)
    bounds    : sequence of (lo, hi) pairs; required for DE / dual_annealing / shgo
    method    : one of _GLOBAL_METHODS
    kwargs    : extra keyword args forwarded to the chosen optimizer
    """
    kwargs = dict(kwargs or {})
    m = method.lower()

    if m == "differential_evolution":
        from scipy.optimize import differential_evolution
        if not bounds:
            raise ValueError("differential_evolution requires bounds")
        kwargs.setdefault("seed", 42)
        kwargs.setdefault("popsize", 15)
        kwargs.setdefault("tol", 1e-6)
        kwargs.setdefault("maxiter", 1000)
        kwargs.setdefault("workers", 1)
        return differential_evolution(objective, bounds=bounds, **kwargs)

    elif m == "basin_hopping":
        from scipy.optimize import basinhopping
        kwargs.setdefault("niter", 100)
        kwargs.setdefault("T", 1.0)
        kwargs.setdefault("stepsize", 0.5)
        minimizer_kw = kwargs.pop(
            "minimizer_kwargs",
            {"method": "L-BFGS-B", "bounds": bounds or None},
        )
        return basinhopping(objective, x0, minimizer_kwargs=minimizer_kw, **kwargs)

    elif m == "dual_annealing":
        from scipy.optimize import dual_annealing
        if not bounds:
            raise ValueError("dual_annealing requires bounds")
        kwargs.setdefault("maxiter", 1000)
        kwargs.setdefault("seed", 42)
        return dual_annealing(objective, bounds=bounds, x0=x0, **kwargs)

    elif m == "shgo":
        from scipy.optimize import shgo
        if not bounds:
            raise ValueError("shgo requires bounds")
        return shgo(objective, bounds=bounds, **kwargs)

    else:
        raise ValueError(f"Unknown global optimization method: {method!r}")


# ---------------------------------------------------------------------------
# Profile-likelihood helpers (module-level so fork/thread workers can call them)
# ---------------------------------------------------------------------------

_PROFILE_THRESHOLD = 1.9207  # chi2(df=1, p=0.95) / 2
from pyantigen.engine.Profile_record import STALL_PG as _STALL_PG   # noqa: E402  (projected gradient, nats, under which a gave-up point counts as stalled)


def _profile_nuisance_defaults(method, n_nuisance=None):
    """Convergence options appropriate to *method* and to the problem size.

    scipy rejects unknown option keys per method, so "ftol" cannot simply be
    handed to Nelder-Mead.  Gradient-free methods also need a larger iteration
    budget to reach comparable accuracy.

    The budget scales with the number of nuisance parameters, matching scipy's
    own per-method defaults.  A flat cap is the wrong shape: a profile point on
    a 20-parameter fit is a 19-dimensional minimization, and the ``maxiter=200``
    this used to return stopped Nelder-Mead while its simplex was still barely
    contracted -- roughly a tenth of scipy's own ``N*200``.  The recorded
    "minimum over the nuisance parameters" was then too high, which lifts dNLL,
    which drags the 1.9207 crossing inward.  A truncated nuisance optimization
    does not make a profile noisy; it makes every confidence interval too
    narrow, in the same direction, every time.

    The cost of the larger cap falls only where it was doing harm.  A point
    whose nuisance optimization was already converging stops on
    ``fatol``/``xatol`` long before the cap and is unaffected; only the points
    that were being cut off run longer.
    """
    m = (method or "").lower()
    try:
        n = max(1, int(n_nuisance))
    except (TypeError, ValueError):
        n = 1

    if m in ("l-bfgs-b", "tnc", "slsqp"):
        # ftol here is *relative*: at 1e-4 the search stops once a step improves
        # an NLL of order 100 by ~1e-2 nats, which is a substantial fraction of
        # the 1.9207 threshold.  1e-8 puts the stopping criterion well below
        # anything that can move a CI bound.
        return {"maxiter": 500, "ftol": 1e-8}
    if m == "nelder-mead":
        return {"maxiter": 200 * n, "maxfev": 200 * n,
                "fatol": 1e-4, "xatol": 1e-4}
    if m == "powell":
        return {"maxiter": 200 * n, "maxfev": 1000 * n,
                "ftol": 1e-8, "xtol": 1e-6}
    return {"maxiter": 100 * n}


def nuisance_convergence(res):
    """Convergence diagnostics from one nuisance minimization, as plain types.

    scipy reports a hit iteration or evaluation cap as ``success=False``, and
    that is the failure mode that matters here: a truncated minimization returns
    a nuisance minimum that is too high, so its profile point sits above the
    true profile and any CI read through it is too narrow.  Nothing downstream
    could previously tell such a point from a converged one -- both arrived as a
    finite number -- so the bias was invisible.

    Returned as plain ints/bools/strs because these travel to a worker process
    and then into a JSONL checkpoint record.
    """
    def _int(name):
        v = getattr(res, name, None)
        try:
            return int(v)
        except (TypeError, ValueError):
            return -1

    return {
        "converged": bool(getattr(res, "success", True)),
        "nit": _int("nit"),
        "nfev": _int("nfev"),
        "opt_message": str(getattr(res, "message", ""))[:200],
    }


def nuisance_option_budget(method, n_nuisance, optimizer_kwargs=None):
    """The iteration and evaluation caps one nuisance minimization may spend.

    Split out of :func:`_minimize_nuisance` because a point that is stopped on
    the clock and resumed in a later job has to spend the *same total* budget
    across all of its launches. Handing each launch a fresh allowance would
    mean a point resumed often could never exhaust its cap, and so could never
    terminate -- the run would resume it forever, each time from a slightly
    better place, with nothing to say when it should stop.
    """
    options = dict(_profile_nuisance_defaults(method, n_nuisance))
    options.update((optimizer_kwargs or {}).get("options") or {})
    return {k: int(options[k]) for k in ("maxiter", "maxfev") if k in options}


def nuisance_options(method, n_nuisance, optimizer_kwargs=None):
    """``(options, other_kwargs)`` exactly as :func:`_minimize_nuisance` merges them.

    The engine's own defaults for the method, overridden by the caller's
    ``options``, with the engine-only keys removed from what is left. Split out
    so the resumable Nelder-Mead path in the profile worker reads the same
    settings the scipy path does; the two must agree or a spec would mean
    different things depending on which one ran.
    """
    kwargs = dict(optimizer_kwargs or {})
    options = dict(_profile_nuisance_defaults(method, n_nuisance))
    options.update(kwargs.pop("options", {}) or {})
    for key in _ENGINE_ONLY_OPTIMIZER_KEYS:
        kwargs.pop(key, None)
    return options, kwargs


def _minimize_nuisance(fun, x0, args, method, bounds, optimizer_kwargs=None,
                       extra_options=None):
    """Minimize over the nuisance parameters with the caller's chosen method.

    Falls back to Nelder-Mead if *method* cannot handle the problem (for
    example a gradient method that scipy refuses for these bounds), so a
    profile run degrades rather than dying.

    *extra_options* is merged last and is how a resumed point carries its
    optimizer state back in: the remaining part of its iteration budget, and
    for Nelder-Mead the simplex it had reached when the clock stopped it. (The
    profile worker now runs Nelder-Mead through pyantigen.engine.Nelder_mead, which
    resumes from its own state; this remains the path for other methods and
    for callers that resume from a stored record.)
    """
    import scipy.optimize as opt

    n_nuisance = len(np.atleast_1d(x0))
    kwargs = dict(optimizer_kwargs or {})
    options = dict(_profile_nuisance_defaults(method, n_nuisance))
    options.update(kwargs.pop("options", {}) or {})
    options.update(extra_options or {})
    for key in _ENGINE_ONLY_OPTIMIZER_KEYS:
        kwargs.pop(key, None)

    try:
        return opt.minimize(fun, x0, args=args, method=method,
                            bounds=bounds, options=options, **kwargs)
    except (ValueError, TypeError) as exc:
        print(f"    [profile] method {method!r} failed ({exc}); "
              f"retrying with Nelder-Mead.", flush=True)
        fallback = dict(_profile_nuisance_defaults("Nelder-Mead", n_nuisance))
        # The simplex belongs to the method that produced it; carrying it into
        # a different one would be meaningless, and scipy would reject it.
        fallback.update({k: v for k, v in (extra_options or {}).items()
                         if k != "initial_simplex"})
        return opt.minimize(
            fun, x0, args=args, method="Nelder-Mead", bounds=bounds,
            options=fallback,
        )


def _restore_calibration(objective, resume, scales):
    """Score against the same noise floors the run that wrote *resume* used.

    The objective is not a pure function of the parameters across processes:
    pyantigen.engine.Noise_floor calibrates each floored observable on the first call it
    sees and freezes it. A resumed fit whose first evaluation is the best point
    on record would calibrate there, and every value it computed from then on
    would differ from the saved simplex or population energies it is compared
    against -- measured on aggregation_silk, the same vector scored 2,319 in the
    first launch and -59.4 in the resumed one. The fit cache therefore records the
    point the floors were first calibrated at; evaluating it once, on a cleared
    cache and before anything else, reproduces the calibration exactly (the
    model is deterministic). A record without one (older, or a spec with no
    floors) leaves the behaviour as it was.
    """
    cal = None if resume is None else resume.get("cal_x_lin")
    if cal is None:
        return False
    _clear_noise_floor_cache()
    print("[opt] restoring the noise-floor calibration of the run that wrote "
          "this checkpoint (one evaluation at its first point), so saved "
          "values and new ones are scores of the same function.", flush=True)
    objective(_to_opt_space(np.asarray(cal, dtype=float), scales))
    return True


def _run_fit_nelder_mead(objective, x_start, bounds, opt_kw, scales, fit_cache,
                         resume, budget):
    """The main fit as one resumable Nelder-Mead run.

    The fit that anchors the whole run is a serial optimization that can take
    hours, and on a preemptible partition the process is stopped without notice.
    :mod:`pyantigen.engine.Nelder_mead` is scipy's optimizer with its state in a dict that
    can be written down at any evaluation, so this simply runs it and lets the
    fit cache keep that dict current: a kill costs the evaluation in flight, a
    restart repeats nothing, and the answer is the one an uninterrupted scipy
    run would have given (``tests/test_nelder_mead.py`` checks that call for
    call).

    Nothing here predicts anything. The clock is consulted in one place, as a
    plain "stop now" checked between evaluations, and only when the run has a
    stop time at all (``--wall-time``, or a partition that runs to its limit).
    Stopping saves the state and raises
    :class:`~pyantigen.engine.Deadline.DeadlineReached`; being killed instead is the same
    thing minus a few seconds.

    *resume* is what ``FitCache.load_partial`` returned, or None. Its
    ``nm_state`` is the exact resume; failing that a saved simplex restarts the
    search from that shape (n+1 evaluations to re-measure it, the price of a
    record written before states were saved); failing that the fit starts from
    *x_start*, which the caller has already set to the best point on record.

    Raises DeadlineReached when the stop time arrives before the fit converges.
    There is nothing for the caller to hand the rest of the pipeline in that
    case -- no finished optimum to simulate, profile or plot from -- so it is
    expected to stop the run rather than press on.
    """
    from pyantigen.engine.Deadline import DeadlineReached
    from pyantigen.engine.Fit_cache import NM_STATE_SAVE_INTERVAL_S
    from pyantigen.engine.Nelder_mead import (
        STATUS_STOPPED, best_of, bounds_arrays, minimize_nelder_mead,
        new_state, state_to_json,
    )

    n = len(np.atleast_1d(x_start))
    _restore_calibration(objective, resume, scales)
    cal_lin = (resume.get("cal_x_lin") if resume is not None else None)
    if cal_lin is None:
        cal_lin = _to_linear(np.asarray(x_start, dtype=float), scales)
    state = None
    if resume is not None:
        state = resume.get("nm_state")
        if state is None and resume.get("nm_simplex") is not None:
            lb, ub = bounds_arrays(bounds, n)
            state = new_state(
                x_start, lb, ub, initial_simplex=resume["nm_simplex"],
                nfev=int(resume.get("nfev_total") or 0),
                nit=max(1, int(resume.get("nit_total") or 0)))

    def save(st, force=False):
        x_best, f_best = best_of(st)
        if x_best is None:
            return False                # nothing evaluated yet; nothing to keep
        return fit_cache.save_partial(
            _to_linear(x_best, scales), f_best, n_evals=st["nfev"],
            nm_state=state_to_json(st), force=force,
            interval=NM_STATE_SAVE_INTERVAL_S, cal_x_lin=cal_lin)

    stop_at = budget.work_deadline() if budget is not None else None
    should_stop = (None if stop_at is None
                   else (lambda: time.time() >= stop_at))

    res, state = minimize_nelder_mead(
        objective, x_start, bounds=bounds or None,
        options=opt_kw.get("options"), tol=opt_kw.get("tol"), state=state,
        on_step=save, should_stop=should_stop)

    if res.status == STATUS_STOPPED:
        save(state, force=True)
        print(f"[opt] stopping: the run's stop time arrived mid-fit, after "
              f"{state['nfev']} evaluation(s). This is the expected way a run "
              f"with a --wall-time ends, not a failure -- the state is saved, "
              f"and relaunching continues the same search rather than starting "
              f"over.")
        raise DeadlineReached(0, label="fit")
    return res


# Options for the differential-evolution fit. Deliberately closed: scipy's option
# names mostly mean something else to the search in pyantigen.engine.Differential_evolution
# (``polish`` is a bool here too but selects a Nelder-Mead polish, ``strategy`` and
# ``atol`` do not exist), and an option that is accepted and silently ignored is
# worse than one that is refused.
_DE_DEFAULTS = {
    # Members per parameter (the population is popsize * n). 10 is a third
    # smaller than scipy's 15: a generation is one pool batch, and on a 40-core
    # node 160 members is four waves.
    "popsize": 10,
    "maxiter": 300,
    "mutation": (0.5, 1.0),
    "recombination": 0.7,
    # Fixed by default so a search is reproducible; change it for a second,
    # independent search.
    "seed": 42,
    "stall_gens": 25,
    "stall_tol": 1e-2,
    "xtol": 1e-3,
    # Draw the initial population within this many optimizer units (decades, for a
    # log10 parameter) of the starting point rather than over the whole box.
    "init_radius": None,
    # One capped attempt per simulation, in nothing but the search. Measured on
    # aggregation_silk: healthy simulations need 1,500-2,200 CVODE steps, so
    # 10,000 leaves 4.5x headroom. See pyantigen.engine.Simulate "Search mode". None turns
    # it off (and brings back the retry ladder, and the eight-minute evaluations).
    "search_max_steps": 10000,
    # Polish the search's best point with Nelder-Mead in normal solver mode. The
    # search finds a basin; the profile needs the tolerance only a local method
    # gives it.
    "polish": True,
    "polish_options": {"maxiter": 1500},
}


def _de_options(opt_kw):
    """The differential-evolution options in *opt_kw*, defaults filled in."""
    given = dict(opt_kw or {})
    given.pop("tol", None)      # scipy's tolerance: nothing here means that
    unknown = sorted(set(given) - set(_DE_DEFAULTS))
    if unknown:
        raise ValueError(
            f"unsupported differential_evolution option(s) {unknown}. This "
            f"search takes {sorted(_DE_DEFAULTS)}; scipy's own options (strategy, "
            f"atol, workers, updating, ...) are not implemented and are refused "
            f"rather than silently ignored.")
    merged = dict(_DE_DEFAULTS)
    merged.update(given)
    return merged


def _run_fit_differential_evolution(objective, x0, bounds, opt_kw, scales,
                                    fit_cache, resume, budget, build_pool):
    """The main fit as a global search followed by a local polish.

    The search (:mod:`pyantigen.engine.Differential_evolution`) evaluates a generation at a
    time on the worker pool, in solver *search mode* so that a parameter vector
    the integrator cannot solve costs one capped attempt instead of the retry
    ladder that made an earlier attempt at this never finish. Its complete state
    is written to the fit cache after every generation, so a kill costs at most
    the generation in flight. Nelder-Mead then polishes the best point in normal
    mode -- which is where the answer is verified with the full solver, and where
    the tolerance the profile needs comes from.

    *resume* is what ``FitCache.load_partial`` returned, or None. A ``nm_state`` in
    it means the search finished and the polish is what to continue; a
    ``de_state`` continues the search; failing both, a fresh population is seeded
    with *x0* (which the caller has set to the best point on record).

    *build_pool(search_max_steps)* returns a ParallelEvaluator whose workers are in
    search mode, or None (one worker, or the pool could not start), in which case
    generations are evaluated serially in this process.

    Raises DeadlineReached when the stop time arrives first, with the state saved.
    """
    import pyantigen.engine.Simulate as _sim
    from pyantigen.engine.Deadline import DeadlineReached
    from pyantigen.engine.Differential_evolution import (
        STATUS_STOPPED, best_of, differential_evolution, new_state,
        state_to_json,
    )

    o = _de_options(opt_kw)
    n = len(np.atleast_1d(x0))
    cap = o["search_max_steps"]
    failure = 1e10
    # Before ANY evaluation: put this process's noise floors where the run that
    # wrote the checkpoint had them (see _restore_calibration). A fresh run
    # calibrates at its own start, which is recorded so a later resume can.
    # (A resume straight into the polish is restored by the Nelder-Mead driver,
    # which the polish calls with the same record.)
    polishing = resume is not None and resume.get("nm_state") is not None
    if not polishing:
        _restore_calibration(objective, resume, scales)
    cal_lin = (resume.get("cal_x_lin") if resume is not None else None)
    if cal_lin is None:
        cal_lin = _to_linear(np.asarray(x0, dtype=float), scales)
    t_start = time.time()
    stop_at = budget.work_deadline() if budget is not None else None
    should_stop = (None if stop_at is None
                   else (lambda: time.time() >= stop_at))

    state = None if resume is None else resume.get("de_state")
    m_expected = max(5, int(o["popsize"]) * n)
    if state is not None and len(state["pop"]) != m_expected:
        print(f"[de] the saved search has {len(state['pop'])} members but "
              f"popsize={o['popsize']} asks for {m_expected}; starting the "
              f"search afresh.")
        state = None
    fresh = state is None

    res = None
    if not polishing:
        # The starting point, evaluated here in normal mode: it is the number the
        # search has to beat, and evaluating it in this process is also what
        # calibrates the noise floors the pool's workers are then seeded with.
        f0 = objective(np.asarray(x0, dtype=float))
        print(f"[de] starting point: NLL {f0:.6g}. Population {m_expected} "
              f"({o['popsize']} x {n} parameters), up to {o['maxiter']} "
              f"generation(s); search-mode step cap "
              f"{cap if cap is not None else 'off'}.", flush=True)

        pool = build_pool(cap)
        pool_ref = {"pool": pool}

        def batch_fn(X):
            xs = [np.asarray(x, dtype=float) for x in X]
            ev = pool_ref["pool"]
            if ev is not None:
                try:
                    return np.asarray(ev.evaluate_batch(xs, label="de"),
                                      dtype=float)
                except Exception as exc:
                    print(f"[de] pool batch failed ({type(exc).__name__}: "
                          f"{exc}); evaluating serially from here on.",
                          flush=True)
                    try:
                        ev.shutdown()
                    except Exception:
                        pass
                    pool_ref["pool"] = None
            with _sim.search_mode(cap):
                return np.array([objective(x) for x in xs], dtype=float)

        if state is None:
            state = new_state(bounds, popsize=o["popsize"], x0=x0,
                              seed=o["seed"], init_radius=o["init_radius"])
        else:
            print(f"[de] resuming the search at generation {state['gen']} "
                  f"({state['nfev']} evaluation(s) so far); nothing already "
                  f"evaluated is evaluated again.", flush=True)

        def save():
            x_best, f_best = best_of(state)
            if fit_cache is None or x_best is None:
                return
            fit_cache.save_partial(
                _to_linear(x_best, scales), f_best, n_evals=state["nfev"],
                de_state=state_to_json(state), force=True, cal_x_lin=cal_lin)

        def on_init_chunk(st):
            done = int(np.sum(np.isfinite(st["energies"])))
            print(f"[de] initial population: {done}/{len(st['pop'])} evaluated",
                  flush=True)
            save()

        def on_generation(st, info):
            if info["gen"] == 0 and fresh and st["energies"][0] >= failure:
                raise ValueError(
                    f"search_max_steps={cap} is too small for this model: the "
                    f"starting point itself failed under it. Raise it (or set it "
                    f"to None). A healthy simulation on aggregation_silk needs "
                    f"1,500-2,200 CVODE steps; measure yours before trusting a "
                    f"cap.")
            print(f"[de] gen {info['gen']:4d}  best {info['best']:.6g}  "
                  f"median(feasible) {info['median_feasible']:.4g}  feasible "
                  f"{info['n_feasible']}/{len(st['pop'])}  failed this gen "
                  f"{info['n_failed']}  improved {info['n_improved']}  "
                  f"range med/max {info['spread_median']:.3g}/"
                  f"{info['spread']:.3g}  nfev {info['nfev']}  "
                  f"{(time.time() - t_start) / 60.0:.1f} min", flush=True)
            save()

        n_workers = getattr(pool, "n_workers", None) or 4
        try:
            res = differential_evolution(
                batch_fn, state, maxiter=o["maxiter"], mutation=o["mutation"],
                recombination=o["recombination"], stall_gens=o["stall_gens"],
                stall_tol=o["stall_tol"], xtol=o["xtol"], failure_value=failure,
                init_chunk=2 * int(n_workers), on_generation=on_generation,
                on_init_chunk=on_init_chunk, should_stop=should_stop)
        finally:
            ev = pool_ref["pool"]
            if ev is not None:
                try:
                    ev.shutdown()
                except Exception:
                    pass

        if res.status == STATUS_STOPPED:
            save()
            print(f"[de] stopping: the run's stop time arrived at generation "
                  f"{state['gen']}. The search state is saved; relaunching "
                  f"continues the same search.")
            raise DeadlineReached(0, label="fit")

        x_best, f_best = best_of(state)
        print(f"[de] search finished: {res.message} Best NLL {f_best:.6g} (start "
              f"{f0:.6g}) after {state['gen']} generation(s), {state['nfev']} "
              f"evaluation(s), {(time.time() - t_start) / 60.0:.1f} min.",
              flush=True)
        x0 = x_best
        if fit_cache is not None:
            fit_cache.save_partial(_to_linear(x_best, scales), f_best,
                                   n_evals=state["nfev"],
                                   de_state=state_to_json(state), force=True,
                                   cal_x_lin=cal_lin)

    if not o["polish"]:
        return res

    print("[de] polishing with Nelder-Mead in normal solver mode.", flush=True)
    polished = _run_fit_nelder_mead(
        objective, x0, bounds, {"options": dict(o["polish_options"])}, scales,
        fit_cache, resume if polishing else None, budget)
    if res is not None:
        polished.de_nfev = res.nfev
        polished.de_generations = res.nit
        polished.de_message = res.message
    return polished


def _enable_preequil_cache(models, active_replicates, param_names, x0_lin,
                           bounds_lin, enabled=True, verbose=True,
                           model_text=None, paths=None, events_by_sim=None):
    """Attach a pre-dose cache to each active model, if it is safe to do so.

    The saving is real -- on the twelve-arm microglia group the pre-dose block is
    about 28% of every objective evaluation, and it is identical every time --
    but it is only sound while no fitted parameter can act before the first dose.
    That is checked here rather than assumed, on one representative arm, and a
    failure disables the cache everywhere instead of quietly returning a stale
    state. Runs then continue exactly as they did before, only slower.

    Returns True if the cache was enabled.
    """
    if not enabled or not active_replicates:
        return False

    from pyantigen.engine.Preequil_cache import PreequilCache, split_preequil_block, verify_invariance

    # Check on an arm that actually has a cacheable block; if none does, there
    # is nothing to enable and nothing to warn about.
    probe_name = None
    for name, rep in active_replicates.items():
        try:
            block, _rest = split_preequil_block(rep["Solver_settings"](rep))
        except Exception:
            continue
        if block is not None and name in models:
            probe_name = name
            break
    if probe_name is None:
        return False

    try:
        # PROBE ON A THROWAWAY MODEL, never on models[probe_name]["r"].
        #
        # verify_invariance integrates the pre-dose block twice, at two
        # different parameter vectors, and leaves the instance holding the
        # second vector, the state that 8 years of integration produced, and
        # whatever tolerances safe_simulate's retry ladder settled on. The
        # objective then integrates that same instance. So the arm that
        # happened to be probed was not equivalent to the arm that was not.
        #
        # Measured: two consecutive identical runs of cook_gsi_ki --no-fit
        # returned 159.545 and 169.73, and the only difference between them was
        # whether the probe picked COOK_GSI_60 or COOK_GSI_240 -- dict order is
        # not guaranteed to be stable across processes. The same mechanism
        # produced 212.63 / 216.13 / 212.02 for one parameter value earlier the
        # same day. A fit whose objective changes by 6% depending on which arm
        # a startup check touched is not reproducible, and no diagnostic built
        # on it means anything.
        probe_r = models[probe_name]["r"]
        if model_text is not None and paths is not None:
            try:
                text = model_text
                if events_by_sim and events_by_sim.get(probe_name):
                    text = model_text + "\n" + events_by_sim[probe_name]
                probe_r = TelluriumGen(text, paths,
                                       {"Verbose": False, "save_SBML?": False})
            except Exception as exc:
                print(f"[preequil] could not build a throwaway model for the "
                      f"invariance check ({exc}); cache left disabled rather "
                      f"than probing the live one.")
                return False
        else:
            print("[preequil] no model_text/paths supplied for a throwaway "
                  "probe; cache left disabled rather than probing the live "
                  "model.")
            return False
        ok, _report = verify_invariance(
            probe_r, active_replicates[probe_name], param_names,
            x0_lin, bounds_lin, verbose=verbose,
        )
    except Exception as exc:
        print(f"[preequil] invariance check failed to run ({exc}); "
              f"cache left disabled.")
        return False

    if not ok:
        return False

    n = 0
    for name in active_replicates:
        m = models.get(name)
        if m is None:
            continue
        m["preequil_cache"] = PreequilCache(enabled=True)
        n += 1
    if verbose:
        print(f"[preequil] cache enabled for {n} arm(s); the pre-dose segment "
              f"is integrated once per arm and restored thereafter.")
    return True


def _try_build_evaluator(model_text, paths, models, active_replicates, param_names,
                         scales, optimization_spec, fixed_sigmas, events_dynamic,
                         n_workers, preequil_cache=False, search_max_steps=None):
    """Build a ParallelEvaluator, or return None with the reason printed.

    Every failure mode here is recoverable by running serially, so this never
    raises -- a diagnostics run that cannot parallelize should still produce
    numbers, just more slowly.
    """
    try:
        from pyantigen.engine.Evaluator import (
            build_eval_spec, check_spec_serializable, ParallelEvaluator,
            default_worker_count,
        )
    except Exception as exc:
        print(f"[pool] Evaluator unavailable ({exc}); evaluating serially.")
        return None

    n = default_worker_count(n_workers)
    if n <= 1:
        print("[pool] one worker requested; evaluating serially.")
        return None

    try:
        spec = build_eval_spec(
            model_text=model_text,
            paths=paths,
            events={name: models[name].get("events", "") for name in active_replicates},
            replicates=active_replicates,
            param_names=param_names,
            scales=scales,
            groups=optimization_spec.groups,
            group_normalization=optimization_spec.group_normalization,
            fixed_sigmas=fixed_sigmas,
            events_dynamic=events_dynamic,
            preequil_cache=preequil_cache,
            search_max_steps=search_max_steps,
        )
    except Exception as exc:
        print(f"[pool] could not build an eval spec ({exc}); evaluating serially.")
        return None

    ok, _size, _msg = check_spec_serializable(spec)
    if not ok:
        return None

    try:
        return ParallelEvaluator(spec, n_workers=n).start()
    except Exception as exc:
        print(f"[pool] failed to start workers ({exc}); evaluating serially.")
        return None


def _slice_grid(param_idx, res_x, param_names, n_points, range_factor, scales):
    """Parameter values to sample for one slice, in optimizer space.

    The optimum is always one of the sampled points, so the returned grid holds
    ``n_points`` or ``n_points + 1`` values. An even *n_points* spread
    symmetrically about the optimum straddles it without ever landing on it,
    which is why every slice curve stepped across the optimum instead of through
    it -- and the optimum is the one point on the curve whose height is known in
    advance, so its absence is what a reader notices first.

    It is evaluated like any other point rather than spliced in at 0.0, for the
    same reason the profile stopped splicing: a hardcoded zero would hide an
    evaluator that disagrees with the fit at the optimum, and would give a
    genuinely flat slice a non-zero range it did not earn.
    """
    is_log = scales[param_idx] == "log10"
    p_val = res_x[param_idx]
    if is_log:
        offset = np.log10(range_factor)
        grid = np.linspace(p_val - offset, p_val + offset, n_points)
    else:
        grid = np.linspace(p_val / range_factor, p_val * range_factor, n_points)
    if not np.any(np.isclose(grid, p_val, rtol=1e-12, atol=0.0)):
        grid = np.sort(np.append(grid, p_val))
    return grid, is_log


def _run_likelihood_slice_all(
    nll_batch, res_x, nll_at_optimum, param_names,
    n_points=20, range_factor=2.0, scales=None
):
    """Every parameter's slice as a single batch.

    A slice has no dependencies between points, so all k x n_points evaluations
    can go out at once -- this is the cheapest possible use of the pool and the
    reason slice analysis was worth parallelizing first.
    Returns {param_name: (param_vals_linear, dnll)}.
    """
    scales = scales if scales is not None else ["lin"] * len(param_names)
    grids, is_logs, xs = [], [], []
    for i in range(len(param_names)):
        grid, is_log = _slice_grid(i, res_x, param_names, n_points, range_factor, scales)
        grids.append(grid)
        is_logs.append(is_log)
        mask = np.arange(len(res_x)) == i
        xs.extend(np.where(mask, v, res_x) for v in grid)

    # Grid lengths vary by one depending on whether the optimum had to be added,
    # so the chunks below are cut by each grid's own length rather than by
    # n_points.
    print(f"\n[slice] {len(param_names)} parameter(s) x ~{n_points} points "
          f"= {len(xs)} evaluations, submitted as one batch")
    vals = nll_batch(xs, label="slice")

    out = {}
    pos = 0
    for i, name in enumerate(param_names):
        chunk = np.asarray(vals[pos:pos + len(grids[i])], dtype=float)
        pos += len(grids[i])
        grid = 10.0 ** grids[i] if is_logs[i] else grids[i]
        out[name] = (grid, chunk - nll_at_optimum)
    return out


def _run_likelihood_slice_single(
    param_idx, nll_func, res_x, nll_at_optimum, param_names,
    n_points=20, range_factor=2.0, scales=None, nll_batch=None
):
    """Likelihood slice for one parameter: vary it, hold the others fixed.

    No nuisance re-optimization, so this is a cross-section rather than a
    profile -- cheap, and a useful sanity check that the NLL responds to the
    parameter at all.  Returns parameter values in linear units.
    """
    scales = scales if scales is not None else ["lin"] * len(param_names)
    pname = param_names[param_idx]
    param_vals, is_log = _slice_grid(
        param_idx, res_x, param_names, n_points, range_factor, scales
    )
    idx_mask = np.arange(len(res_x)) == param_idx
    xs = [np.where(idx_mask, v, res_x) for v in param_vals]
    n_grid = len(param_vals)

    if nll_batch is not None:
        print(f"\n[slice] {pname}  ({n_grid} points, x{range_factor} range)")
        nll_vals = nll_batch(xs, label=f"slice:{pname}")
    else:
        width = len(str(n_grid))
        print(f"\n[slice] {pname}  ({n_grid} points, x{range_factor} range)")
        nll_vals = []
        for i, (val, x) in enumerate(zip(param_vals, xs)):
            nll = nll_func(x)
            shown = 10.0 ** val if is_log else val
            print(f"  [{i+1:{width}d}/{n_grid}]  {pname}={shown:.4g}  nll={nll:.6g}")
            nll_vals.append(nll)

    if is_log:
        param_vals = 10.0 ** param_vals

    return param_vals, np.array(nll_vals, dtype=float) - nll_at_optimum


def _make_nuisance_objective(nll_func, param_idx, n_params):
    """Build f(x_nuisance, fixed_val) -> NLL with parameter *param_idx* pinned."""
    def nuisance_objective(x_nuisance, fixed_val):
        x_full = np.empty(n_params)
        idx = 0
        for i in range(n_params):
            if i == param_idx:
                x_full[i] = fixed_val
            else:
                x_full[i] = x_nuisance[idx]
                idx += 1
        return nll_func(x_full)
    return nuisance_objective

def _run_pypesto_profile_single(
    param_idx, nll_func, bounds, res_x, nll_at_optimum, param_names,
    n_points=20, range_factor=2.0, fallback_func=None, wald_se_val=None,
    method="L-BFGS-B", optimizer_kwargs=None, scales=None
):
    """Run an adaptive true profile likelihood for one parameter.

    Works in whatever space *nll_func* expects (opt space, which may be log10)
    but returns parameter values in **linear** units so callers can plot and
    interpolate CIs consistently.  The nuisance re-optimization uses *method*,
    defaulting to the spec's own optimizer rather than a hardcoded L-BFGS-B.
    """
    pname = param_names[param_idx]
    p_opt = res_x[param_idx]
    scales = scales if scales is not None else ["lin"] * len(param_names)
    is_log = scales[param_idx] == "log10"

    if bounds is not None and bounds[param_idx] is not None:
        lb_bound, ub_bound = bounds[param_idx]
        lb_bound = -np.inf if lb_bound is None else lb_bound
        ub_bound = np.inf if ub_bound is None else ub_bound
    else:
        lb_bound = -np.inf
        ub_bound = np.inf

    # range_factor is multiplicative in linear space, which is an additive
    # offset of log10(range_factor) once the parameter is fitted in log space.
    if is_log:
        offset = np.log10(range_factor)
        lb_target, ub_target = p_opt - offset, p_opt + offset
    else:
        lb_target = min(p_opt / range_factor, p_opt * range_factor)
        ub_target = max(p_opt / range_factor, p_opt * range_factor)

    lb = max(lb_target, lb_bound)
    ub = min(ub_target, ub_bound)

    def _lin(v):
        return 10.0 ** v if is_log else v

    print(f"\n[true profile] {pname}  (adaptive stepping between {_lin(lb):.4g} and "
          f"{_lin(ub):.4g}, re-optimizing nuisance params with {method})", flush=True)

    nuisance_objective = _make_nuisance_objective(nll_func, param_idx, len(param_names))

    if bounds is not None:
        nuisance_bounds = bounds[:param_idx] + bounds[param_idx+1:]
    else:
        nuisance_bounds = None

    def walk_profile(direction_sign, bound):
        if (direction_sign == 1 and bound <= p_opt) or (direction_sign == -1 and bound >= p_opt):
            return [], []
            
        evaluated = [(p_opt, 0.0, np.delete(res_x, param_idx))]
        
        def evaluate_pt(x_target, x_nuisance_guess):
            tag = 'left ' if direction_sign == -1 else 'right'
            if len(x_nuisance_guess) == 0:
                # No nuisance parameters to re-optimize (single-parameter fit):
                # the profile value at x_target is just the objective itself.
                # scipy.optimize.minimize errors on a length-0 x0, so skip it.
                nll_rel = nuisance_objective(x_nuisance_guess, x_target) - nll_at_optimum
                print(f"  [{tag}]  {pname}={_lin(x_target):.4g}  dNLL={nll_rel:.6g}", flush=True)
                return nll_rel, x_nuisance_guess
            res = _minimize_nuisance(
                nuisance_objective, x_nuisance_guess, (x_target,),
                method, nuisance_bounds, optimizer_kwargs,
            )
            nll_rel = res.fun - nll_at_optimum
            # A capped nuisance minimization overstates the profile here exactly
            # as it does in the parallel grid, so mark it rather than printing a
            # number that looks like every other one.
            flag = "" if getattr(res, "success", True) else "  [CAPPED]"
            print(f"  [{tag}]  {pname}={_lin(x_target):.4g}  dNLL={nll_rel:.6g}{flag}",
                  flush=True)
            return nll_rel, res.x
            
        coarse_steps = max(3, n_points // 4)
        coarse_xs = np.linspace(p_opt, bound, coarse_steps + 1)[1:]
        
        crossed = False
        for x_target in coarse_xs:
            last_x, last_nll, last_nuisance = evaluated[-1]
            nll_rel, x_nuisance = evaluate_pt(x_target, last_nuisance)
            evaluated.append((x_target, nll_rel, x_nuisance))
            
            if nll_rel > _PROFILE_THRESHOLD:
                crossed = True
                print(f"  Reached 95% CI threshold. Bracketing first crossing...", flush=True)
                break
                
        if crossed:
            x_in, nll_in, nuisance_in = evaluated[-2]
            x_out, nll_out, nuisance_out = evaluated[-1]
            
            for _ in range(3):
                x_mid = (x_in + x_out) / 2.0
                nll_mid, nuisance_mid = evaluate_pt(x_mid, nuisance_in)
                evaluated.append((x_mid, nll_mid, nuisance_mid))
                
                if nll_mid > _PROFILE_THRESHOLD:
                    x_out, nll_out, nuisance_out = x_mid, nll_mid, nuisance_mid
                else:
                    x_in, nll_in, nuisance_in = x_mid, nll_mid, nuisance_mid
                    
            range_end = x_out
        else:
            range_end = bound
            
        budget = max(10, n_points // 2)
        
        while len(evaluated) - 1 < budget:
            if direction_sign == 1:
                valid_pts = sorted([p for p in evaluated if p_opt <= p[0] <= range_end + 1e-12], key=lambda p: p[0])
            else:
                valid_pts = sorted([p for p in evaluated if p_opt >= p[0] >= range_end - 1e-12], key=lambda p: -p[0])
                
            max_score = -1
            best_i = -1
            
            range_width = abs(range_end - p_opt)
            if range_width < 1e-12:
                break
                
            for i in range(len(valid_pts) - 1):
                gap_x = abs(valid_pts[i][0] - valid_pts[i+1][0])
                gap_nll = abs(valid_pts[i][1] - valid_pts[i+1][1])
                
                score = gap_x / range_width
                if gap_nll > 0.5:
                    score += min(gap_nll, 5.0) / _PROFILE_THRESHOLD
                    
                if score > max_score and gap_x > 1e-8:
                    max_score = score
                    best_i = i
                    
            if best_i == -1:
                break
                
            x_left, nll_left, nuisance_left = valid_pts[best_i]
            x_right, nll_right, nuisance_right = valid_pts[best_i+1]
            
            x_mid = (x_left + x_right) / 2.0
            nll_mid, nuisance_mid = evaluate_pt(x_mid, nuisance_left)
            evaluated.append((x_mid, nll_mid, nuisance_mid))
            
        if direction_sign == 1:
            final_pts = sorted([p for p in evaluated if p[0] > p_opt + 1e-12], key=lambda p: p[0])
        else:
            final_pts = sorted([p for p in evaluated if p[0] < p_opt - 1e-12], key=lambda p: -p[0])
            
        vals = [p[0] for p in final_pts]
        nlls = [p[1] for p in final_pts]
        
        return vals, nlls

    left_vals, left_nlls = walk_profile(-1, lb)
    right_vals, right_nlls = walk_profile(1, ub)

    all_vals = np.array(left_vals[::-1] + [p_opt] + right_vals)
    all_nlls = np.array(left_nlls[::-1] + [0.0] + right_nlls)

    # Re-anchor on the profile's own minimum, matching the parallel grid. The
    # 0.0 above is dNLL at res_x by definition; it is the *reference* that can
    # be wrong. With one shared objective a negative minimum means the fit did
    # not converge, so say so rather than plotting a curve that dips below its
    # own optimum line.
    if all_nlls.size:
        gap = float(all_nlls.min())
        if gap < -1e-3:
            print(f"  *** WARNING: {pname} profile reached {abs(gap):.4g} nats below "
                  f"the reported optimum — the fit has not converged. Re-anchoring.",
                  flush=True)
        all_nlls = all_nlls - min(gap, 0.0)

    if is_log:
        all_vals = 10.0 ** all_vals

    return all_vals, all_nlls


def _param_bounds(bounds, param_idx):
    """(lower, upper) for one parameter in opt space, as finite-or-infinite floats."""
    if bounds is not None and param_idx < len(bounds) and bounds[param_idx] is not None:
        lb, ub = bounds[param_idx]
        return (-np.inf if lb is None else float(lb),
                np.inf if ub is None else float(ub))
    return -np.inf, np.inf


def _screen_crossing(screen, name, side, p_opt, sign, threshold=None):
    """Opt-space value of the first slice point above the threshold, or None.

    The slice screen walks each side outward and stops the round it first
    crosses, so the crossing is the outermost point it holds. The slice is an
    upper bound on the profile, so the profile crosses at or beyond this value:
    it is where the opening grid should end, not a prediction of where the
    profile threshold is. Only a "crossed" side has one; an open, short-reach,
    blocked or empty side returns None and the caller falls back.
    """
    try:
        rec = screen["parameters"][name][side]
    except (KeyError, TypeError):
        return None
    if rec.get("state") != "crossed":
        return None
    thr = float(threshold if threshold is not None
                else screen.get("threshold", _PROFILE_THRESHOLD))
    for pt in rec.get("points") or []:
        x, d = pt.get("x"), pt.get("dnll")
        if x is None or d is None or not np.isfinite(d) or d <= thr:
            continue
        x = float(x)
        if (x < p_opt) if sign < 0 else (x > p_opt):
            return x
    return None


def _grid_between(p_opt, target, n_grid, spacing):
    """*n_grid* values from the optimum out to *target*, the last one on it.

    "linear" is the historical spacing. "geometric" halves the distance each
    step inward (target, target/2, target/4, ...), which spends the points near
    the optimum where a better minimum would show up as a negative dNLL, and
    keeps the outermost one where the threshold is expected.
    """
    if spacing == "geometric":
        fracs = [0.5 ** k for k in range(n_grid - 1, -1, -1)]
        return [p_opt + f * (target - p_opt) for f in fracs]
    # np.linspace itself, not an equivalent formula: the default grid must stay
    # bit-identical so checkpointed points from earlier launches still match.
    return list(np.linspace(p_opt, target, n_grid + 1)[1:])


def _profile_grid_for(param_idx, res_x, bounds, scales, wald_se, n_grid,
                      range_factor, se_span, param_name=None, screen=None,
                      open_decades=None, grid_spacing="linear"):
    """Grid of fixed values for one parameter, both directions, in opt space.

    Seeded from the Wald standard error when one is available: the profile
    crossing sits near 1.96 SE, so spanning a few SE puts most points where the
    threshold actually is instead of spreading them over a range_factor window
    that may be far too wide or far too narrow. Falls back to the multiplicative
    range_factor when no SE exists (a flat or confounded direction).

    Either way this grid is only an opening bid. A missing SE means the Hessian
    was singular in this direction, which is precisely when the parameter is
    least likely to be pinned down inside a range_factor of 2 -- so the fallback
    is at its narrowest exactly where width is most needed. Rather than guess a
    wide span here and waste points in the flat middle of every well-determined
    parameter, ``_build_extension_jobs`` walks whichever side has not reached
    the threshold outward from this grid until it does.

    Three opt-in controls, all inert at their defaults so existing specs place
    exactly the grid they always did:

    ``screen`` (with ``param_name``)
        The slice screen's report. A side whose slice crossed the threshold
        ends its grid at that crossing, whatever the Wald SE says. The SE is
        the unreliable input -- a Hessian taken away from a true optimum can be
        enormous -- and the slice crossing is measured, not extrapolated.
    ``open_decades``
        Cap, in decades, on the half-width of a side that has no slice
        crossing and so falls back to ``se_span * SE`` or ``range_factor``.
    ``grid_spacing``
        "linear" (default) or "geometric"; see ``_grid_between``.
    """
    p_opt = res_x[param_idx]
    is_log = scales[param_idx] == "log10"
    lb, ub = _param_bounds(bounds, param_idx)

    se = None
    if wald_se is not None:
        try:
            cand = float(np.atleast_1d(wald_se)[param_idx])
            if np.isfinite(cand) and cand > 0:
                se = cand
        except (IndexError, TypeError, ValueError):
            se = None

    if se is not None:
        half = se_span * se
        lo_target, hi_target = p_opt - half, p_opt + half
    elif is_log:
        off = np.log10(range_factor)
        lo_target, hi_target = p_opt - off, p_opt + off
    else:
        lo_target = min(p_opt / range_factor, p_opt * range_factor)
        hi_target = max(p_opt / range_factor, p_opt * range_factor)

    if open_decades is not None:
        cap = float(open_decades)
        if is_log:
            lo_target = max(lo_target, p_opt - cap)
            hi_target = min(hi_target, p_opt + cap)
        elif p_opt > 0:
            lo_target = max(lo_target, p_opt * 10.0 ** -cap)
            hi_target = min(hi_target, p_opt * 10.0 ** cap)

    if screen is not None and param_name is not None:
        lo_x = _screen_crossing(screen, param_name, "lower", p_opt, -1)
        hi_x = _screen_crossing(screen, param_name, "upper", p_opt, 1)
        if lo_x is not None:
            lo_target = lo_x
        if hi_x is not None:
            hi_target = hi_x

    lo = max(lo_target, lb)
    hi = min(hi_target, ub)

    left = [v for v in _grid_between(p_opt, lo, n_grid, grid_spacing)
            if v < p_opt]
    right = [v for v in _grid_between(p_opt, hi, n_grid, grid_spacing)
             if v > p_opt]
    return left, right, (lb, ub), is_log


def _at_bound(x, bound, sign):
    """Whether *x* already sits on the bound it is walking towards."""
    if bound is None or not np.isfinite(bound):
        return False
    tol = 1e-12 * max(abs(bound), 1.0)
    return x <= bound + tol if sign < 0 else x >= bound - tol


def _next_extension_value(p_opt, outer_x, lb, ub, sign, is_log, growth):
    """One geometric step further out than *outer_x*, clipped to the bounds.

    Returns None when this side can go no further -- it is already on the bound,
    or the clipped step would not move.

    The step multiplies the *distance* from the optimum, with distance measured
    multiplicatively wherever that is meaningful: a log10-scaled parameter is
    stored as its own logarithm, so doubling the offset there already doubles a
    ratio, and a positive linear parameter is taken into logarithms for the same
    reason. Doubling a linear offset instead fails in the direction that matters
    most. Walking down from 8.5e-5 towards a lower bound of 1e-9, the first
    doubled offset overshoots zero and clips straight onto the bound, collapsing
    five unexplored decades into a single useless bracket; doubling the log
    distance visits p_opt/4, /16, /256, /65536 and reaches the same bound in five
    informative steps.
    """
    bound = lb if sign < 0 else ub
    if _at_bound(outer_x, bound, sign):
        return None

    if not is_log and p_opt > 0 and outer_x > 0:
        u_opt, u_out = np.log10(p_opt), np.log10(outer_x)
        x_next = 10.0 ** (u_opt + growth * (u_out - u_opt))
    else:
        x_next = p_opt + growth * (outer_x - p_opt)

    if not np.isfinite(x_next):
        return None
    if bound is not None and np.isfinite(bound):
        x_next = max(x_next, bound) if sign < 0 else min(x_next, bound)
    # A clipped step that lands on (or inside) the point we came from carries no
    # information, so treat the side as finished rather than re-evaluating it.
    if (x_next >= outer_x) if sign < 0 else (x_next <= outer_x):
        return None
    return float(x_next)


def _ext_distance(p_opt, x, is_log):
    """Distance from the optimum in the same measure the stepping rule uses.

    ``_next_extension_value`` multiplies a *distance* by a growth factor, and
    which distance it means depends on the branch it takes: the opt-space offset
    for a log10-scaled parameter, the log10 ratio for a positive linear one, the
    plain offset otherwise. Anything that predicts a growth factor from measured
    dNLL has to measure distance the same way or the prediction lands somewhere
    else entirely.
    """
    if is_log:
        return abs(x - p_opt)
    if p_opt > 0 and x > 0:
        return abs(np.log10(x) - np.log10(p_opt))
    return abs(x - p_opt)


_EXT_GROWTH_MIN = 1.2
_EXT_GROWTH_MAX = 8.0
_EXT_OVERSHOOT = 1.15


def _extension_growth(side, p_opt, is_log, threshold, anchor, default_growth,
                      min_growth=_EXT_GROWTH_MIN, max_growth=_EXT_GROWTH_MAX,
                      overshoot=_EXT_OVERSHOOT):
    """How far out the next step should reach, read off the curve so far.

    The old rule doubled the distance from the optimum every step, which knows
    nothing about the curve it is walking. Doubling is far too slow on a flat
    side and overshoots a sharp one, and the cost is not symmetric: a side that
    runs out of ``max_extend`` steps before reaching dNLL 1.9207 reports no
    confidence bound at all. Ten of the sixteen sides in the last SILK/APP run
    ended that way, several of them with dNLL still below 0.01, which doubling
    would have needed a dozen more steps to lift.

    Instead, fit the curve that is already there and step to where it says the
    threshold is. Locally dNLL grows as a power of the distance, dNLL = c * d^p,
    with p = 2 wherever the quadratic approximation holds. Two points give both
    c and p, so the step that should land on the threshold is

        growth = (target / dNLL_outer) ** (1 / p)

    Estimating p rather than assuming 2 is what makes this work on the sides
    that need it. A direction that is flatter than quadratic -- the case where
    doubling stalls worst -- has p < 2 and gets a correspondingly longer step.

    Clamped at both ends. The lower clamp keeps a step from collapsing to
    nothing when the fit is poor; the upper one keeps a near-zero dNLL, which is
    as likely to be optimizer noise as signal, from launching a step of 10^6.
    Overshooting the threshold slightly is deliberate: the point of the step is
    to *bracket* the crossing so refinement has something to interpolate inside,
    and a step that lands exactly on it brackets nothing.
    """
    pts = [r for r in side
           if r.get("dnll") is not None and np.isfinite(r.get("dnll"))]
    if not pts:
        return default_growth
    outer = pts[-1]
    d_out = _ext_distance(p_opt, outer["x_fixed"], is_log)
    dnll_out = float(outer["dnll"]) - anchor
    if not (d_out > 0 and np.isfinite(dnll_out) and dnll_out > 0):
        return default_growth

    target = float(threshold) * float(overshoot)
    if dnll_out >= target:
        return default_growth

    exponent = 2.0
    if len(pts) >= 2:
        inner = pts[-2]
        d_in = _ext_distance(p_opt, inner["x_fixed"], is_log)
        dnll_in = float(inner["dnll"]) - anchor
        if (d_in > 0 and dnll_in > 0 and d_out > d_in * (1.0 + 1e-9)
                and dnll_out > dnll_in * (1.0 + 1e-9)):
            with np.errstate(divide="ignore", invalid="ignore"):
                cand = np.log(dnll_out / dnll_in) / np.log(d_out / d_in)
            if np.isfinite(cand) and cand > 0:
                exponent = float(cand)
    exponent = float(np.clip(exponent, 0.5, 6.0))

    growth = (target / dnll_out) ** (1.0 / exponent)
    if not np.isfinite(growth):
        return default_growth
    return float(np.clip(growth, min_growth, max_growth))


def _side_points(completed, name, p_opt, sign):
    """Completed points strictly on one side of the optimum, nearest first."""
    pts = [r for r in completed.get(name, {}).values()
           if (r["x_fixed"] < p_opt if sign < 0 else r["x_fixed"] > p_opt)]
    pts.sort(key=lambda r: abs(r["x_fixed"] - p_opt))
    return pts


def _side_has_crossed(side, threshold, anchor):
    """Whether any point on this side is above the threshold."""
    for r in side:
        d = r.get("dnll")
        if d is not None and np.isfinite(d) and (d - anchor) > threshold:
            return True
    return False


def _build_extension_jobs(param_names, completed, res_x, bounds, meta,
                          nuisance_bounds_for, make_job, threshold, max_extend,
                          growth=2.0, anchor=0.0):
    """One outward step per parameter/side that has not yet reached the threshold.

    This is the pass that answers the question the profile is actually for. The
    opening grid is placed from the Wald SE (or, when the Hessian gave none,
    from ``range_factor``), and neither is a prediction of where dNLL reaches
    1.9207 -- it is a guess. When the guess falls short the old code had no
    recourse: refinement only interpolates *inside* a bracket, so a side with no
    point above the threshold got no further work from any later pass, and the
    run ended reporting an open interval that a few more evaluations would have
    closed. Widening ``profile_se_span`` and re-running was the only remedy, and
    it widens every parameter at once, including the ones already answered.

    A side stops for one of three reasons, and they are not the same answer:
    it brackets the threshold (done -- refinement takes over), it reaches the
    declared parameter bound (done, and genuinely unidentifiable within those
    bounds), or it exhausts ``max_extend`` steps (not done -- the budget ran
    out). ``profile_reach_report`` keeps them distinct so the log can say which.

    Each step is warm-started from the point it steps off -- its solution and
    its simplex both -- which is the same continuation that makes pass 4 work
    and matters more here: these are the outermost, most correlated points on
    the curve, and an extension step is the longest jump on it, so it is the
    step whose simplex most needs to arrive already stretched along the valley.
    """
    jobs = []
    for i, name in enumerate(param_names):
        if not completed.get(name):
            continue
        is_log = meta[i]["is_log"]
        nb = nuisance_bounds_for(i)
        p_opt = res_x[i]
        lb, ub = _param_bounds(bounds, i)
        for sign in (-1, +1):
            side = _side_points(completed, name, p_opt, sign)
            if not side or _side_has_crossed(side, threshold, anchor):
                continue
            # Counted from the stored records, so the budget survives a resume
            # instead of granting a fresh allowance on every launch.
            n_ext = sum(1 for r in side
                        if int(r.get("phase", 1)) == 4
                        and int(r.get("direction", 0)) == sign)
            if n_ext >= max_extend:
                continue
            outer = side[-1]
            step_growth = _extension_growth(side, p_opt, is_log, threshold,
                                            anchor, growth)
            x_next = _next_extension_value(p_opt, outer["x_fixed"], lb, ub,
                                           sign, is_log, step_growth)
            if x_next is None:
                continue
            if ProfileCheckpointKey(x_next) in completed.get(name, {}):
                continue
            jobs.append(make_job(i, x_next, is_log, nb, phase=4, direction=sign,
                                 seed=outer))
    return jobs


def unfinished_profile_points(completed):
    """Stored points the clock stopped partway, which still need work.

    These are not failures and not merely imprecise: an unfinished point sits
    *above* the true profile by an unknown amount, so it is a valid upper bound
    but a misleading input to any decision that reads dNLL.
    """
    return [(name, rec)
            for name, pts in completed.items()
            for rec in pts.values()
            if rec.get("interrupted")]


def _seed_travel(rec):
    """How far the nuisance minimum moved from its own starting point.

    The best available prediction of how far the *next* point's minimum will
    have to move, because consecutive points on a chain are a similar distance
    apart and the nuisance path is smooth. Returns None when the record cannot
    say -- a cold point that never moved, or one missing either vector.
    """
    if not rec:
        return None
    nx, xs = rec.get("nuisance_x"), rec.get("x_start")
    if not nx or not xs:
        return None
    try:
        nx = np.asarray(nx, dtype=float)
        xs = np.asarray(xs, dtype=float)
    except (TypeError, ValueError):
        return None
    if nx.shape != xs.shape:
        return None
    d = float(np.linalg.norm(nx - xs))
    return d if np.isfinite(d) and d > 0 else None


def _finalize_simplex(sim_new, bounds=None):
    """Clip a candidate simplex into its bounds and reject a degenerate one.

    Shared by both constructors below. A rank-deficient simplex is the failure
    they exist to prevent: Nelder-Mead can never search a direction its starting
    simplex has no extent in, so it converges early and reports a nuisance
    minimum that is too high, which lifts dNLL and narrows the interval. Better
    to hand back nothing and let scipy build its own than to hand back a search
    that is blind in some direction.
    """
    sim_new = np.asarray(sim_new, dtype=float)
    n = sim_new.shape[1]
    if bounds is not None:
        lo = np.array([-np.inf if (b is None or b[0] is None) else b[0]
                       for b in bounds], dtype=float)
        hi = np.array([np.inf if (b is None or b[1] is None) else b[1]
                       for b in bounds], dtype=float)
        if lo.size == n and hi.size == n:
            sim_new = np.clip(sim_new, lo, hi)
    if not np.all(np.isfinite(sim_new)):
        return None
    if np.linalg.matrix_rank(sim_new[1:] - sim_new[0]) < n:
        return None
    return sim_new.tolist()


_COLD_SIMPLEX_SE = 1.0
_COLD_SIMPLEX_FALLBACK = 0.2


def _cold_simplex(x_start, se_nuisance=None, bounds=None,
                  mult=_COLD_SIMPLEX_SE, fallback=_COLD_SIMPLEX_FALLBACK):
    """A starting simplex for a point with no neighbour to inherit one from.

    The grid points of pass 1, and the first step of every continuation chain,
    start at the MLE with nothing to carry. Left alone scipy sizes each vertex
    at 5% of that coordinate's own value, which on log10-fitted parameters is
    not a step in the problem at all -- it is a step in the arbitrary offset of
    the log scale. Two parameters of identical physical uncertainty get vertex
    offsets differing by a factor of a thousand purely because one optimum is
    near 1e5 and the other near 1e0.

    The Wald standard error is the right scale instead: it is what the
    likelihood itself says the coordinate's uncertainty is, it is already in opt
    space, and the profile grid is placed from it too, so the simplex and the
    grid end up measured in the same units. Where the Hessian gave no SE for a
    coordinate -- singular in that direction -- *fallback* is used, a fixed step
    in opt space, which for a log10 parameter is a fixed factor.

    Measured on the 15-parameter ill-conditioned quadratic, mean excess over the
    exact profile for cold points, at equal evaluation cost:

        scipy default             4.1963
        diagonal, 1 x Wald SE     0.0024
        diagonal, 2 x Wald SE     0.0004
        uniform 0.05 (no SE)      0.1047
        uniform 0.20 (no SE)      0.0040

    The gain is four orders of magnitude and it is free: the evaluation counts
    differ by under 3%. It is also why the accuracy of a cold point is not a
    budget problem, which is what the old ``maxfev`` comment assumed -- a
    simplex that starts a thousand times too wide does not converge no matter
    how long it runs.

    CHOOSING *mult*. The sweep above walks a single chain with no budget limit,
    where anything from 1 to 8 measures the same. Run end to end against a cap,
    which is the regime a real profile is in, the picture separates. Three seeds
    of the 15-parameter problem at maxfev 400:

        mult    mean error   mean worst-case   worst seen
        0.5       -0.138%        -0.801%         -1.064%
        1.0       -0.136%        -0.736%         -1.034%
        2.0       -0.181%        -0.975%         -1.590%
        4.0       -0.193%        -0.878%         -1.005%

    So 1.0, not the 2.0 this started at. The margin is modest and it vanishes
    at the production budget, where every value reaches -0.00% -- this is
    insurance for a run whose budget is cut, not a headline gain. The direction
    is what matters and it is consistent: too wide costs more than too narrow
    here, because a vertex placed at twice the *marginal* SE is at dNLL 50 to
    126 rather than the 2 that an axis step is meant to cost. The marginal SE
    overstates how far one coordinate can move alone by the variance inflation
    factor, 2.5 to 7.9 across these coordinates.

    Using the conditional standard deviation instead, 1/sqrt(diag(H)), is the
    principled version of that correction and was measured: it is neutral to
    slightly worse at every budget, so it is not worth the plumbing. Narrowing
    the multiplier captures the same effect.
    """
    if x_start is None:
        return None
    try:
        x0 = np.asarray(x_start, dtype=float)
    except (TypeError, ValueError):
        return None
    n = x0.size
    if n == 0 or not np.all(np.isfinite(x0)):
        return None

    steps = np.full(n, float(fallback))
    if se_nuisance is not None:
        se = np.asarray(se_nuisance, dtype=float)
        if se.size == n:
            good = np.isfinite(se) & (se > 0)
            steps[good] = se[good] * float(mult)
    if not np.all(np.isfinite(steps)) or np.any(steps <= 0):
        return None

    return _finalize_simplex(x0 + np.vstack([np.zeros(n), np.diag(steps)]),
                             bounds)


# How far the predicted travel may be stretched or shrunk relative to the
# distance the seed itself moved. A guard against a wild sensitivity estimate,
# not a working limit: a legitimate extension step is a factor of a few.
_SEED_PREDICT_MAX = 50.0
_SEED_PREDICT_MIN = 0.1


def _seed_sensitivity(rec):
    """Nuisance distance travelled per unit of movement in the fixed parameter.

    A profile chain's nuisance minimum traces a smooth path, so the distance the
    minimum moves is proportional to the distance the *fixed* parameter moved to
    get there. Recording that ratio is what lets the next point size its simplex
    for the step it is about to take rather than the step before it.

    Returns None when the record cannot say -- an old checkpoint with no
    ``x_step``, or a point that never moved.
    """
    travel = _seed_travel(rec)
    if travel is None:
        return None
    try:
        step = float(rec.get("x_step"))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(step) or step <= 0:
        return None
    return travel / step


def _predicted_travel(seed, x_step):
    """How far this point's nuisance minimum should have to move.

    The seed's own travel is the obvious estimate and it is what this used to
    use, but it is only right when consecutive steps are the same size. They are
    not. The extension pass deliberately lengthens its stride as it hunts for
    the threshold, so a chain can walk 8.75, 10, then jump to 25: the step
    quadruples and the distance the nuisance partner must follow quadruples with
    it, while the simplex, sized from the previous step, arrives six times too
    small. Measured on an exactly confounded pair in fourteen nuisance
    dimensions, that one undersized point was the whole failure -- it came back
    at dNLL 13.2 where its own extension-pass evaluation had reached 0.14, and
    it was enough to hand the parameter a confidence bound it does not have.

    So the seed's travel is converted to a rate and re-applied to the step
    actually being taken. Clamped at both ends, because a sensitivity estimated
    from a single pair of points can be wrong and the failure is one-sided: too
    small a simplex stops the search before it arrives and reports a nuisance
    minimum that is too high, which is the error that invents intervals.
    """
    travel = _seed_travel(seed)
    if travel is None:
        return None
    sens = _seed_sensitivity(seed)
    if sens is None or x_step is None:
        return travel
    try:
        step = float(x_step)
    except (TypeError, ValueError):
        return travel
    if not np.isfinite(step) or step <= 0:
        return travel
    predicted = sens * step
    if not np.isfinite(predicted) or predicted <= 0:
        return travel
    return float(np.clip(predicted, travel * _SEED_PREDICT_MIN,
                         travel * _SEED_PREDICT_MAX))


_WARM_SIMPLEX_SCALE = 2.0
_WARM_SIMPLEX_COND_FLOOR = 0.10


def _warm_simplex(simplex, x_start, travel=None, bounds=None,
                  scale=_WARM_SIMPLEX_SCALE,
                  cond_floor=_WARM_SIMPLEX_COND_FLOOR):
    """A starting simplex for a warm point, built from its neighbour's.

    Carrying the *point* forward and letting scipy build the simplex is what
    made warm starts underperform. scipy offsets each vertex by 5% of that
    coordinate's own value, and these parameters are fitted in log10, so the
    offset is set by where the log scale happens to put zero rather than by
    anything about the problem: a parameter at log10 = 5.43 gets a vertex 0.27
    away, a factor of 1.9 in the linear parameter, while one at log10 = 0.01
    gets 0.0005. In fifteen dimensions the optimizer then spends its whole
    budget contracting that back down and never reaches its tolerance, which is
    what the last SILK/APP run showed: 118 points, every one of them stopped by
    the evaluation cap rather than by convergence.

    So the neighbour's simplex is reused -- but only after two corrections,
    because reusing it as it stands is *worse* than letting scipy guess.

    SCALE is replaced, not inherited. A converged simplex is the size of the
    convergence tolerance, which is far smaller than the distance to the next
    point's minimum: measured on the Aducanumab chains the converged diameter
    sits near 1e-4 while the step to the next minimum runs from 1e-5 to 9e-2.
    It is therefore rescaled to ``scale`` times *travel*, the distance the seed
    point itself moved, which is the best available estimate of how far the next
    one must move. This is where the accuracy comes from, and it is insensitive
    to the multiplier: 1.5, 2 and 3 measure the same.

    SHAPE is inherited, but only after its conditioning is repaired. A converged
    Nelder-Mead simplex in a correlated valley is a needle. Measured on the
    engine's own 14-nuisance quadratic, its singular values span
    1.1e-2 down to 4.2e-8 -- a condition number of 2.7e5, with several axes
    collapsed to nothing. Restarted on that shape the optimizer cannot search
    the collapsed directions at all, so it converges quickly and reports a
    nuisance minimum that is far too high. That is not a small effect: carried
    raw, the mean excess over the exact profile was 21x *worse* than not
    carrying the simplex at all, while spending 57% fewer evaluations to get
    there. Flooring the singular values at ``cond_floor`` of the largest
    restores searchability in those directions while keeping the orientation
    that makes the rest of the step cheap.

    Note this is a high-dimension failure. At the two nuisance dimensions of the
    Aducanumab fit the same converged simplexes have a median condition number
    of 3.3, which is why the resume path has carried simplexes for that long
    without anyone seeing this.

    Measured over three seeds of the 15-parameter ill-conditioned quadratic,
    against the analytic profile:

        strategy                       excess NLL   evaluations
        simplex not carried              0.0764        322k
        carried raw, no floor            1.6016        138k
        rescaled, cond_floor 0.10        0.0197        205k

    Accuracy is flat for a floor anywhere from 0.30 to 0.08 and degrades below
    0.04, so the default sits mid-band with an order of magnitude of margin
    above the cliff at zero.

    Returns None when there is nothing usable to carry, in which case the caller
    leaves the simplex out of the job and scipy builds its own.
    """
    if simplex is None or x_start is None:
        return None
    try:
        sim = np.asarray(simplex, dtype=float)
        x0 = np.asarray(x_start, dtype=float)
    except (TypeError, ValueError):
        return None
    n = x0.size
    if n == 0 or sim.ndim != 2 or sim.shape != (n + 1, n):
        return None
    if not (np.all(np.isfinite(sim)) and np.all(np.isfinite(x0))):
        return None

    # Vertex 0 of a scipy final_simplex is the best one, so offsets are measured
    # from the point the seed actually converged to.
    offsets = sim[1:] - sim[0]
    try:
        U, S, Vt = np.linalg.svd(offsets)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(S[0]) or S[0] <= 0:
        return None

    # Size is measured as the widest principal axis rather than the longest
    # vertex offset. For a needle those differ by a lot, and the principal axis
    # is the one that says how far the search can actually reach.
    #
    # With no travel to go on, the size is left exactly as it was found: the
    # normalization below is then the identity, so such a call repairs the
    # conditioning and changes nothing else.
    size = float(S[0])
    if travel is not None and np.isfinite(travel) and travel > 0:
        size = float(scale) * float(travel)

    S = np.maximum(S, S[0] * float(cond_floor))
    offsets = U @ np.diag(S / S[0] * size) @ Vt

    return _finalize_simplex(x0 + np.vstack([np.zeros(n), offsets]), bounds)


def _carry_resume_state(keep, res):
    """Move a resumed point's bookkeeping onto whichever record we are keeping.

    Needed because the value and the state can come from different places. If a
    resumed job did not improve on the stored value, the stored value is what
    we keep -- but the *spend counters and the simplex* still have to come from
    the job that just ran, or the point would be resumed forever with its
    allowance never advancing and its optimizer state never moving.
    """
    for field in ("interrupted", "converged", "nfev_total", "nit_total",
                  "nm_simplex", "opt_message", "stop_reason", "trace",
                  "shadow_stops"):
        if field in res:
            keep[field] = res[field]
    return keep


# Which pass wrote a record, by the phase number it carries. The phase numbers
# are older than the pass numbering and do not match it (phase 2 is refinement,
# which is pass 3; phase 3 is warm continuation, pass 4; phase 4 is extension,
# pass 2), and the counts that cap each pass key off them, so they stay. The
# label is for the reader of the checkpoint file.
_PASS_LABELS = {1: "pass1-grid", 2: "pass3-refine", 3: "pass4-warm",
                4: "pass2-extend"}


def _side_of(x_fixed, p_opt):
    """-1 below the optimum, +1 above, 0 only at the optimum itself."""
    try:
        d = float(x_fixed) - float(p_opt)
    except (TypeError, ValueError):
        return 0
    return -1 if d < 0 else (1 if d > 0 else 0)


def _build_resume_jobs(param_names, completed, meta, nuisance_bounds_for,
                       make_job, spend_cap=None):
    """One job per point the clock stopped, continuing from where it stopped.

    Ordered outward from the optimum only for the log's benefit; these jobs are
    mutually independent and go out in a single batch like any other pass.

    *spend_cap* is the total evaluations a point may ever have, across every
    job and every launch. A point that has reached it is not re-queued: the
    worker would decline the work anyway, but the loop that calls this must be
    able to see that it is finished with a point without dispatching a job to
    find out. Termination of the whole run rests on this -- without it, a point
    that reports itself unfinished for ever is resumed for ever.
    """
    jobs = []
    for i, name in enumerate(param_names):
        nb = nuisance_bounds_for(i)
        is_log = meta[i]["is_log"]
        for rec in sorted(completed.get(name, {}).values(),
                          key=lambda r: abs(float(r["x_fixed"]))):
            if not rec.get("interrupted"):
                continue
            if spend_cap is not None and int(
                    rec.get("nfev_total") or 0) >= spend_cap:
                continue
            jobs.append(make_job(
                i, rec["x_fixed"], is_log, nb,
                phase=int(rec.get("phase", 1)),
                direction=int(rec.get("direction", 0)),
                x_start=rec.get("nuisance_x"),
                resume_from=rec,
            ))
    return jobs


def run_parallel_profile(
    nll_batch_profile, res_x, nll_at_optimum, param_names, bounds, scales,
    method="Nelder-Mead", optimizer_kwargs=None, wald_se=None,
    n_grid=5, range_factor=2.0, se_span=4.0, n_refine=4,
    checkpoint=None, threshold=_PROFILE_THRESHOLD, warm_passes=1,
    max_extend=8, extend_growth=2.0, bracket_rtol=0.05,
    screen=None, open_decades=None, grid_spacing="linear",
    adaptive_pass1=False, max_step_decades=0.7, n_workers=None,
    first_probe="max", shadow_stop_rules=True,
):
    """Profile likelihood for every parameter as parallel batches.

    *shadow_stop_rules* attaches a watcher to every point (see
    :mod:`pyantigen.engine.Stop_rules`): a sparse trace of the best value reached
    and the evaluation at which each candidate stop rule would first have
    fired, written into the record, and summarised at the end of the run. It
    never stops anything. ``False`` turns it off; a dict overrides the rule
    constants.

    Five passes:
      1. coarse grid, cold-started from the optimum, fully parallel;
      2. outward extension: any side whose points all sit below the threshold
         steps further out, multiplying its distance from the optimum, until it
         brackets the threshold, reaches the parameter's own bound, or spends
         ``max_extend`` steps;
      3. refinement only in the bracket that straddles the threshold, probing
         the predicted crossing via sqrt(dNLL) interpolation (which is linear in
         distance for a locally quadratic NLL) rather than bisecting blindly,
         and stopping once the crossing is located to ``bracket_rtol``;
      4. warm-started continuation over every point, which is where the accuracy
         actually comes from (see below);
      5. extension and refinement once more, because pass 4 lowers the curve: it
         can move the crossing outside the bracket pass 3 found, and can even
         drop a side back below the threshold it had reached.

    Pass 2 is what makes the run answer its own question. Passes 1 and 3 place
    points from the Wald SE, or from ``range_factor`` when the Hessian gave no
    SE, and neither is a prediction of where dNLL reaches the threshold. When
    that opening guess falls short, refinement cannot help -- it interpolates
    inside a bracket and there is no bracket -- so before pass 2 existed a side
    that ended below 1.9207 simply stayed there, and the run reported an open
    interval that a handful of further evaluations would have closed. The
    fallback was worst exactly where it was needed most: no Wald SE means the
    Hessian was singular in that direction, which is the least likely direction
    to be pinned down inside a factor of two.

    Passes 1 and 3 are wide and cold: every point starts its nuisance
    minimization at the MLE, so all ``2k * n_grid`` of them are independent and
    go out at once. That buys width at a real cost in accuracy. The nuisance
    minimum at a fixed value ``v`` sits at the end of a curved path through the
    nuisance space, and a cold optimizer has to travel that whole path from a
    standing start before it can refine; in a correlated likelihood it stalls
    partway and reports a value that is too *high*. Too high is the damaging
    direction: an inflated dNLL makes the curve appear to reach the threshold
    sooner than it does, so every interval comes out too narrow.

    Pass 3 fixes that by continuation. Points are ordered outward from the
    optimum and each one starts from its inner neighbour's solution, so the
    optimizer travels only the increment along the path rather than the whole of
    it. On a 15-parameter ill-conditioned quadratic this moves the mean CI error
    from about -34% to about -6% at essentially the same number of function
    evaluations -- accuracy that no affordable increase in the cold-start budget
    reaches, because the problem is where the search begins, not how long it
    runs.

    The dependency in pass 4 runs only *along* a chain (one parameter, one
    direction); the ``2k`` chains are mutually independent. So the chains are
    advanced in lockstep -- batch *j* holds the *j*-th step of every chain --
    which keeps each batch ``2k`` wide and needs no change to the worker or the
    pool.

    Returns ``({param_name: (param_vals_linear, dnll)}, anchor, where,
    diagnostics)``; the traces match the sequential walkers so plotting and CI
    extraction are unchanged.
    """
    from pyantigen.engine.Deadline import DeadlineReached

    n_params = len(param_names)
    completed = checkpoint.load(param_names) if checkpoint is not None else \
        {n: {} for n in param_names}
    # A loaded record's dnll was computed against whatever anchor was current
    # in the launch that wrote it. If that differs from this launch's anchor
    # -- the frozen-sigma anchor shipping is exactly such a change, see
    # _run_parallel_profile_with_checkpoint -- every downstream threshold
    # comparison below would silently compare against the wrong number.
    # Recomputed here, once, from the anchor-independent nll every record
    # already carries, so a resume is never wrong about the anchor a fresh
    # point would use, and no checkpoint has to be discarded when the anchor
    # definition changes.
    for pts in completed.values():
        for r in pts.values():
            nll = r.get("nll")
            r["dnll"] = (float(nll) - nll_at_optimum
                        if nll is not None else float("nan"))

    def _lin(v, is_log):
        return 10.0 ** v if is_log else v

    def make_job(i, x_fixed, is_log, nb, phase=1, direction=0, x_start=None,
                 resume_from=None, seed=None, pass_label=None):
        # x_start defaults to the MLE (a cold start). Every continuation pass
        # overrides it with a neighbour's nuisance solution, which is the whole
        # mechanism by which continuation is cheaper than starting over.
        #
        # *seed* is that neighbour's whole record rather than just its solution
        # vector. The vector alone was what the passes used to hand over, and it
        # left the most valuable half of the optimizer's state behind: the
        # simplex. See _warm_simplex for why carrying the point without the
        # simplex recovers much less than it looks like it should.
        if seed is not None and x_start is None:
            x_start = seed.get("nuisance_x")
        # Distance in the fixed parameter from the point this job is seeded
        # from. For a cold job that is the optimum itself, which is genuinely
        # where its nuisance start comes from, so the rate is well defined for
        # every point on the curve.
        seed_x = res_x[i] if seed is None else seed.get("x_fixed", res_x[i])
        try:
            x_step = abs(float(x_fixed) - float(seed_x))
        except (TypeError, ValueError):
            x_step = None
        start = np.delete(res_x, i) if x_start is None else np.asarray(
            x_start, dtype=float)
        job = {
            "param_idx": i,
            "param_name": param_names[i],
            "x_fixed": float(x_fixed),
            "x_fixed_linear": float(_lin(x_fixed, is_log)),
            "x_start": np.asarray(start, dtype=float).tolist(),
            # Whether this point was born warm. A refinement probe seeded from
            # its bracket's inner point already has what the continuation pass
            # would give it, so it must not force a fresh sweep on every resume.
            "warm_seeded": x_start is not None,
            "nuisance_bounds": nb,
            "method": method,
            "optimizer_kwargs": optimizer_kwargs,
            # phase/direction are recorded so a resume can tell how much
            # refinement a side already has and stop, instead of adding another
            # probe on every launch.
            "phase": phase,
            # Always the side of the optimum the point is on, whichever pass
            # made it. Passes 2-4 used to pass it and pass 1 left it 0, so a
            # checkpoint could not be read without knowing the optimum. A
            # caller's own value wins only when it is not 0, and every caller
            # that passes one passes this same sign.
            "direction": int(direction) or _side_of(x_fixed, res_x[i]),
            "pass_label": (pass_label
                           or _PASS_LABELS.get(phase, f"phase{phase}")),
            # Carried into the record so the *next* point on this chain can turn
            # this one's travel into a rate. See _predicted_travel.
            "x_step": x_step,
        }
        if shadow_stop_rules:
            cfg = dict(shadow_stop_rules) if isinstance(shadow_stop_rules, dict) else {}
            cfg.setdefault("threshold", float(threshold))
            cfg["anchor"] = float(nll_at_optimum)
            job["stop_rules"] = cfg
            if resume_from is not None:
                # One history across launches of the same point.
                job["trace"] = resume_from.get("trace")
                job["shadow_stops"] = resume_from.get("shadow_stops")
        # Every job carries an explicit starting simplex, from its neighbour
        # where there is one and from the Wald SE otherwise. Leaving it to
        # scipy is what the two constructors exist to avoid: its 5%-of-value
        # rule sizes the search from where the log scale puts zero rather than
        # from the problem. Only a truly unusable simplex -- degenerate, or
        # flattened onto a bound -- falls through to scipy's own.
        warm_sim = None
        if seed is not None:
            warm_sim = _warm_simplex(seed.get("nm_simplex"), start,
                                     travel=_predicted_travel(seed, x_step),
                                     bounds=nb)
        if warm_sim is None:
            warm_sim = _cold_simplex(start, nuisance_se_for(i), bounds=nb)
        if warm_sim is not None:
            job["initial_simplex"] = warm_sim
        if resume_from is not None:
            # Continuing a point the clock stopped. The simplex is the real
            # payload: without it the next job rebuilds from one vertex and
            # spends itself relearning what this record already knows. The
            # spend counters come along so the point's total allowance is
            # shared across launches rather than reset by each one.
            job.update({
                "nfev_used": int(resume_from.get("nfev_total") or 0),
                "nit_used": int(resume_from.get("nit_total") or 0),
                "initial_simplex": resume_from.get("nm_simplex"),
                # The value this point has already reached. Needed for the case
                # where the allowance turns out to be spent and nothing runs
                # at all: without it the job would report an infinite NLL,
                # which is a sentinel, which is never checkpointed -- so the
                # stored record would keep its interrupted flag and the point
                # would be resumed doing nothing on every link for ever.
                "nll_so_far": resume_from.get("nll"),
                # An interrupted grid point is still a cold point that pass 4
                # owes a warm sweep; finishing it must not silently consume
                # that debt.
                "warm_refined": int(resume_from.get("warm_refined") or 0),
                "warm_seeded": bool(resume_from.get("warm_seeded")),
                "resumed": True,
            })
        return job

    def nuisance_bounds_for(i):
        if bounds is None:
            return None
        return [list(b) if b is not None else None
                for b in (list(bounds[:i]) + list(bounds[i + 1:]))]

    def nuisance_se_for(i):
        """Wald SE of the nuisance parameters, in opt space, for parameter *i*.

        ``wald_se`` arrives in the optimizer's own space (the caller passes
        ``wald_se_opt``), which is the space the simplex is built in, so no
        transform is needed here. None when the Hessian gave nothing.
        """
        if wald_se is None:
            return None
        try:
            se = np.atleast_1d(np.asarray(wald_se, dtype=float))
        except (TypeError, ValueError):
            return None
        if se.size != n_params:
            return None
        return np.delete(se, i)

    # ── Pass 1: coarse grid ───────────────────────────────────────────────
    jobs = []
    meta = {}
    for i, name in enumerate(param_names):
        left, right, _b, is_log = _profile_grid_for(
            i, res_x, bounds, scales, wald_se, n_grid, range_factor, se_span,
            param_name=name, screen=screen, open_decades=open_decades,
            grid_spacing=grid_spacing,
        )
        meta[i] = {"is_log": is_log}
        nb = nuisance_bounds_for(i)
        for v in left + right:
            if ProfileCheckpointKey(v) in completed.get(name, {}):
                continue
            jobs.append(make_job(i, v, is_log, nb))

    n_cached = sum(len(v) for v in completed.values())
    if n_cached:
        print(f"\n[profile] resuming: {n_cached} point(s) already computed, "
              f"{len(jobs)} to run")
    print(f"\n[profile] pass 1: {len(jobs)} independent nuisance optimizations "
          f"across {n_params} parameter(s)")

    def record(res):
        res["dnll"] = (float(res["nll"]) - nll_at_optimum
                       if res.get("nll") is not None else float("nan"))
        # A warm-seeded probe counts as already continued; a cold grid point
        # does not, and pass 4 will pick it up.
        res.setdefault("warm_refined", 1 if res.get("warm_seeded") else 0)
        name = res["param_name"]
        key = ProfileCheckpointKey(res["x_fixed"])
        prev = completed.get(name, {}).get(key)
        keep = res
        # A planner restart (see Profile_plan) that ran to its end is counted on
        # the point, so a relaunch does not restart it again: the planner reads
        # the count to decide whether a value past the threshold can be trusted.
        finished_rerun = (str(res.get("pass_label", "")).endswith("rerun")
                          and res.get("status") == "ok"
                          and not res.get("interrupted"))
        if prev is not None and finished_rerun:
            res["reruns_tried"] = int(prev.get("reruns_tried") or 0) + 1
        # Two evaluations at the same fixed value are both upper bounds on the
        # profile, so the lower one is the better estimate. Nothing in passes 1,
        # 2 or 4 re-visits a point, but keeping the rule here means the store
        # can never be walked upward by a future caller that does.
        if prev is not None and not _profile_record_is_better(res, prev):
            # A resumed point is the one case where a non-improving result must
            # still be written: it carries how much of the point's allowance
            # has now been spent and whether the clock stopped it again.
            # Dropping it would resume the point forever against a budget that
            # never moves.
            if not (prev.get("interrupted") and res.get("status") == "ok"):
                if not finished_rerun:
                    return
                # A restart that did not lower the point: the value stands, but
                # the point has had its restart. Written as a tie, which the
                # store resolves to the later record.
                keep = dict(prev)
                keep["reruns_tried"] = res["reruns_tried"]
            else:
                keep = _carry_resume_state(dict(prev), res)
                if finished_rerun:
                    keep["reruns_tried"] = res["reruns_tried"]
        if checkpoint is not None and keep.get("status") == "ok":
            checkpoint.append(keep)
        completed.setdefault(name, {})[key] = keep

    # ── Extension rounds (used for pass 2 and again for pass 5) ───────────
    # One step per side per round, so each round is a single batch up to 2k
    # wide and the pool stays busy; rounds must be sequential because each step
    # begins where the previous one ended, both in position and in its warm
    # start. Sides drop out as they bracket, so a well-determined fit runs no
    # rounds at all and this pass costs nothing.
    #
    # *cap* is the total phase-4 steps allowed per side across all launches,
    # counted from the stored records so a resume continues the walk instead of
    # restarting it. Pass 5 raises it because pass 4 can lower a side back below
    # a threshold it had already reached.
    def extend_rounds(n_rounds, cap, tag, label):
        for _round in range(max(int(n_rounds), 0)):
            anchor_r, _where_r = profile_anchor_gap(completed)
            ext_jobs = _build_extension_jobs(
                param_names, completed, res_x, bounds, meta,
                nuisance_bounds_for, make_job, threshold, cap,
                growth=extend_growth, anchor=anchor_r,
            )
            if not ext_jobs:
                break
            print(f"\n[profile] {tag} (round {_round + 1}): stepping "
                  f"{len(ext_jobs)} side(s) further out to reach the threshold")
            nll_batch_profile(ext_jobs, on_result=record,
                              label=f"{label}{_round + 1}")

    # ── Refinement rounds (used for pass 3 and again for pass 5) ──────────
    # Each round is a single wide batch across every parameter and direction
    # that still needs work. Rounds are sequential because each probe depends on
    # the previous bracket, but every round is still ~2k wide, so the pool stays
    # busy. Doing all rounds here (rather than one per launch) means a completed
    # run resumes as a genuine no-op.
    #
    # *cap* is the total phase-2 probes allowed per side across all launches.
    # Pass 5 raises it so that lowering the curve in pass 4 can buy fresh probes
    # without the counter from pass 3 blocking them.
    #
    # ``n_refine`` can afford to be generous now that ``bracket_rtol`` gates
    # each probe: a side whose crossing is already located stops immediately and
    # spends nothing, so the allowance is only ever drawn on by the wide
    # brackets that need it -- typically the ones pass 2 opened up by stepping
    # several decades in a single jump. Before the gate existed, every extra
    # round was spent unconditionally, on sides that had nothing left to learn.
    def refine_rounds(n_rounds, cap, tag, label):
        for _round in range(max(int(n_rounds), 0)):
            # Re-anchor before bracketing. The threshold is a height above the
            # profile's own minimum, so the stepping rule and the CI reader must
            # measure from the same place -- when they did not, a -1.38 offset
            # made the walker bracket ~1.38 nats too early on one side and never
            # bracket at all on the other, which is how upper bounds came back
            # as None while the plotted curve had clearly crossed.
            anchor_r, _where_r = profile_anchor_gap(completed)
            refine_jobs = _build_refinement_jobs(
                param_names, completed, res_x, meta, nuisance_bounds_for,
                make_job, threshold, cap, anchor=anchor_r,
                bracket_rtol=bracket_rtol,
            )
            if not refine_jobs:
                break
            print(f"\n[profile] {tag} (round {_round + 1}): refining "
                  f"{len(refine_jobs)} threshold crossing(s)")
            nll_batch_profile(refine_jobs, on_result=record,
                              label=f"{label}{_round + 1}")

    # ── Passes 1-5 ────────────────────────────────────────────────────────
    # Run as one guarded unit because they share a single interruption: the
    # wall clock. Every point that landed is already in the store and in
    # ``completed`` by the time DeadlineReached unwinds, so being cut short
    # loses only the points that never started -- and the next launch rebuilds
    # this same frontier from the store and carries on from it. The reporting
    # below then runs either way, on whatever this launch did manage to reach.
    stopped_early = None
    warm_stats = {"n_attempted": 0, "n_improved": 0, "nats_recovered": 0.0,
                  "passes": 0}

    # ── Adaptive pass 1 ───────────────────────────────────────────────────
    # Replaces the fixed grid when ``adaptive_pass1`` is set. The pool is kept
    # at exactly ``n_workers`` points in flight, and every time one lands the
    # next is planned from all the records so far (see Profile_plan). The grid
    # points the other branch would have submitted up front are not built at
    # all in this mode.
    def run_adaptive_pass1():
        from pyantigen.engine.Profile_plan import plan_next_points
        for i in range(n_params):
            meta.setdefault(i, {"is_log": scales[i] == "log10"})
        attempted = set()
        seq = {"n": 0}
        workers = int(n_workers) if n_workers else max(1, 2 * n_params)

        def plan(n_free, in_flight):
            anchor_p, _w = profile_anchor_gap(completed)
            specs = plan_next_points(
                n_free, param_names=param_names, completed=completed,
                in_flight=in_flight, res_x=res_x, bounds=bounds, scales=scales,
                wald_se=wald_se, n_grid=n_grid, range_factor=range_factor,
                open_decades=open_decades, screen=screen,
                threshold=threshold, anchor=anchor_p, max_extend=max_extend,
                extend_growth=extend_growth, bracket_rtol=bracket_rtol,
                max_step_decades=max_step_decades, attempted=attempted,
                first_probe=first_probe)
            out = []
            for sp in specs:
                i = sp["i"]
                if sp.get("attempt_key") is not None:
                    attempted.add(sp["attempt_key"])
                seq["n"] += 1
                job = make_job(i, sp["x"], meta[i]["is_log"],
                               nuisance_bounds_for(i), phase=sp["phase"],
                               seed=sp["seed"],
                               pass_label=f"pass1-adaptive:{sp['kind']}")
                job["plan_seq"] = seq["n"]
                job["plan_tier"] = sp["tier"]
                out.append(job)
            if out:
                kinds = {}
                for sp in specs:
                    kinds[sp["kind"]] = kinds.get(sp["kind"], 0) + 1
                desc = ", ".join(f"{v} {k}" for k, v in kinds.items())
                print(f"[profile] pass 1 (adaptive): {len(out)} point(s) "
                      f"planned for {n_free} free of {workers} worker(s): "
                      f"{desc}", flush=True)
            return out

        n_cached = sum(len(v) for v in completed.values())
        if n_cached:
            print(f"\n[profile] resuming: {n_cached} point(s) already computed")
        print(f"\n[profile] pass 1 (adaptive): up to {workers} point(s) in "
              f"flight, each planned from every result so far, across "
              f"{n_params} parameter(s)")
        nll_batch_profile([], on_result=record, label="profile-pass1",
                          refill=plan)
    # ── Pass 0: drive unfinished points to completion ─────────────────────
    # Runs before any new grid point, and again after them. A point stopped
    # part-way is sunk cost that is worth nothing until it is finished, and its
    # value sits above the true profile by an unknown amount, so every pass
    # that reads dNLL is reading a wrong number until it is done. Depth before
    # breadth: finish what is started.
    #
    # Points are only ever unfinished here because an earlier launch's stop
    # time ended them (a preemption does not: a killed point resumes from its
    # own state file when its job is next dispatched, and never reaches the
    # store half done). This is a loop rather than a single batch so that a
    # point which still comes back unfinished -- a stop time that arrives
    # again -- is offered to the next turn instead of being left. The loop ends
    # when every point is finished or has spent its allowance, or when the
    # batch runs out of clock and raises.
    def _drain_signature():
        """What is unfinished, and how much each has spent.

        The loop's progress measure. Normally the wall clock ends the loop by
        raising out of the batch, but that only happens when there *is* a
        clock: an unfinished point with no deadline -- a stub, a misreporting
        worker -- would otherwise spin here for ever, doing no work and
        producing no output.
        """
        return {(name, ProfileCheckpointKey(rec["x_fixed"])):
                int(rec.get("nfev_total") or 0)
                for name, rec in unfinished_profile_points(completed)}

    # The same total allowance the worker enforces, computed here so the loop
    # below can stop re-queueing a spent point instead of dispatching a job to
    # be told it is spent.
    spend_cap = nuisance_option_budget(
        method, max(1, n_params - 1), optimizer_kwargs).get("maxfev")

    def drain_unfinished():
        rounds = 0
        while True:
            resume_jobs = _build_resume_jobs(param_names, completed, meta,
                                             nuisance_bounds_for, make_job,
                                             spend_cap=spend_cap)
            if not resume_jobs:
                return
            before = _drain_signature()
            rounds += 1
            print(f"\n[profile] pass 0 (round {rounds}): continuing "
                  f"{len(resume_jobs)} unfinished point(s)")
            nll_batch_profile(resume_jobs, on_result=record,
                              label=f"profile-resume{rounds}")
            if _drain_signature() == before:
                # A round that changed nothing will change nothing next time.
                print(f"[profile] pass 0: a round of {len(resume_jobs)} "
                      f"point(s) made no progress and spent nothing; stopping "
                      f"rather than repeating it.")
                return

    try:
        drain_unfinished()

        # ── Pass 1 ────────────────────────────────────────────────────────
        if adaptive_pass1:
            run_adaptive_pass1()
            drain_unfinished()
        elif jobs:
            # The coarse grid assembled above.
            nll_batch_profile(jobs, on_result=record, label="profile-pass1")
            # Anything a stop time cut short is carried on here rather than
            # left for the next launch.
            drain_unfinished()

        # Passes 2-5 all decide *where to spend the next point* by reading
        # dNLL off the points already stored. While any point is unfinished its
        # dNLL is too high, and too high is the damaging direction: a side
        # looks like it has crossed the threshold when it has not, extension
        # stops early, refinement brackets in the wrong place, and every
        # interval comes out too narrow. Holding these passes costs a relaunch;
        # running them on provisional numbers costs the answer.
        unfinished = unfinished_profile_points(completed)
        if unfinished:
            print(f"\n[profile] holding passes 2-5: {len(unfinished)} point(s) "
                  f"are still unfinished, and their dNLL is an upper bound "
                  f"rather than a value.")
            print(f"    Extension and refinement would read those numbers to "
                  f"decide where to step next and would step the wrong way. "
                  f"Relaunch to keep going.")
        else:
            # ── Pass 2: walk sides that fell short of the threshold outward ─
            extend_rounds(max_extend, max_extend, "pass 2", "profile-extend")

            # ── Pass 3: refine inside whatever bracket now exists ─────────
            refine_rounds(n_refine, n_refine, "pass 3", "profile-refine")

            # ── Pass 4: warm-started continuation ─────────────────────────
            anchor_w, _where_w = profile_anchor_gap(completed)
            warm_stats = _run_warm_passes(
                nll_batch_profile, completed, param_names, res_x, meta,
                make_job, nuisance_bounds_for, nll_at_optimum, checkpoint,
                warm_passes, threshold=threshold, anchor=anchor_w,
            )

            # ── Pass 5: re-extend and re-bracket, pass 4 moved the curve ──
            if warm_stats.get("n_improved"):
                extend_rounds(max_extend, 2 * max_extend, "pass 5",
                              "profile-reextend")
                refine_rounds(n_refine, 2 * n_refine, "pass 5",
                              "profile-rebracket")

            # Extension, refinement and warm points can be cut short by a stop
            # time like any other, so finish any they left part-way rather than
            # reporting a curve built partly from upper bounds.
            drain_unfinished()
    except DeadlineReached as exc:
        stopped_early = exc
        print(f"\n[profile] stopping early: {exc}.")
        print(f"    This is the expected way a link ends on a preemptible "
              f"queue, not a failure. Every point computed is checkpointed; "
              f"relaunch the same command to continue from here.")

    anchor, where = profile_anchor_gap(completed)
    if anchor < -1e-3:
        pname, xval, _nx = where if where else ("?", float("nan"), None)
        print()
        print(f"*** WARNING: the profile found a point {abs(anchor):.4g} nats better "
              f"than the reported optimum ({pname} = {xval:.6g}).")
        print(f"    With a single shared objective this means the FIT did not "
              f"converge — not that two objectives disagree.")
        print(f"    Traces below are re-anchored on that minimum so the 1.9207 "
              f"threshold stays meaningful, but the reported parameters are not "
              f"the MLE. Refit from the improving point before quoting them.")
        print()

    convergence = profile_convergence_report(param_names, completed)
    convergence["warm"] = warm_stats
    convergence["reach"] = profile_reach_report(
        param_names, completed, res_x, bounds, threshold, anchor=anchor)
    # Whether the traces below are the finished profile or a snapshot of one
    # still being built. Every consumer that quotes an interval needs to be
    # able to tell the difference: a side that has not reached the threshold
    # because the clock ran out looks identical to one that is genuinely
    # unbounded, and only this flag separates them.
    still_unfinished = unfinished_profile_points(completed)
    convergence["n_unfinished"] = len(still_unfinished)
    convergence["n_not_started"] = (
        stopped_early.n_remaining if stopped_early is not None else 0)
    convergence["incomplete"] = bool(still_unfinished) or stopped_early is not None
    # Rides into opt["stats"]["profile_convergence"] and from there into the
    # results snapshot, so the restart point is recorded rather than only
    # printed once and lost with the log.
    convergence["better_point"] = _better_point_record(
        param_names, res_x, meta, anchor, where, nll_at_optimum)
    _print_profile_convergence(convergence)
    _print_profile_reach(convergence["reach"])
    if shadow_stop_rules:
        try:
            from pyantigen.engine.Stop_rules import (
                format_shadow_summary, shadow_summary)
            cfg = (dict(shadow_stop_rules)
                   if isinstance(shadow_stop_rules, dict) else {})
            cfg.setdefault("threshold", float(threshold))
            text = format_shadow_summary(shadow_summary(
                [r for pts in completed.values() for r in pts.values()],
                nll_at_optimum, cfg))
            if text:
                print(f"\n{text}", flush=True)
        except Exception as exc:        # reporting must never end a run
            print(f"[profile] shadow stop rules: summary failed ({exc})",
                  flush=True)
    if convergence["incomplete"]:
        parts = []
        if still_unfinished:
            parts.append(f"{len(still_unfinished)} point(s) mid-optimization")
        if convergence["n_not_started"]:
            parts.append(f"{convergence['n_not_started']} point(s) not started")
        if not parts:
            parts.append("the clock stopped before every side was planned")
        print(f"\n[profile] INCOMPLETE: {' and '.join(parts)}. Every interval "
              f"below is provisional and, where a side is still unfinished, "
              f"too narrow rather than too wide. Relaunch the same command to "
              f"continue; nothing computed is repeated.")
    else:
        # Deliberately greppable, and the counterpart of the INCOMPLETE line:
        # a chain of links needs one grep to answer "is it done yet".
        print(f"\n[profile] COMPLETE: every point converged or spent its "
              f"allowance; relaunching is a no-op.")

    traces = _assemble_profile_traces(param_names, completed, res_x, meta,
                                      anchor=anchor)
    return traces, anchor, where, convergence


def run_protocol_profile(nll_batch_profile, res_x, nll_at_optimum, param_names, bounds, scales, method,
                         optimizer_kwargs, wald_se, checkpoint, threshold, budget=None, n_workers=None,
                         store_dir=None, recheck=False):
    """The profile through :mod:`pyantigen.engine.Profile` (curvature walk, crossing fill) on the Nelder-Mead worker.

    Every side (parameter, direction) is walked in its own thread, one job at a time, so up to ``2k`` points are in
    flight in the pool; each point is a whole nuisance optimization, so this is the ``RoadRunnerSolver`` run under
    exactly the stepping the LM/AMICI route uses. Resumable: the walk files and the worker's per-point state survive a
    kill. Returns what :func:`run_parallel_profile` returns.
    """
    from concurrent.futures import ThreadPoolExecutor
    from pyantigen.engine import Profile as PR
    from pyantigen.engine.Deadline import DeadlineReached
    from pyantigen.engine.Profile_lm import OutOfTime
    from pyantigen.engine.Profile_record import RoadRunnerSolver

    k_all = len(param_names)
    lb = np.array([(-np.inf if b is None or b[0] is None else b[0]) for b in bounds], float) \
        if bounds is not None else np.full(k_all, -np.inf)
    ub = np.array([(np.inf if b is None or b[1] is None else b[1]) for b in bounds], float) \
        if bounds is not None else np.full(k_all, np.inf)
    completed = checkpoint.load(param_names) if checkpoint is not None else {n: {} for n in param_names}
    for pts in completed.values():
        for r in pts.values():
            nll = r.get("nll")
            r["dnll"] = float(nll) - nll_at_optimum if nll is not None else float("nan")
    meta = {i: {"is_log": scales[i] == "log10"} for i in range(k_all)}
    lock = threading.Lock()
    run_state = {"stopped": False}

    def nb_for(i):
        return None if bounds is None else [list(b) if b is not None else None
                                            for b in (list(bounds[:i]) + list(bounds[i + 1:]))]

    def run_job(job):
        try:
            res = nll_batch_profile([job])[0]
        except DeadlineReached:
            raise OutOfTime
        res["dnll"] = float(res["nll"]) - nll_at_optimum if res.get("nll") is not None else float("nan")
        with lock:
            key = ProfileCheckpointKey(res["x_fixed"])
            prev = completed.get(res["param_name"], {}).get(key)
            if prev is None or _profile_record_is_better(res, prev):
                if checkpoint is not None and res.get("status") == "ok" and not res.get("interrupted"):
                    checkpoint.append(res)
                completed.setdefault(res["param_name"], {})[key] = res
        return res

    nmax = int((optimizer_kwargs.get("options") or {}).get("maxfev") or 1500) if optimizer_kwargs else 1500
    st = PR.WalkSettings(point_max_evals=nmax)
    sd = None if wald_se is None else np.asarray(wald_se, float)
    sides = [(i, d) for i in range(k_all) for d in (+1, -1)]
    store_dir = store_dir or (os.path.join(checkpoint.dir, "walk") if getattr(checkpoint, "dir", None) else None)

    def one(side):
        i, d = side
        solver = RoadRunnerSolver(run_job, scales, bounds=bounds, method=method, optimizer_kwargs=optimizer_kwargs)
        pr = PR.ProfileProblem(
            names=list(param_names), lb=lb, ub=ub, best_x=np.asarray(res_x, float), anchor_nll=float(nll_at_optimum),
            solver=solver, best_value=lambda j: 10.0 ** res_x[j] if scales[j] == "log10" else float(res_x[j]),
            sd_first=sd)
        tag = f"{i}_{'up' if d > 0 else 'down'}"
        store = PR.JsonlStore(store_dir, tag) if store_dir else PR.MemoryStore()
        say = lambda m: print(f"  [walk {tag}] {m}", flush=True)
        pts, why = PR.walk(pr, i, d, st, store, None, say)
        if why is None:
            return False
        if PR.fill(pr, i, d, st, store, None, say) is None and store.done("fill") is None:
            return False
        if recheck:
            PR.recheck(pr, i, d, st, store, None, say)
        return True

    print(f"\n[profile] protocol walk: {len(sides)} side(s), up to {min(len(sides), n_workers or len(sides))} in flight",
          flush=True)
    ex = ThreadPoolExecutor(max_workers=max(1, min(len(sides), n_workers or len(sides))))
    try:
        finished = list(ex.map(one, sides))
    except BaseException:
        # A broken worker pool (a killed worker) fails every side; do not wait for the others, and let the caller see it.
        ex.shutdown(wait=False, cancel_futures=True)
        print("\n[profile] a side failed (worker pool broken?); the walk stores are kept. Relaunch to resume.", flush=True)
        raise
    ex.shutdown()

    return _report_protocol_profile(param_names, completed, finished, res_x, meta, bounds, threshold, nll_at_optimum)


def _run_amici_profile_stage(res_x, param_names, bounds, scales, optimizer_kwargs, *, models, replicates, groups,
                             x0_lin, bounds_lin, model_text, paths, run_id, checkpoint_enabled=True, fixed_sigmas=None,
                             recheck=False, side=None, fit_method=None):
    """The profile stage on AMICI (:mod:`pyantigen.engine.Profile_amici`): walk, fill and recheck with the LM solver.

    *side* is None for every side in turn, or ``(k, direction)`` for one (a Slurm array task). The files live in the
    run's checkpoint directory under ``amici/``, so the same command relaunched continues. Returns what
    :func:`run_parallel_profile` returns, built from every side's files.
    """
    from pyantigen.engine import Profile_amici as PA
    from pyantigen.engine.Analytic_gradient import build_gradient
    from pyantigen.engine.Deadline import RunBudget, resolve_deadline
    from pyantigen.engine.Profile_checkpoint import (
        ProfileCheckpoint, default_run_id, solver_fingerprint, spec_fingerprint,
    )

    _clamped = _clamped_observables(groups, replicates)
    if _clamped:
        raise RuntimeError(
            f"the AMICI profile does not support clamped concentrated sigmas: {len(_clamped)} observable(s) declare "
            f"sigma_bounds (first: {_clamped[0]!r}). Its objective is the residual form f = const + 0.5 r.r, which needs "
            "every sigma known; a clamped sigma is re-estimated at every point. Profile these on the default route, or "
            "declare the sigmas.")
    if sigma_floor_mode() != "fixed":
        raise RuntimeError("the AMICI profile needs sigma_floor='fixed' (PYANTIGEN_SIGMA_FLOOR=fixed): its objective is "
                           "the residual form f = const + 0.5 r.r, which needs every sigma known")
    model_hash, spec_hash = spec_fingerprint(param_names, res_x, groups, scales, model_text, fixed_sigmas=fixed_sigmas,
                                             solver_hash=solver_fingerprint(replicates), include_optimum=False)
    import hashlib as _hl
    from pyantigen.engine.Profile_checkpoint import _stable_key
    _h = lambda obj: _hl.sha256(repr(obj).encode()).hexdigest()[:6]
    print("[profile] fingerprint parts: model " + model_hash[:8] + ", spec " + spec_hash[:8]
          + ", sigmas " + _h(sorted((_stable_key(k), round(float(v), 12)) for k, v in (fixed_sigmas or {}).items()))
          + ", solver " + str(solver_fingerprint(replicates))[:6] + ", params " + _h(list(param_names))
          + ", scales " + _h(list(scales)) + ", groups " + _h(sorted(groups.keys())))
    run_id = default_run_id(run_id, model_hash, spec_hash)
    root = paths.get("plot_path") if checkpoint_enabled else None
    ckpt = ProfileCheckpoint(root, run_id, model_hash, spec_hash, enabled=bool(root))
    if not ckpt.dir:
        raise RuntimeError("the AMICI profile keeps its points in files and needs checkpointing on (a plot_path)")
    store_dir = os.path.join(ckpt.dir, "amici")
    print(f"\n[profile] AMICI route, checkpointing to {store_dir}")
    PA.check_anchor(store_dir, res_x, fit_method=fit_method)
    budget = RunBudget(deadline=resolve_deadline())
    print(f"[profile] {budget.describe()}")
    # The spec's ``standard["profile_walk"]``: any WalkSettings field by name ({"first_hop_max": 0.15, "plateau_window": 20}); the environment overrides it.
    mode, settings = PA.settings_from_env(declared=(optimizer_kwargs or {}).get("profile_walk"))
    # The spec's ``standard["profile_no_widen"]``: bounds the walk must not widen ("name", "name:lower", "name:upper"), added to the environment's.
    declared = [str(v) for v in ((optimizer_kwargs or {}).get("profile_no_widen") or [])]
    settings.no_widen = tuple(dict.fromkeys(list(settings.no_widen) + declared))
    if settings.no_widen:
        print(f"[profile] bounds that are never widened: {', '.join(settings.no_widen)}")
    provider = None
    if mode != "collect":                    # a collect run evaluates nothing, so it does not load the AMICI models
        kw = dict(optimizer_kwargs or {})
        kw.setdefault("analytic_gradient", True)
        provider = build_gradient(kw, models=models, replicates=replicates, groups=groups, param_names=param_names,
                                  scales=scales, x0_lin=x0_lin, bounds_lin=bounds_lin, model_text=model_text, paths=paths)
    if os.environ.get("PYANTIGEN_PREDICT_EXACT_ACTIVE"):
        # --predict exact: the exact prediction profile likelihood (Prediction_exact) takes the place of the walk, on the profile's anchor and frozen floors
        if provider is None:
            raise RuntimeError("--predict exact evaluates the model: it cannot run with the profile mode 'collect'")
        from pyantigen.engine import Prediction_exact as PX
        PX.run_in_profile_stage(provider, param_names, bounds, scales, res_x, store_dir, fit_method=fit_method, log=lambda m: print(m, flush=True))
        print("\n[exact] stage finished; no profile side is walked under --predict exact.", flush=True)
        import sys as _sys
        _sys.exit(0)
    print(f"[profile] mode {mode}" + (f", pins {list(settings.pins)}" if mode == "pins" else ""))
    out = PA.run(provider, param_names, bounds, scales, res_x, store_dir, side=side, recheck=recheck, budget=budget,
                 settings=settings, mode=mode, fit_method=fit_method, log=lambda m: print(m, flush=True))
    if mode in ("fim", "collect") and paths.get("plot_path"):
        from pyantigen.engine import Fim_plot
        Fim_plot.save_for_stage(store_dir, paths["plot_path"], paths.get("MODEL_NAME", ""), run_id,
                                log=lambda m: print(m, flush=True))
    if mode == "fim":
        print("\n[profile] mode fim: the Fisher information is written; no side was walked, so the report below is empty "
              "and 'INCOMPLETE' only means that.", flush=True)
    completed = PA.completed_from_store(store_dir, param_names, scales, ProfileCheckpointKey, mode=mode)
    finished = PA.sides_finished(store_dir, param_names, recheck=recheck, mode=mode, backfill_points=settings.backfill_points)
    todo = PA.unfinished_tasks(finished, len(param_names))
    PA.write_unfinished(store_dir, todo)
    if todo:
        print(f"[profile] {len(todo)} side(s) unfinished; relaunch with --array={','.join(map(str, todo))} "
              f"(also in {os.path.join(store_dir, 'unfinished.txt')})", flush=True)
    meta = {i: {"is_log": scales[i] == "log10"} for i in range(len(param_names))}
    traces, anchor, where, convergence = _report_protocol_profile(
        param_names, completed, finished, res_x, meta, bounds, _PROFILE_THRESHOLD, out["anchor"])
    convergence["backend"] = "amici"
    convergence["floors"] = out["floors"]
    # what Profile_plot draws: every point with its verdict, on the optimizer scale, measured from the profile's own minimum
    convergence["scales"] = list(scales)
    convergence["points"] = {n: [[float(r["x_fixed"]), float(r["dnll"]) - anchor, bool(r.get("converged"))]
                                 for r in pts.values() if r.get("dnll") is not None and np.isfinite(r["dnll"])]
                             for n, pts in completed.items()}
    sides = PA.side_report(PA.read_sides(store_dir, param_names, mode=mode), param_names, bounds)
    convergence["sides"] = {n: {k: {**v, "needs_wider": {a: list(b) for a, b in v["needs_wider"].items()}, "limit": None
                                    if v["limit"] is None else float(v["limit"])} for k, v in d.items()} for n, d in sides.items()}
    lines = PA.format_side_report(sides)
    print("\n[profile] sides: " + ("all crossed inside the declared box." if not lines else "") , flush=True)
    for line in lines:
        print(line, flush=True)
    return traces, anchor, where, convergence


def _report_protocol_profile(param_names, completed, finished, res_x, meta, bounds, threshold, nll_at_optimum):
    """Traces, anchor gap and the convergence report of a walk-protocol profile, whichever solver produced the points.

    *completed* is the legacy ``{param: {ProfileCheckpointKey: raw point}}`` dict, *finished* one flag per side.
    """
    anchor, where = profile_anchor_gap(completed)
    convergence = profile_convergence_report(param_names, completed)
    convergence["warm"] = {}
    convergence["reach"] = profile_reach_report(param_names, completed, res_x, bounds, threshold, anchor=anchor)
    still = unfinished_profile_points(completed)
    convergence["n_unfinished"] = len(still)
    convergence["n_not_started"] = sum(1 for f in finished if not f)
    convergence["incomplete"] = bool(still) or not all(finished)
    convergence["protocol"] = "walk"
    convergence["better_point"] = _better_point_record(param_names, res_x, meta, anchor, where, nll_at_optimum)
    _print_profile_convergence(convergence)
    _print_profile_reach(convergence["reach"])
    if convergence["incomplete"]:
        print("\n[profile] INCOMPLETE: the clock stopped before every side finished. Relaunch the same command to continue.")
    else:
        print("\n[profile] COMPLETE: every side walked and filled; relaunching is a no-op.")
    return _assemble_profile_traces(param_names, completed, res_x, meta, anchor=anchor), anchor, where, convergence


def _nll_gain(prev, res):
    """How many nats *res* recovered relative to *prev*, or 0 if not comparable."""
    try:
        gain = float(prev.get("nll")) - float(res.get("nll"))
    except (TypeError, ValueError):
        return 0.0
    return gain if np.isfinite(gain) else 0.0


def _warm_chain(completed, name, p_opt, sign):
    """Points on one side of the optimum, ordered outward from it.

    Ordering by distance from the optimum is what makes continuation possible:
    consecutive points are close together, so each one's nuisance minimum is a
    short step from the previous one's. Refinement probes sit between grid
    points and extension steps sit beyond them; both are picked up here in their
    natural place, so the chain stays a single ordered walk outward.
    """
    return _side_points(completed, name, p_opt, sign)


_WARM_KEEP_FACTOR = 10.0


def _warm_chain_relevant(pts, threshold, anchor, keep_factor=_WARM_KEEP_FACTOR):
    """Trim a chain to the points that can still move the confidence bound.

    ``_extract_profile_ci`` reads the interval at the *first* point on a side
    whose dNLL exceeds the threshold. Everything beyond that sits in the tail
    and cannot change the answer: lowering a point from dNLL 213 to dNLL 180,
    which is the kind of number the outer extension steps reach, moves no bound
    and closes no interval. Re-running those costs exactly as much as re-running
    the points at the crossing, because the budget is per point.

    So the chain is cut at the first point that is both past an established
    crossing and above ``keep_factor`` times the threshold. The margin is
    deliberately generous -- ten times the threshold, so a point has to be more
    than 17 nats clear of the crossing to be dropped -- because the warm pass
    exists to lower points and a cut that could strand the crossing outside the
    refined region would defeat it. For scale, the largest total the warm pass
    has ever recovered across a whole 15-parameter run is 785 nats over 175
    points, and that was from cold starts with no explicit simplex.

    The cut is a prefix, not a filter: continuation needs a contiguous walk, so
    a point is never dropped from the middle of a chain.
    """
    limit = float(keep_factor) * float(threshold)
    crossed = False
    for idx, rec in enumerate(pts):
        d = rec.get("dnll")
        if d is None or not np.isfinite(d):
            continue
        d = float(d) - anchor
        if crossed and d > limit:
            return pts[:idx]
        if d > threshold:
            crossed = True
    return pts


def _run_warm_passes(nll_batch_profile, completed, param_names, res_x, meta,
                     make_job, nuisance_bounds_for, nll_at_optimum, checkpoint,
                     warm_passes, threshold=_PROFILE_THRESHOLD, anchor=0.0):
    """Re-run every profile point warm-started from its inner neighbour.

    This is where the profile's accuracy comes from. A cold nuisance
    minimization has to travel the whole curved path from the MLE to the
    nuisance minimum at the fixed value; a warm one travels only the gap to its
    neighbour. Same budget, a fraction of the distance.

    Each step inherits its neighbour's simplex as well as its solution. Without
    that the start point is warm but the search around it is not: scipy rebuilds
    an axis-aligned simplex scaled to 5% of each coordinate's value, which
    discards the valley orientation the neighbour had just finished learning and
    is, on these log10-fitted parameters, one to three orders of magnitude wider
    than the step being taken. See _warm_simplex.

    Safe by construction: both the cold and the warm evaluation are evaluations
    of the same function at the same fixed value, so both are upper bounds on
    the true profile and keeping the lower one can only lower the curve. A lower
    curve can only push the threshold crossing outward, so an interval can widen
    but never narrow. There is no configuration in which this pass makes the
    answer worse -- if it changes nothing, the cold starts were good enough.

    Chains (one parameter, one direction) are mutually independent and are
    advanced in lockstep, so each batch is ``2k`` wide and the existing pool and
    worker are used unchanged.
    """
    stats_out = {"n_attempted": 0, "n_improved": 0, "nats_recovered": 0.0,
                 "passes": 0}
    if warm_passes is None or int(warm_passes) <= 0:
        return stats_out

    for sweep in range(int(warm_passes)):
        chains = {}
        for i, name in enumerate(param_names):
            for sign in (-1, +1):
                pts = _warm_chain_relevant(
                    _warm_chain(completed, name, res_x[i], sign),
                    threshold, anchor)
                # Resume guard: a point already warm-refined in this sweep must
                # not be redone, or every relaunch would repeat the whole pass.
                if not pts or all(int(r.get("warm_refined", 0)) > sweep
                                  for r in pts):
                    continue
                chains[(i, sign)] = pts
        if not chains:
            break

        stats_out["passes"] += 1
        max_len = max(len(p) for p in chains.values())
        # Every chain starts at the MLE: its first point is the one nearest the
        # optimum, so the MLE genuinely is its inner neighbour. Held as a
        # record rather than a bare vector so each step can hand the next one
        # its simplex as well as its solution; the MLE has no simplex of its
        # own, so the first step of each chain is the one place scipy still
        # builds the initial simplex itself.
        seeds = {k: {"nuisance_x": np.delete(res_x, k[0]).tolist(),
                     "x_fixed": float(res_x[k[0]])}
                 for k in chains}

        print(f"\n[profile] pass 4 (sweep {sweep + 1}): warm-started "
              f"continuation over {len(chains)} chain(s), up to {max_len} "
              f"step(s) each")

        def record_warm(res):
            """Keep the lower of the warm and cold evaluations, and mark the
            point warm-refined either way so a resume does not redo it."""
            res["dnll"] = (float(res["nll"]) - nll_at_optimum
                           if res.get("nll") is not None else float("nan"))
            name = res["param_name"]
            key = ProfileCheckpointKey(res["x_fixed"])
            prev = completed.get(name, {}).get(key)

            stats_out["n_attempted"] += 1
            keep = res
            gain = 0.0
            if prev is not None:
                if _profile_record_is_better(res, prev):
                    gain = _nll_gain(prev, res)
                    if gain > 0:
                        stats_out["n_improved"] += 1
                        stats_out["nats_recovered"] += gain
                else:
                    # The warm job may itself have been stopped by the clock,
                    # so its spend and its optimizer state travel onto the
                    # record even when its value lost.
                    keep = _carry_resume_state(dict(prev), res)
                # phase records *why* a point exists (grid point vs bracket
                # probe) and is counted by the refinement budget, so it must
                # survive a warm re-run regardless of which value won.
                keep["phase"] = prev.get("phase", res.get("phase", 1))
                if prev.get("reruns_tried"):
                    keep["reruns_tried"] = prev["reruns_tried"]
            keep["warm_refined"] = int(
                (prev or {}).get("warm_refined", 0)) + 1
            # How much re-running this point warm actually lowered it. This is
            # the only direct measurement of the bias in the point's earlier
            # value, and it is what the report should judge a capped point on:
            # hitting the evaluation cap says nothing on its own, since a point
            # can stop on the cap having long since reached the minimum. A
            # point that moved is one whose earlier dNLL was too high.
            keep["warm_gain"] = max(float((prev or {}).get("warm_gain", 0.0)),
                                    float(max(gain, 0.0)))

            if checkpoint is not None and keep.get("status") == "ok":
                checkpoint.append(keep)
            completed.setdefault(name, {})[key] = keep

            # Seed the next step from whichever record we kept, not blindly
            # from the warm one: if the cold evaluation was better, its
            # location -- and its simplex -- are the better thing to continue
            # from.
            k = (int(res["param_idx"]), int(res["direction"]))
            if k in seeds and keep.get("nuisance_x"):
                seeds[k] = keep

        for step in range(max_len):
            jobs = []
            for (i, sign), pts in chains.items():
                if step >= len(pts):
                    continue
                jobs.append(make_job(
                    i, pts[step]["x_fixed"], meta[i]["is_log"],
                    nuisance_bounds_for(i), phase=3, direction=sign,
                    seed=seeds[(i, sign)],
                ))
            if jobs:
                nll_batch_profile(jobs, on_result=record_warm,
                                  label=f"profile-warm{sweep + 1}.{step + 1}")

    if stats_out["n_attempted"]:
        print(f"\n[profile] pass 4: {stats_out['n_improved']} of "
              f"{stats_out['n_attempted']} point(s) improved, "
              f"{stats_out['nats_recovered']:.4g} nats recovered in total")
        if stats_out["n_improved"]:
            print(f"    Every improvement lowers the profile, so the intervals "
                  f"below are wider than the cold-started grid alone would "
                  f"give. That difference was bias, not noise.")
    return stats_out


def _bracket_is_tight(x_in, x_out, p_opt, is_log, rtol):
    """Whether the crossing is already located closely enough to stop probing.

    Expressed as a relative precision on the confidence bound itself, so the
    same number means the same thing on a log10-scaled parameter and a linear
    one.

    The profile exists to answer whether a parameter is identifiable and roughly
    where its bound lies, not to pin that bound to five significant figures. One
    Lecanemab run spent all four of its probes moving a crossing from 0.017920
    to 0.017911 -- 0.05%, on an interval whose own half-width is 25% -- while the
    upper side of the same parameter sat at dNLL 1.05 and never got a single
    evaluation. Stopping at a relative width is what frees that budget for the
    sides that have no answer yet.
    """
    if rtol is None or rtol <= 0:
        return False
    if is_log:
        return 10.0 ** abs(x_out - x_in) - 1.0 <= rtol
    if x_in > 0 and x_out > 0:
        return abs(x_out / x_in - 1.0) <= rtol
    scale = max(abs(x_in - p_opt), abs(x_out - p_opt))
    return scale > 0 and abs(x_out - x_in) / scale <= rtol


def _build_refinement_jobs(param_names, completed, res_x, meta,
                           nuisance_bounds_for, make_job, threshold, n_refine,
                           anchor=0.0, bracket_rtol=0.0):
    """Probes at the predicted threshold crossing for each parameter/direction.

    *anchor* is the common profile minimum; every stored dNLL is measured from
    it here so bracketing uses the same reference the CI extraction will.

    Each probe is warm-started from the inner end of its bracket -- the nearest
    completed point on the same side -- taking both its nuisance solution and
    its simplex. A probe sits
    exactly where the interval is read, so a cold-started one is the most
    damaging point on the whole curve: it stalls high, and because
    ``_extract_profile_ci`` stops at the *first* point above the threshold, a
    single inflated probe truncates the interval there regardless of how good
    the surrounding grid is. Seeding from the bracket's inner point costs
    nothing and keeps the curve monotone.
    """
    jobs = []
    for i, name in enumerate(param_names):
        pts = sorted(completed.get(name, {}).values(), key=lambda r: r["x_fixed"])
        if not pts:
            continue
        is_log = meta[i]["is_log"]
        nb = nuisance_bounds_for(i)
        p_opt = res_x[i]
        for sign in (-1, +1):
            side = [r for r in pts
                    if (r["x_fixed"] < p_opt if sign < 0 else r["x_fixed"] > p_opt)]
            # n_refine caps the total refinement per side across all launches,
            # so resuming a finished run is a no-op rather than adding a probe
            # every time.
            n_done = sum(1 for r in side
                         if int(r.get("phase", 1)) == 2
                         and int(r.get("direction", 0)) == sign)
            if n_done >= n_refine:
                continue
            side.sort(key=lambda r: abs(r["x_fixed"] - p_opt))
            # inner_rec stays None while the bracket's inner end is the optimum
            # itself, which is exactly when a cold start (from the MLE) is the
            # right seed anyway.
            inner_x, inner_d, inner_rec = p_opt, 0.0 - anchor, None
            for r in side:
                d = r.get("dnll")
                if d is None or not np.isfinite(d):
                    continue
                d = d - anchor
                if d > threshold:
                    # Bracket found: probe the predicted crossing. One probe per
                    # launch keeps pass 2 a single wide batch -- iterating here
                    # would serialize what we just made parallel.
                    r_in, r_out = np.sqrt(max(inner_d, 0.0)), np.sqrt(d)
                    x_in, x_out = inner_x, r["x_fixed"]
                    if _bracket_is_tight(x_in, x_out, p_opt, is_log,
                                         bracket_rtol):
                        break
                    if r_out > r_in + 1e-12:
                        frac = (np.sqrt(threshold) - r_in) / (r_out - r_in)
                        frac = min(max(frac, 0.05), 0.95)
                    else:
                        frac = 0.5
                    x_probe = x_in + frac * (x_out - x_in)
                    if ProfileCheckpointKey(x_probe) not in completed.get(name, {}):
                        jobs.append(
                            make_job(i, x_probe, is_log, nb, phase=2,
                                     direction=sign, seed=inner_rec)
                        )
                    break
                inner_x, inner_d = r["x_fixed"], d
                if r.get("nuisance_x"):
                    inner_rec = r
    return jobs


def profile_reach_report(param_names, completed, res_x, bounds, threshold,
                         anchor=0.0):
    """Per parameter and side: did the profile cross, stop at a bound, or run out?

    "No confidence bound" used to be one undifferentiated outcome, and it hid
    the only distinction that tells the user what to do next. A side that walked
    all the way to its declared parameter bound without dNLL reaching 1.9207 has
    given a real answer -- the parameter is not identifiable anywhere it is
    allowed to go, and the fix is to widen the bound if wider values are
    physical, or to drop the parameter. A side that merely used up its extension
    budget has given no answer at all, and the fix is more budget. Reporting both
    as "open -- raise profile_se_span" sent the user to re-run for the first case,
    where re-running with a wider span changes nothing.
    """
    out = {}
    for i, name in enumerate(param_names):
        p_opt = res_x[i]
        lb, ub = _param_bounds(bounds, i)
        sides = {}
        for sign, key in ((-1, "lower"), (+1, "upper")):
            side = [r for r in _side_points(completed, name, p_opt, sign)
                    if r.get("dnll") is not None and np.isfinite(r["dnll"])]
            if not side:
                sides[key] = {"state": "empty", "reach": None, "max_dnll": None,
                              "at_bound": False}
                continue
            outer = side[-1]
            bound = lb if sign < 0 else ub
            at_bound = _at_bound(outer["x_fixed"], bound, sign)
            if _side_has_crossed(side, threshold, anchor):
                state = "crossed"
            else:
                state = "bound" if at_bound else "budget"
            sides[key] = {
                "state": state,
                "reach": float(outer.get("x_fixed_linear", outer["x_fixed"])),
                "max_dnll": float(max(r["dnll"] for r in side) - anchor),
                "at_bound": bool(at_bound),
            }
        out[name] = sides
    return out


def _print_profile_reach(reach):
    """Say which sides never reached the threshold, and why."""
    stalled = []
    for name, sides in reach.items():
        for key, d in sides.items():
            if d["state"] in ("budget", "bound"):
                stalled.append((name, key, d))
    if not stalled:
        return
    print(f"\n[profile] {len(stalled)} side(s) never reached the 1.9207 threshold:")
    for name, key, d in stalled[:20]:
        why = ("reached the parameter bound" if d["state"] == "bound"
               else "ran out of extension steps")
        print(f"    {name} ({key}): {why} at {d['reach']:.6g}, "
              f"highest dNLL {d['max_dnll']:.4g}")
    if len(stalled) > 20:
        print(f"    ... and {len(stalled) - 20} more")
    if any(d["state"] == "bound" for _n, _k, d in stalled):
        print("    A side stopped at its bound is an answer: the parameter is "
              "not identifiable anywhere it is allowed to go. Widen that "
              "parameter's bound only if wider values are physical.")
    if any(d["state"] == "budget" for _n, _k, d in stalled):
        print("    A side that ran out of steps is not an answer. Raise "
              "profile_max_extend (or profile_se_span) and re-run; the "
              "checkpoint keeps the points already computed.")


def profile_convergence_report(param_names, completed):
    """How many profile points stopped on the optimizer cap, in total and per
    parameter.

    Points restored from a checkpoint written before convergence was recorded
    carry no ``converged`` key. They are counted as *unknown*, not as converged:
    giving a clean bill of health to points whose convergence was never measured
    would defeat the point of measuring it.
    """
    per_param = {}
    n_total = n_bad = n_unknown = n_running = n_stalled_total = 0
    for name in param_names:
        total = bad = unknown = running = stalled = 0
        # The largest amount the warm pass lowered any point, and the largest
        # among the points that are near enough to the threshold to set the
        # bound. The second is the one that matters: a 40-nat drop out in the
        # tail moves nothing, a 0.5-nat drop at the crossing moves the bound.
        gain_max = gain_near = 0.0
        n_warm = 0
        for r in completed.get(name, {}).values():
            total += 1
            g = r.get("warm_gain")
            if g is not None and np.isfinite(g):
                n_warm += 1
                gain_max = max(gain_max, float(g))
                d = r.get("dnll")
                if (d is not None and np.isfinite(d)
                        and abs(float(d)) <= 2.0 * _PROFILE_THRESHOLD):
                    gain_near = max(gain_near, float(g))
            if r.get("interrupted"):
                # Stopped by the wall clock with its state saved, not by the
                # optimizer giving up. Counting these as capped would report
                # every point of a preempted link as an optimizer failure and
                # warn that every interval is too narrow, when the honest
                # answer is that the work is simply not finished yet.
                running += 1
            elif "converged" not in r:
                unknown += 1
            elif not r["converged"]:
                if r.get("stalled"):
                    # the solver gave up at a stationary point it could not certify (projected gradient under STALL_PG nats): not an unfinished fit
                    stalled += 1
                else:
                    bad += 1
        per_param[name] = {"n": total, "n_not_converged": bad, "n_stalled": stalled,
                           "n_unknown": unknown, "n_interrupted": running,
                           "n_warm_measured": n_warm,
                           "warm_gain_max": gain_max,
                           "warm_gain_near": gain_near}
        n_total += total
        n_bad += bad
        n_stalled_total += stalled
        n_unknown += unknown
        n_running += running
    return {"n_points": n_total, "n_not_converged": n_bad, "n_stalled": n_stalled_total,
            "n_unknown": n_unknown, "n_interrupted": n_running,
            "per_param": per_param}


def _print_profile_convergence(report):
    """Report capped nuisance optimizations, which bias CIs in one direction."""
    n, n_bad, n_unknown = (report["n_points"], report["n_not_converged"],
                           report["n_unknown"])
    if n_bad:
        print()
        print(f"*** WARNING: {n_bad} of {n} profile point(s) stopped on the "
              f"optimizer's iteration cap instead of converging.")
        print(f"    A capped nuisance minimization returns an upper bound on "
              f"the profile, not the profile, so every CI read through those "
              f"points is too narrow. Raise the budget with")
        print(f"    optimizer_kwargs['profile_optimizer_kwargs'] = "
              f"{{'options': {{'maxiter': ...}}}} and re-run into a fresh "
              f"checkpoint directory.")
        offenders = sorted(
            ((name, d) for name, d in report["per_param"].items()
             if d["n_not_converged"]),
            key=lambda kv: -kv[1]["n_not_converged"],
        )
        for name, d in offenders[:10]:
            print(f"      {name}: {d['n_not_converged']}/{d['n']} point(s)")
        if len(offenders) > 10:
            print(f"      ... and {len(offenders) - 10} more parameter(s)")
    n_stalled = report.get("n_stalled", 0)
    if n_stalled:
        print(f"\n[profile] {n_stalled} point(s) are stalled, not capped: the solver gave up at a point with a projected gradient under {_STALL_PG:g} nats "
              f"(\"no model decrease available\"), so each is within that far of the profile; more evaluations do not change it.")
    if n_unknown:
        print(f"\n[profile] {n_unknown} point(s) were checkpointed before "
              f"convergence was recorded; their convergence is unknown. Delete "
              f"the checkpoint directory to re-measure them.")
    if n and not n_bad and not n_unknown:
        print(f"\n[profile] all {n - n_stalled} nuisance optimization(s) converged" + (f", {n_stalled} stalled within {_STALL_PG:g} nats." if n_stalled else "."))


def profile_anchor_gap(completed):
    """Lowest dNLL found anywhere in the profile, across all parameters.

    Every profile point evaluates the same likelihood, so a point below the
    reported optimum on *any* parameter is evidence about the global minimum.
    A materially negative value means the fit did not converge to the minimum
    of the function being profiled -- with one shared objective that is a
    convergence failure, not a definition mismatch, and it must be reported
    rather than silently absorbed into the anchor.
    """
    best = 0.0
    where = None
    for name, pts in completed.items():
        for r in pts.values():
            d = r.get("dnll")
            if d is None or not np.isfinite(d) or d >= best:
                continue
            best = float(d)
            where = (name, r.get("x_fixed_linear", r.get("x_fixed")),
                     r.get("nuisance_x"))
    return best, where


def _better_point_record(param_names, res_x, meta, anchor, where,
                         nll_at_optimum):
    """The lowest-NLL point the scan found, when it beats the reported optimum.

    Finding one is normal rather than alarming. A profile minimizes over every
    nuisance parameter at each fixed value, so it searches places the fit never
    visited -- that is the whole point of it, and on a hard likelihood it will
    sometimes land lower than the optimizer did.

    What makes the finding useful rather than merely worrying is having
    somewhere to go with it. A gap in nats tells the reader their optimum is
    wrong without telling them what to do; the full parameter vector is a
    refit's starting point. It is assembled here because this is the only place
    that holds all three pieces at once: the fixed value, the nuisance solution
    beside it, and the per-parameter scaling needed to put both back into
    linear units.

    Returns None when the fit already sits at the profile minimum.
    """
    if where is None or anchor >= -1e-3:
        return None
    name, value_lin, nuisance_x = where
    try:
        idx = list(param_names).index(name)
    except ValueError:
        return None

    record = {
        "parameter": name,
        "value": float(value_lin),
        "dnll": float(anchor),
        "nll": float(nll_at_optimum + anchor),
    }

    # The full vector, in linear units, ready to be pasted into a spec's x0.
    try:
        nx = np.asarray(nuisance_x, dtype=float)
        if nx.size != len(param_names) - 1:
            return record
        is_log = meta[idx]["is_log"]
        if is_log and not (value_lin > 0):
            return record
        x_fixed_opt = np.log10(value_lin) if is_log else float(value_lin)
        full_opt = np.insert(nx, idx, x_fixed_opt)
        record["x"] = [float(10.0 ** v) if meta[i]["is_log"] else float(v)
                       for i, v in enumerate(full_opt)]
        record["param_names"] = list(param_names)
    except (TypeError, ValueError, KeyError, IndexError):
        pass
    return record


def _assemble_profile_traces(param_names, completed, res_x, meta, anchor=0.0):
    """Turn completed points into {name: (param_vals_linear, dnll)} traces.

    *anchor* is subtracted from every dNLL so the whole set of traces is
    measured from one common minimum.

    The optimum is included as a point evaluated at ``res_x`` like any other,
    and it is *not* forced to zero. The old hardcoded 0.0 was arithmetically
    true at the anchor but produced a spike in an otherwise smooth curve
    whenever the anchor was not the minimum, and it also defeated the flatness
    detector downstream: a genuinely flat profile could never have zero range
    while an artificial 0.0 was spliced into it.
    """
    out = {}
    for i, name in enumerate(param_names):
        is_log = meta.get(i, {}).get("is_log", False)
        pts = [r for r in completed.get(name, {}).values()
               if r.get("dnll") is not None and np.isfinite(r["dnll"])]
        xs = [res_x[i]] + [r["x_fixed"] for r in pts]
        ys = [0.0 - anchor] + [float(r["dnll"]) - anchor for r in pts]
        order = np.argsort(xs)
        xs = np.asarray(xs, dtype=float)[order]
        ys = np.asarray(ys, dtype=float)[order]
        if is_log:
            xs = 10.0 ** xs
        out[name] = (xs, ys)
    return out


def ProfileCheckpointKey(x):
    """Grid-point identity, rounded so float noise cannot duplicate a point."""
    try:
        return round(float(x), 12)
    except (TypeError, ValueError):
        return None


def _print_profile_provenance(tag, **grid):
    """Which engine and which grid settings this run is actually using.

    Printed first so the head of a cluster log answers "did the new settings
    reach this run?" without anyone having to infer it from the shape of the
    points afterwards. Reports the settings as the engine received them, which
    is the only place that cannot be out of date.
    """
    try:
        from pyantigen._version import __version__, __commit_id__
        ver = f"{__version__} ({__commit_id__})"
    except Exception:
        ver = "unknown version"
    print(f"[{tag}] PyAntiGen {ver}")
    shown = ", ".join(f"{k}={v!r}" for k, v in grid.items())
    print(f"[{tag}] profile settings in effect: {shown}", flush=True)


def _run_parallel_profile_with_checkpoint(
    evaluator, res_x, nll_at_optimum, param_names, bounds, scales, groups,
    model_text, paths, method, optimizer_kwargs, wald_se,
    n_grid, range_factor, se_span, n_refine, run_id, checkpoint_enabled=True,
    fixed_sigmas=None, warm_passes=1, max_extend=8, extend_growth=2.0,
    bracket_rtol=0.05, screen_span_decades=None, screen_min_reach_decades=None,
    replicates=None, sigma_by_block=None,
    open_from_screen=False, open_decades=None, grid_spacing="linear",
    screen_window_hi=None, adaptive_pass1=False, max_step_decades=0.7,
    first_probe="max",
):
    """Wire the pool, the checkpoint store, the wall budget and the profile."""
    from pyantigen.engine.Profile_checkpoint import (
        ProfileCheckpoint, spec_fingerprint, default_run_id, solver_fingerprint,
    )
    from pyantigen.engine.Deadline import RunBudget, resolve_deadline
    from pyantigen.engine.Identifiability import screen_or_raise, screen_summary

    # How the model is integrated is part of the objective -- output density
    # feeds np.interp, tolerances decide what comes back -- and it lives in
    # functions on the replicates, where nothing else in the fingerprint can
    # see it. Passed in rather than derived because this is the only place that
    # has both the replicates and the checkpoint store.
    model_hash, spec_hash = spec_fingerprint(
        param_names, res_x, groups, scales, model_text,
        fixed_sigmas=fixed_sigmas,
        solver_hash=solver_fingerprint(replicates),
        sigma_bounds_hash=sigma_bounds_fingerprint(groups, replicates),
    )
    # run_id must be stable across launches or resuming can never happen.
    run_id = default_run_id(run_id, model_hash, spec_hash)
    root = paths.get("plot_path") if checkpoint_enabled else None
    ckpt = ProfileCheckpoint(root, run_id, model_hash, spec_hash,
                             enabled=bool(root))
    if ckpt.dir:
        print(f"\n[profile] checkpointing to {ckpt.dir}")

    _print_profile_provenance(
        "profile", n_grid=n_grid, se_span=se_span, range_factor=range_factor,
        open_from_screen=open_from_screen, open_decades=open_decades,
        grid_spacing=grid_spacing, screen_window_hi=screen_window_hi,
        adaptive_pass1=adaptive_pass1, max_step_decades=max_step_decades,
        first_probe=first_probe,
        n_workers=getattr(evaluator, "n_workers", None),
        screen_span_decades=screen_span_decades,
        screen_min_reach_decades=screen_min_reach_decades,
        max_extend=max_extend, extend_growth=extend_growth,
        n_refine=n_refine, bracket_rtol=bracket_rtol, warm_passes=warm_passes)
    budget = RunBudget(deadline=resolve_deadline())
    print(f"[profile] {budget.describe()}")
    # Each running point keeps its resumable optimizer state here, beside the
    # store of finished points and scoped to the same model and spec.
    state_dir = os.path.join(ckpt.dir, "state") if ckpt.dir else None

    # How much of this launch went on getting to the point where profile points
    # could start. Everything before this line -- model generation, the fit or
    # x0 evaluation, the Hessian, compiling the models in every worker -- is
    # paid again by every link of a chain, so it is reported rather than left
    # to be guessed at.
    try:
        started = float(os.environ.get("PROFILE_PROCESS_START", ""))
    except ValueError:
        started = None
    if started:
        setup_s = time.time() - started
        share = (f", {100.0 * setup_s / (setup_s + budget.remaining()):.0f}% "
                 f"of this link" if budget.is_limited else "")
        print(f"[profile] {setup_s / 60.0:.1f} min spent getting here "
              f"(model build, fit/x0, Hessian, worker startup){share}")

    # Pass 0: the slice screen, before a single profile point is started.
    #
    # It is placed here rather than inside run_parallel_profile because it is
    # not a pass of the profile -- it decides whether there is a profile to
    # run. A parameter whose slice sits below the threshold decades from its
    # fitted value has a profile that sits no higher, so its interval is open,
    # and no amount of profiling will close it; the run stops and a human fixes
    # the parameter to a defensible value. Cheap in the direction that matters:
    # an unbounded parameter is what the extension pass spends the most on and
    # learns the least from.
    #
    # The screen is given the Wald SE, which by this point is computed and
    # cached, but only to place its ladder where a crossing is likely. The
    # verdict comes from the far end of the walk and does not depend on it, so
    # a singular Hessian weakens the resolution and not the finding.
    screen_kw = {}
    if screen_span_decades is not None:
        screen_kw["span_decades"] = float(screen_span_decades)
    if screen_min_reach_decades is not None:
        screen_kw["min_reach_decades"] = float(screen_min_reach_decades)
    screen = screen_or_raise(
        lambda xs, label=None: evaluator.evaluate_batch(xs, label=label),
        res_x, nll_at_optimum, param_names, bounds,
        scales=scales, wald_se=wald_se, ckpt_dir=ckpt.dir,
        threshold=_PROFILE_THRESHOLD, range_factor=range_factor,
        window_hi=screen_window_hi, **screen_kw,
    )

    def batch(jobs, on_result=None, label=None, refill=None):
        # sigma_by_block: every profile point is a nuisance re-optimization,
        # and letting a floored block's sigma re-concentrate at each point is
        # the same self-forgiveness the floor exists to stop. Pinned instead
        # at the block's own sigma_used from the fit -- its floor only when
        # the floor was actually binding there, its sharper sigma_hat
        # otherwise -- for the whole profile. See _freeze_floor.
        # refill is passed only when there is one, so an evaluator (or a test
        # double) written before streaming existed is called exactly as before.
        extra = {"refill": refill} if refill is not None else {}
        return evaluator.profile_batch(jobs, on_result=on_result, label=label,
                                       budget=budget,
                                       frozen_sigmas=sigma_by_block,
                                       state_dir=state_dir, **extra)

    # Every profile point comes back frozen (batch, above), so dNLL has to be
    # read against an anchor computed the same way -- reusing nll_at_optimum
    # (unfrozen; correct for the screen just above) would compare a frozen
    # point's NLL against an unfrozen anchor. Freezing each block at its own
    # sigma_used from the fit (rather than always at the raw floor) means this
    # reproduces the concentrated likelihood exactly at the optimum, so the
    # two anchors should differ only by float noise -- a real gap here means
    # sigma_by_block does not match opt_blocks, not that floors are binding.
    nll_at_optimum_frozen = evaluator.evaluate_batch(
        [res_x], label="profile-anchor-frozen", frozen_sigmas=sigma_by_block)[0]
    drift = nll_at_optimum_frozen - nll_at_optimum
    print(f"[profile] frozen anchor at the optimum: {nll_at_optimum_frozen:.6g} "
          f"(unfrozen: {nll_at_optimum:.6g}, {drift:+.6g}) -- every profile "
          f"dNLL below is measured from the frozen value.")

    try:
        protocol = os.environ.get("PYANTIGEN_PROFILE_PROTOCOL", "walk")
        if protocol not in ("walk", "plan"):
            raise ValueError(f"PYANTIGEN_PROFILE_PROTOCOL={protocol!r}: expected 'walk' or 'plan'")
        print(f"[profile] protocol: {protocol}" + ("" if protocol == "walk" else
              " (deprecated: the tiered planner is kept only to reproduce old runs; 'walk' is the default and is what the "
              "AMICI route uses)"), flush=True)
        if protocol == "walk":
            traces, anchor, where, convergence = run_protocol_profile(
                batch, res_x, nll_at_optimum_frozen, param_names, bounds, scales, method, optimizer_kwargs,
                wald_se, ckpt, _PROFILE_THRESHOLD, budget=budget, n_workers=getattr(evaluator, "n_workers", None),
                recheck=bool(os.environ.get("PYANTIGEN_PROFILE_RECHECK")))
            convergence["screen"] = screen_summary(screen)
            return traces, anchor, where, convergence
        traces, anchor, where, convergence = run_parallel_profile(
            batch, res_x, nll_at_optimum_frozen, param_names,
            bounds, scales, method=method, optimizer_kwargs=optimizer_kwargs,
            wald_se=wald_se, n_grid=n_grid, range_factor=range_factor,
            se_span=se_span, n_refine=n_refine, checkpoint=ckpt,
            warm_passes=warm_passes, max_extend=max_extend,
            extend_growth=extend_growth, bracket_rtol=bracket_rtol,
            screen=(screen if (open_from_screen or adaptive_pass1) else None),
            open_decades=open_decades, grid_spacing=grid_spacing,
            adaptive_pass1=adaptive_pass1, max_step_decades=max_step_decades,
            n_workers=getattr(evaluator, "n_workers", None),
            first_probe=first_probe,
        )
        if ckpt.n_skipped_stale:
            print(f"[profile] ignored {ckpt.n_skipped_stale} checkpoint record(s) "
                  f"from a different model or spec")
        # Rides into the results snapshot so a reader can tell a profile that
        # was screened from one that predates the screen entirely.
        convergence["screen"] = screen_summary(screen)
        return traces, anchor, where, convergence
    finally:
        ckpt.close()


def _run_fast_profile_with_checkpoint(
    evaluator, res_x, nll_at_optimum, param_names, bounds, scales, groups,
    model_text, paths, method, optimizer_kwargs, wald_se, wald_cov, run_id,
    checkpoint_enabled=True, fixed_sigmas=None, replicates=None,
    round_evals=None, n_rounds=None, near_zero_frac=None,
    screen_span_decades=None, screen_min_reach_decades=None,
    sigma_by_block=None, screen_window_hi=None,
):
    """Wire the pool, the checkpoint store and the wall budget to the fast pass.

    Same directory, same fingerprint and same record format as the full
    profile, so every point this pass computes is already in the checkpoint
    when a full profile is run afterwards. The screen is run here without the
    halt the full profile applies: an open side is one of this pass's verdicts
    rather than a reason to stop, since the whole point is a table that says
    which sides are open, which are closed, and which are in between.
    """
    from pyantigen.engine.Fast_profile import (
        DEFAULT_NEAR_ZERO_FRAC, DEFAULT_ROUND_EVALS, DEFAULT_ROUNDS,
        run_fast_profile, save_report,
    )
    from pyantigen.engine.Identifiability import MIN_REACH_DECADES, SPAN_DECADES
    from pyantigen.engine.Profile_checkpoint import (
        ProfileCheckpoint, spec_fingerprint, default_run_id, solver_fingerprint,
    )
    from pyantigen.engine.Deadline import RunBudget, resolve_deadline

    model_hash, spec_hash = spec_fingerprint(
        param_names, res_x, groups, scales, model_text,
        fixed_sigmas=fixed_sigmas,
        solver_hash=solver_fingerprint(replicates),
        sigma_bounds_hash=sigma_bounds_fingerprint(groups, replicates),
    )
    run_id = default_run_id(run_id, model_hash, spec_hash)
    root = paths.get("plot_path") if checkpoint_enabled else None
    ckpt = ProfileCheckpoint(root, run_id, model_hash, spec_hash,
                             enabled=bool(root))
    if ckpt.dir:
        print(f"\n[fast profile] checkpointing to {ckpt.dir}")

    _print_profile_provenance(
        "fast profile", screen_window_hi=screen_window_hi,
        screen_span_decades=screen_span_decades,
        screen_min_reach_decades=screen_min_reach_decades,
        round_evals=round_evals, n_rounds=n_rounds)
    budget = RunBudget(deadline=resolve_deadline())
    print(f"[fast profile] {budget.describe()}")
    state_dir = os.path.join(ckpt.dir, "state") if ckpt.dir else None

    def batch(jobs, on_result=None, label=None):
        # Same reasoning as the full profile's own batch() -- a fast-profile
        # point is also a nuisance re-optimization, so each floored block's
        # sigma is pinned at its own sigma_used from the fit (its floor only
        # where that was actually binding) for the point rather than
        # re-concentrated at it. See _freeze_floor.
        return evaluator.profile_batch(jobs, on_result=on_result, label=label,
                                       budget=budget,
                                       frozen_sigmas=sigma_by_block,
                                       state_dir=state_dir)

    def nll_batch(xs, label=None):
        # Plain evaluations for the screen this pass reuses -- no nuisance
        # re-optimization happens here, so left unfrozen like every other
        # slice-style evaluation.
        return evaluator.evaluate_batch(xs, label=label)

    # See the full profile's own comment at the matching line: batch() above
    # submits every point frozen at sigma_by_block, so its dNLL has to be
    # read against an anchor computed the same way, not the unfrozen
    # nll_at_optimum the screen (nll_batch) uses. Freezing at each block's own
    # sigma_used (not the raw floor) means this should equal nll_at_optimum to
    # float noise -- a real gap means sigma_by_block is stale, not that floors
    # are binding.
    nll_at_optimum_frozen = evaluator.evaluate_batch(
        [res_x], label="profile-anchor-frozen", frozen_sigmas=sigma_by_block)[0]
    drift = nll_at_optimum_frozen - nll_at_optimum
    print(f"[fast profile] frozen anchor at the optimum: "
          f"{nll_at_optimum_frozen:.6g} (unfrozen: {nll_at_optimum:.6g}, "
          f"{drift:+.6g}) -- every profile-point dNLL below is measured "
          f"from the frozen value.")

    try:
        report = run_fast_profile(
            batch, nll_batch, res_x, nll_at_optimum, param_names, bounds,
            scales, method=method, optimizer_kwargs=optimizer_kwargs,
            wald_se=wald_se, wald_cov=wald_cov, checkpoint=ckpt,
            ckpt_dir=ckpt.dir, threshold=_PROFILE_THRESHOLD,
            nll_at_optimum_profile=nll_at_optimum_frozen,
            round_evals=(round_evals if round_evals is not None
                         else DEFAULT_ROUND_EVALS),
            n_rounds=n_rounds if n_rounds is not None else DEFAULT_ROUNDS,
            near_zero_frac=(near_zero_frac if near_zero_frac is not None
                            else DEFAULT_NEAR_ZERO_FRAC),
            span_decades=(float(screen_span_decades)
                          if screen_span_decades is not None else SPAN_DECADES),
            min_reach_decades=(float(screen_min_reach_decades)
                               if screen_min_reach_decades is not None
                               else MIN_REACH_DECADES),
            window_hi=(float(screen_window_hi)
                       if screen_window_hi is not None else None),
        )
        path = save_report(report, ckpt.dir)
        if path:
            print(f"[fast profile] report written to {path}")
        return report
    finally:
        ckpt.close()


def run_optimization(
    model_text,
    paths,
    experiments,
    param_names,
    x0,
    bounds=None,
    loss_config=None,
    wald_analysis=False,
    slice_analysis=False,
    profile_likelihood_analysis=False,
    fast_profile_likelihood_analysis=False,
    sobol_analysis=False,
    sobol_kwargs=None,
    method="Nelder-Mead",
    optimizer_kwargs=None,
    fast=False,
    maxiter=None,
    tol=None,
    fit_mode=None,
    n_workers=None,
):
    apply_sigma_floor_setting(optimizer_kwargs)
    if (profile_likelihood_analysis or fast_profile_likelihood_analysis) and not wald_analysis:
        print("Note: profile likelihood requested — also enabling wald_analysis so the "
              "Hessian-based CI is available as an independent cross-check.")
        wald_analysis = True

    from datetime import datetime
    _progress_overlay_state["timestamp"] = datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        from scipy.optimize import minimize
    except ImportError:
        raise ImportError("scipy is required for run_optimization") from None

    data_path = paths["data_path"]

    # This route takes a flat settings dict with no parameter_scale field, so it
    # is linear-only. Log-space fitting is available via the nested Optimization
    # spec (run_optimization_from_groups).
    scales = ["lin"] * len(param_names)
    fit_mode = _resolve_fit_mode(fit_mode, optimizer_kwargs)
    profile_method, profile_opt_kwargs = _resolve_profile_optimizer(method, optimizer_kwargs)

    # r_ic is only used when events depend on optimizer parameters (dynamic
    # event rebuild path). Skip the second model compile when it is not needed.
    _events_dynamic = (optimizer_kwargs.get("events_depend_on_opt_param", False)
                       if optimizer_kwargs else False)

    # Pre-build one Tellurium model per experiment and load its data once.
    models = {}
    for exp_num, experiment in experiments.items():
        df_dict    = experiment["Data"](experiment, data_path)

        if _events_dynamic:
            r_ic       = TelluriumGen(model_text, paths)
            r_ic_proxy = OptRoadRunnerProxy(r_ic, param_names)
            experiment["Update_parameters"](r_ic_proxy, experiment)
            try:
                events_str = experiment["Events"](experiment, df_dict, r_ic=r_ic)
            except TypeError:
                events_str = experiment["Events"](experiment, df_dict)
        else:
            r_ic = None
            try:
                events_str = experiment["Events"](experiment, df_dict, r_ic=None)
            except TypeError:
                events_str = experiment["Events"](experiment, df_dict)

        r          = TelluriumGen(model_text + "\n" + events_str, paths)
        r_proxy    = OptRoadRunnerProxy(r, param_names)
        experiment["Update_parameters"](r_proxy, experiment)
        remember_parameter_baseline(r)
        attach_event_times(experiment, r, verbose=True)

        models[exp_num] = {"r_ic": r_ic, "r": r, "df_dict": df_dict}

    def objective(x):
        x_dict = dict(zip(param_names, np.atleast_1d(x).tolist()))
        events_dynamic = optimizer_kwargs.get("events_depend_on_opt_param", False) if optimizer_kwargs else False
        
        if events_dynamic:
            total_loss = 0.0
            for exp_num, experiment in experiments.items():
                m = models[exp_num]
                r_ic = m["r_ic"]
                r_ic.reset()
                set_parameters_from_dict(r_ic, x_dict)
                try:
                    events_str = experiment["Events"](experiment, m["df_dict"], r_ic=r_ic)
                except TypeError:
                    events_str = experiment["Events"](experiment, m["df_dict"])
                
                r_new = TelluriumGen(model_text + "\n" + events_str, paths)
                r_proxy = OptRoadRunnerProxy(r_new, param_names)
                experiment["Update_parameters"](r_proxy, experiment)
                # The events were just regenerated, so the previous attachment
                # describes a model that no longer exists.
                attach_event_times(experiment, r_new)
                loss_val = loss_function(
                    x, r_new, exp_num, experiment, m["df_dict"],
                    param_names, loss_config=loss_config,
                )
                if loss_val >= 1e10:
                    return 1e10
                total_loss += loss_val
            return total_loss
        
        total_loss = 0.0
        for exp_num, experiment in experiments.items():
            m = models[exp_num]
            try:
                loss_val = loss_function(
                    x, m["r"], exp_num, experiment, m["df_dict"],
                    param_names, loss_config=loss_config,
                )
            except Exception as e:
                print(f"Error evaluating experiment {exp_num}: {e}")
                return 1e10
            if loss_val >= 1e10:
                return 1e10
            total_loss += loss_val

        return total_loss

    opt_kw = _prepare_optimizer_kwargs(method, optimizer_kwargs, fast, maxiter, tol)
    
    if fit_mode == "evaluate_x0":
        from scipy.optimize import OptimizeResult
        print("[opt] fit_mode='evaluate_x0' — skipping the fit and evaluating x0 "
              "so diagnostics run against the supplied parameters.")
        x0_arr = np.array(x0)
        with _overlay_suspended():
            _f_x0 = objective(x0_arr)
        res = OptimizeResult(x=x0_arr, fun=_f_x0, success=True,
                             message="Optimization bypassed (fit_mode=evaluate_x0)",
                             nit=0, nfev=1)
    elif method.lower() in _GLOBAL_METHODS:
        res = _run_global_optimization(objective, x0, bounds, method, opt_kw)
    else:
        res = minimize(objective, x0, method=method, bounds=bounds or None, **opt_kw)
        
    out = {"x": res.x, "fun": res.fun, "success": res.success,
           "message": res.message, "stats": {},
           "timestamp": _progress_overlay_state.get("timestamp")}

    if res.success:
        param_dict = dict(zip(param_names, res.x.tolist()))

        def set_params(r, p):
            set_parameters_from_dict(r, p)

        # Run at optimal params to get best-fit results and empirical sigmas.
        best_results = {}
        fixed_sigmas = {}
        total_n      = 0
        k            = len(param_names)
        loss_config_safe    = loss_config or {}
        observables_config  = loss_config_safe.get("observables", [])

        for exp_num, experiment in experiments.items():
            m       = models[exp_num]
            res_dict = run_all(m["r"], exp_num, experiment, m["df_dict"],
                               set_parameters=set_params, parameters=param_dict)
            best_results.update(res_dict)

            for i, (label, item) in enumerate(res_dict.items()):
                result   = item["results"]
                item_df  = item["data"]
                exp_id   = exp_num
                t_sim    = np.asarray(result["time"])

                local_dict = {"np": np, "time": t_sim}
                cols = (result.colnames if hasattr(result, "colnames")
                        else (result.dtype.names if hasattr(result, "dtype") else []))
                for c in cols:
                    local_dict[c] = np.asarray(result[c])
                    if c.startswith('[') and c.endswith(']'):
                        local_dict[c[1:-1]] = np.asarray(result[c])
                local_dict.update(param_dict)

                for obs_cfg in observables_config:
                    obs   = obs_cfg["observed_variable"]
                    d_col = obs_cfg["data_column"]
                    t_col = obs_cfg["time_column"]

                    obs_df = _resolve_obs_df(item_df, obs_cfg)
                    if obs_df is None:
                        continue
                    if d_col not in obs_df.columns or t_col not in obs_df.columns:
                        continue

                    y_data = np.asarray(obs_df[d_col])
                    t_data = np.asarray(obs_df[t_col])

                    if callable(obs):
                        y_sim = np.asarray(obs(result))
                    elif isinstance(obs, str) and obs in cols:
                        y_sim = np.asarray(result[obs])
                    elif isinstance(obs, str):
                        eval_obs = str(obs)
                        for c in cols:
                            if c.startswith('[') and c.endswith(']'):
                                eval_obs = eval_obs.replace(c, c[1:-1])
                        y_sim = np.asarray(eval(eval_obs, {}, local_dict))

                    y_pred = np.interp(t_data, t_sim, y_sim)
                    valid = np.isfinite(y_pred) & np.isfinite(y_data)
                    if not valid.any():
                        continue
                    y_data_v  = y_data[valid]
                    y_pred_v  = y_pred[valid]
                    residuals = y_data_v - y_pred_v

                    sigma_config = obs_cfg.get("noise_formula", None)
                    if sigma_config and sigma_config in local_dict:
                        sigma = float(local_dict[sigma_config])
                    else:
                        n_block = len(residuals)
                        if n_block > 1:
                            sigma = np.sqrt(np.sum(residuals**2) /
                                             max(1, n_block - k / max(1, len(observables_config))))
                        elif n_block == 1:
                            sigma = max(np.abs(y_data_v[0]) * 0.1, 1e-6)
                        else:
                            sigma = 1e-6
                    fixed_sigmas[(exp_id, obs)] = sigma
                    total_n += len(residuals)

        def nll_func_fixed(p):
            p_dict = dict(zip(param_names, np.atleast_1d(p).tolist()))
            events_dynamic = optimizer_kwargs.get("events_depend_on_opt_param", False) if optimizer_kwargs else False
            
            if events_dynamic:
                total_nll = 0.0
                for exp_num, experiment in experiments.items():
                    m = models[exp_num]
                    r_ic = m["r_ic"]
                    r_ic.reset()
                    set_parameters_from_dict(r_ic, p_dict)
                    try:
                        events_str = experiment["Events"](experiment, m["df_dict"], r_ic=r_ic)
                    except TypeError:
                        events_str = experiment["Events"](experiment, m["df_dict"])
                    
                    r_new = TelluriumGen(model_text + "\n" + events_str, paths)
                    r_proxy = OptRoadRunnerProxy(r_new, param_names)
                    experiment["Update_parameters"](r_proxy, experiment)
                    attach_event_times(experiment, r_new)
                    total_nll += loss_function(
                        p, r_new, exp_num, experiment, m["df_dict"],
                        param_names, loss_config, fixed_sigmas=fixed_sigmas,
                    )
                return total_nll

            total_nll = 0.0
            for exp_num, experiment in experiments.items():
                m = models[exp_num]
                try:
                    total_nll += loss_function(
                        p, m["r"], exp_num, experiment, m["df_dict"],
                        param_names, loss_config, fixed_sigmas=fixed_sigmas,
                    )
                except Exception as e:
                    print(f"Error evaluating fixed experiment {exp_num}: {e}")
                    return 1e10

            return total_nll

        out["results_dict"] = best_results

        if wald_analysis or slice_analysis or profile_likelihood_analysis or sobol_analysis:
            # AIC/BIC need a proper joint NLL, not the z-score χ² objective
            # the optimizer minimized. nll_func_fixed reuses fixed_sigmas
            # captured at the optimum and returns the joint NLL.
            nll_proper = nll_func_fixed(res.x)
            aic = 2 * k + 2 * nll_proper
            bic = k * np.log(total_n) + 2 * nll_proper
            out["stats"]["aic"] = aic
            out["stats"]["bic"] = bic
            out["stats"]["nll_proper"] = nll_proper

        if wald_analysis:
            _attach_wald_stats(out, nll_func_fixed, res.x, bounds, param_names)

        if slice_analysis or profile_likelihood_analysis or fast_profile_likelihood_analysis:
            nll_at_optimum = nll_func_fixed(res.x)
            out["stats"]["nll_at_optimum"] = nll_at_optimum

            def likelihood_slice_func(param_idx, n_points=20, range_factor=2.0):
                return _run_likelihood_slice_single(
                    param_idx, nll_func_fixed, res.x, nll_at_optimum, param_names,
                    n_points=n_points, range_factor=range_factor, scales=scales,
                )

            if slice_analysis:
                out["stats"]["likelihood_slice"] = likelihood_slice_func

            if fast_profile_likelihood_analysis:
                print("[opt] the fast profile runs only through the decoupled "
                      "spec route (run_optimization_from_groups with an "
                      "Optimization spec), where the worker pool and the "
                      "checkpoint live; nothing was profiled here.")
            elif profile_likelihood_analysis:
                def true_profile_likelihood_func(param_idx, n_points=20, range_factor=2.0):
                    se_array = out["stats"].get("wald_se_opt")
                    wald_se_val = se_array[param_idx] if se_array is not None else None
                    return _run_pypesto_profile_single(
                        param_idx, nll_func_fixed, bounds, res.x, nll_at_optimum,
                        param_names, n_points=n_points, range_factor=range_factor,
                        fallback_func=likelihood_slice_func, wald_se_val=wald_se_val,
                        method=profile_method, optimizer_kwargs=profile_opt_kwargs,
                        scales=scales,
                    )

                out["stats"]["profile_likelihood"]  = true_profile_likelihood_func

            if sobol_analysis:
                from pyantigen.engine.Sensitivity_analysis import run_sobol_analysis
                skwargs = sobol_kwargs or {}
                out["stats"]["sobol"] = run_sobol_analysis(
                    nll_func_fixed, param_names, bounds, res.x, **skwargs
                )

    out["r"] = list(models.values())[0]["r"] if models else None
    return out


# ---------------------------------------------------------------------------
# Group-aware optimization entry point
# ---------------------------------------------------------------------------

def run_optimization_from_groups(
    model_text,
    paths,
    experiment,
    param_names,
    x0,
    bounds=None,
    method="Nelder-Mead",
    optimizer_kwargs=None,
    wald_analysis=False,
    slice_analysis=False,
    profile_likelihood_analysis=False,
    fast_profile_likelihood_analysis=False,
    sobol_analysis=False,
    sobol_kwargs=None,
    fast=False,
    maxiter=None,
    tol=None,
    optimization_spec=None,
    fit_mode=None,
    n_workers=None,
    profile_checkpoint=True,
    preequil_cache=True,
    reuse_fit=True,
):
    """
    Optimize shared parameters as ``optimization_spec`` describes: its ``groups`` choose the simulations and weight
    their losses. (The older route that picked replicates by an ``Opt_group`` key is gone.)

    fit_mode : "optimize" (default) runs the optimizer; "evaluate_x0" skips the
        fit and evaluates the starting point, so diagnostics can be run against
        stored parameters.  Supersedes the deprecated ``profile_without_opt``.
    reuse_fit : under fit_mode="optimize", look for a finished fit of exactly
        this problem in results/<MODEL>/fits/ and take its optimum instead of
        refitting, so a relaunch (a requeue on a preemptible partition) reaches
        the profile in minutes and anchors it on the same optimum as before.
        A fit that was killed part-way resumes from its best point. False
        always fits afresh. See pyantigen.engine.Fit_cache.
    n_workers : processes used for the diagnostics (Wald / slice / Sobol).
        None uses all cores but one; 1 forces serial evaluation.  The fit itself
        is serial regardless -- Nelder-Mead is inherently sequential.
    profile_checkpoint : write each completed profile point to
        results/<MODEL>/profiles/<run_id>/<param>.jsonl so a killed run resumes
        instead of restarting.  Set False to disable.
    preequil_cache : reuse the leading untracked pre-dose block across
        evaluations instead of re-integrating it every time.  Enabled only when
        an invariance check confirms the fitted parameters cannot act before the
        first dose, so setting this True is a request, not an assertion.
    """
    apply_sigma_floor_setting(optimization_spec.optimizer_kwargs if optimization_spec is not None
                              else optimizer_kwargs)
    if (profile_likelihood_analysis or fast_profile_likelihood_analysis) and not wald_analysis:
        print("Note: profile likelihood requested — also enabling wald_analysis so the "
              "Hessian-based CI is available as an independent cross-check.")
        wald_analysis = True
    if wald_analysis and os.environ.get("PYANTIGEN_PROFILE_BACKEND") == "amici" and os.environ.get("PYANTIGEN_SKIP_WALD"):
        # The AMICI profile stage takes no step from the Wald SEs, and the Hessian costs ~2k^2 RoadRunner evaluations
        # in every array task.
        print("[opt] PYANTIGEN_SKIP_WALD: no Wald Hessian; the AMICI profile stage does not need it.")
        wald_analysis = False

    from datetime import datetime
    _progress_overlay_state["timestamp"] = datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        from scipy.optimize import minimize
    except ImportError:
        raise ImportError("scipy is required for run_optimization_from_groups") from None

    data_path = paths["data_path"]

    # =========================================================================
    # DECOUPLED NESTED SPEC ROUTE
    # =========================================================================
    if optimization_spec is not None:
        param_names = optimization_spec.param_names
        # x0 and bounds may each be authored as a {name: value} dict or a
        # sequence already aligned with param_names -- resolved to the aligned
        # list here, once, so every consumer below and in every module this
        # spec's fields get threaded into (pyantigen.engine.Evaluator's EvalSpec,
        # checkpoint fingerprinting, the profile grid, ...) keeps working with
        # plain positional values exactly as before. See _resolve_named.
        x0_lin = _resolve_x0(optimization_spec.x0, param_names)
        bounds_lin = _resolve_bounds(optimization_spec.bounds, param_names)
        method = optimization_spec.method
        optimizer_kwargs = optimization_spec.optimizer_kwargs or {}
        selected_group_names = set(optimization_spec.groups.keys())
        # The spec's own tag names its files and directories when it has one: two problems that fit the same groups
        # (a variant that holds one parameter, say) would otherwise write figures and stores under one name.
        groups_tag = getattr(optimization_spec, "tag", None) or "_".join(sorted(selected_group_names))

        # ── Parameter scaling ─────────────────────────────────────────────
        # The optimizer, Hessian, slice and profile all work in "opt space";
        # everything reported back to the caller is converted to linear units.
        scales = _resolve_scales(
            getattr(optimization_spec, "parameter_scale", None), param_names,
            bounds=bounds_lin, x0=x0_lin,
            search_decades=getattr(optimization_spec, "search_decades", None),
        )
        x0 = _to_opt_space(x0_lin, scales)
        bounds = _bounds_to_opt_space(bounds_lin, scales)
        # Report the resolved scales whenever they were not spelled out, and
        # report them even when nothing came back log10. The old message was
        # guarded by _any_log, so the all-linear outcome -- the one that costs
        # the Wald SEs and makes xatol incomparable -- printed nothing at all.
        _ps = getattr(optimization_spec, "parameter_scale", None)
        if isinstance(_ps, dict):
            _asked_auto = "auto" in _ps.values()
        elif isinstance(_ps, (list, tuple)):
            _asked_auto = "auto" in _ps
        else:
            _asked_auto = _ps == "auto"
        logged = [p for p, s in zip(param_names, scales) if s == "log10"]
        if _any_log(scales):
            print(f"[opt] Fitting {len(logged)}/{len(param_names)} parameter(s) on a "
                  f"log10 scale: {logged}")
        elif _asked_auto:
            print(f"[opt] parameter_scale='auto' resolved ALL {len(param_names)} "
                  f"parameter(s) to a LINEAR scale.")
        if _asked_auto:
            demoted = [p for p, sc, v in zip(param_names, scales, x0_lin)
                       if sc != "log10" and v is not None
                       and np.isfinite(v) and v > 0]
            if demoted:
                print(f"[opt] NOTE: {len(demoted)} strictly positive parameter(s) "
                      f"resolved to a linear scale: {demoted}. If they are rate "
                      f"constants, volumes or flows this is probably not what "
                      f"you want -- give them bounds spanning a decade or more, "
                      f"set search_decades, or name the scale explicitly. "
                      f"Fitting a multiplicative parameter linearly is what "
                      f"makes one absolute xatol incomparable across the vector "
                      f"and what leaves the Wald SEs undefined.")

        fit_mode = _resolve_fit_mode(fit_mode, optimizer_kwargs)
        profile_method, profile_opt_kwargs = _resolve_profile_optimizer(
            method, optimizer_kwargs
        )
        settings_checkpoint = profile_checkpoint

        # ── Which simulations are needed, and which only for plotting ─────
        # Active simulations contribute to the loss and must be integrated on
        # every evaluation. Passive ones exist solely so the plot function gets
        # complete curves, so they are integrated once, after the fit.
        active_sim_names = set()
        for g_name, g_config in optimization_spec.groups.items():
            for elem in g_config.get("loss_elements", []):
                is_composite = elem.get("type") == "composite" or "simulations" in elem
                if is_composite:
                    sub_sims = elem.get("simulations", [])
                    active_sim_names.update(sub_sims)
                    data_sim = elem.get("data_simulation") or (sub_sims[0] if sub_sims else None)
                    if data_sim:
                        active_sim_names.add(data_sim)
                else:
                    active_sim_names.add(elem.get("simulation"))
        active_sim_names.discard(None)
        passive_sim_names = set(optimization_spec.passive_simulations) - active_sim_names
        unique_sim_names = active_sim_names | passive_sim_names
        if passive_sim_names:
            print(f"[opt] {len(active_sim_names)} simulation(s) in the objective; "
                  f"{len(passive_sim_names)} passive simulation(s) deferred to "
                  f"after the fit: {sorted(passive_sim_names)}")

        _events_dynamic = (optimizer_kwargs.get("events_depend_on_opt_param", False)
                           if optimizer_kwargs else False)

        models = {}
        replicates = {}
        for sim_name in unique_sim_names:
            if sim_name not in experiment.replicates:
                print(f"Warning: Simulation '{sim_name}' not found in Experiment replicates.")
                continue
            replicate = experiment.replicates[sim_name]
            df_dict = replicate["Data"](replicate, data_path)

            if _events_dynamic:
                r_ic = TelluriumGen(model_text, paths)
                r_ic_proxy = OptRoadRunnerProxy(r_ic, param_names)
                replicate["Update_parameters"](r_ic_proxy, replicate)
                try:
                    events_str = replicate["Events"](replicate, df_dict, r_ic=r_ic)
                except TypeError:
                    events_str = replicate["Events"](replicate, df_dict)
            else:
                r_ic = None
                try:
                    events_str = replicate["Events"](replicate, df_dict, r_ic=None)
                except TypeError:
                    events_str = replicate["Events"](replicate, df_dict)

            r = TelluriumGen(model_text + "\n" + events_str, paths)
            r_proxy = OptRoadRunnerProxy(r, param_names)
            replicate["Update_parameters"](r_proxy, replicate)
            # Before anything integrates it: every later run starts from here.
            remember_parameter_baseline(r)

            # Where this arm's discontinuities are, read off the compiled model.
            # Attached rather than computed, because a trigger built on a fitted
            # parameter has to be re-read as the fit moves; see
            # pyantigen.engine.Event_times. A solver setting that does not ask for them is
            # unaffected.
            attach_event_times(replicate, r, verbose=True)

            # events_str is retained so pool workers rebuild the *same* model
            # rather than regenerating events from data themselves.
            models[sim_name] = {"r_ic": r_ic, "r": r, "df_dict": df_dict,
                                "events": events_str}
            replicates[sim_name] = replicate

        # Active replicates only: passive ones are simulated once after the fit.
        active_replicates = {
            name: rep for name, rep in replicates.items() if name in active_sim_names
        }

        # Where the fit's box leaves the region a schedule can be integrated in (see
        # _apply_schedule_bounds). Before the fingerprint and the pool, which see the bounds.
        _checked = _apply_schedule_bounds(
            active_replicates, models, param_names, x0_lin, bounds_lin,
            (optimizer_kwargs or {}).get("schedule_bounds", "warn"))
        if _checked != bounds_lin:
            bounds_lin = _checked
            bounds = _bounds_to_opt_space(bounds_lin, scales)

        preequil_ok = _enable_preequil_cache(
            models, active_replicates, param_names, x0_lin, bounds_lin,
            enabled=preequil_cache and not _events_dynamic,
            model_text=model_text, paths=paths,
            events_by_sim={k: m.get("events_str") for k, m in models.items()},
        )

        _debug_calls = [0]
        _progress = {"best": float("inf"), "t0": None,
                     "best_x": None, "best_dirty": False,
                     # Set when the Nelder-Mead driver is writing the fit's
                     # partial record itself, state and all. The best-point-only
                     # write below then stands down: it would be a second,
                     # older writer of the same record.
                     "driver_saves": False}

        # The fit's own cache. Keyed on the problem rather than the answer, so
        # a relaunch of the same job finds the optimum it already paid for and
        # the profile that follows is anchored on the same point as before.
        # Only under fit_mode="optimize": --no-fit means "profile the spec's
        # x0", and that must stay literally true.
        fit_cache = None
        if fit_mode == "optimize" and reuse_fit:
            from pyantigen.engine.Fit_cache import (
                FitCache, fit_fingerprint, data_fingerprint, parameter_fingerprint, loss_fingerprint)
            from pyantigen.engine.Profile_checkpoint import solver_fingerprint
            _fit_model_hash, _fit_hash = fit_fingerprint(
                param_names, x0_lin, bounds_lin, scales,
                optimization_spec.groups, model_text, method, optimizer_kwargs,
                n_starts=getattr(optimization_spec, "n_starts", 1),
                start_seed=getattr(optimization_spec, "start_seed", None),
                search_decades=getattr(optimization_spec, "search_decades", None),
                start_sampler=getattr(optimization_spec, "start_sampler", "lhs"),
                solver_hash=solver_fingerprint(active_replicates),
                data_hash=data_fingerprint(
                    {k: models[k] for k in active_replicates}),
                parameter_hash=parameter_fingerprint(
                    {k: models[k] for k in active_replicates}, exclude=param_names),
                loss_hash=loss_fingerprint(optimization_spec.groups, active_replicates),
                sigma_bounds_hash=sigma_bounds_fingerprint(optimization_spec.groups, active_replicates),
            )
            fit_cache = FitCache(paths.get("plot_path"), groups_tag,
                                 _fit_model_hash, _fit_hash, len(param_names))

        def set_params(r, p):
            set_parameters_from_dict(r, p)

        def objective(x):
            call_n = _debug_calls[0]
            do_debug = call_n < 3
            if call_n == 0:
                _progress["t0"] = time.time()

            # x arrives in opt space; the model always gets linear values.
            x_lin = _to_linear(x, scales)
            if do_debug:
                print(f"\n[opt debug] call #{call_n + 1}  "
                      + "  ".join(f"{n}={v:.4g}" for n, v in zip(param_names, x_lin.tolist())))

            x_dict = dict(zip(param_names, x_lin.tolist()))
            events_dynamic = optimizer_kwargs.get("events_depend_on_opt_param", False) if optimizer_kwargs else False

            sim_results = {}
            for sim_name, replicate in active_replicates.items():
                m = models[sim_name]
                if events_dynamic:
                    r_ic = m["r_ic"]
                    r_ic.reset()
                    set_parameters_from_dict(r_ic, x_dict)
                    try:
                        events_str = replicate["Events"](replicate, m["df_dict"], r_ic=r_ic)
                    except TypeError:
                        events_str = replicate["Events"](replicate, m["df_dict"])
                    r_new = TelluriumGen(model_text + "\n" + events_str, paths)
                    r_proxy = OptRoadRunnerProxy(r_new, param_names)
                    replicate["Update_parameters"](r_proxy, replicate)
                    r_to_use = r_new
                else:
                    m["r"].reset()
                    r_to_use = m["r"]

                try:
                    run_res = run_all(r_to_use, sim_name, replicate, m["df_dict"],
                                      set_parameters=set_params, parameters=x_dict)
                    sim_results[sim_name] = run_res[sim_name]
                except Exception as e:
                    print(f"Error simulating '{sim_name}': {e}")
                    return 1e10

            trace_collector = {}

            # The concentrated likelihood *is* the objective. The group weights
            # and group_normalization in the spec are deliberately not applied
            # here: per-block sigma already does the "weight experiments
            # equally" job on a principled scale, and applying an ad-hoc
            # normalization on top would make the fitted optimum the minimizer
            # of a function no diagnostic evaluates -- which is exactly what put
            # the reported optimum 1.38 nats above the profile minimum before.
            blocks = collect_loss_blocks(
                sim_results, optimization_spec.groups, replicates, param_names,
                x_lin, x_dict, trace_collector=trace_collector,
            )
            if not blocks:
                return 1e10
            total_loss = concentrated_nll(blocks)
            if not np.isfinite(total_loss):
                return 1e10

            # Report per-block sigma rather than a raw loss share: with the
            # concentrated form a block's whole contribution is (n/2)log(sigma^2),
            # so sigma is the number that says which block fits badly.
            loss_components = {f"{key} [{obs}]": sig
                               for (key, obs), sig in block_sigmas(blocks).items()}

            # Best-tracking runs on every eval, the first three included. Those
            # debug calls are real evaluations -- call 1 is x0 itself -- so
            # leaving them out of the tally let a better point go unrecorded and
            # kept the progress JSON's parameter snapshot off the true
            # best-so-far. The overlay/JSON write is driven off new_best for the
            # same reason.
            n = call_n + 1
            new_best = total_loss < _progress["best"]
            if new_best:
                _progress["best"] = total_loss
                _progress["best_x"] = np.array(x_lin, dtype=float)
                _progress["best_dirty"] = True

            # The best point so far, written on a throttle so a fit that is
            # killed hours in restarts from where it got to. Checked on every
            # evaluation rather than only on an improvement, so a best that
            # arrived while the throttle was closed is still written by the
            # next evaluation after it opens.
            if (fit_cache is not None and _progress["best_dirty"]
                    and not _progress["driver_saves"]):
                if fit_cache.save_partial(_progress["best_x"], _progress["best"],
                                          n_evals=n):
                    _progress["best_dirty"] = False

            if do_debug:
                print(f"  -> concentrated NLL = {total_loss:.6g}"
                      f"  best={_progress['best']:.6g}")
                if loss_components:
                    comp_str = "  ".join(f"{k}={v:.4g}" for k, v in loss_components.items())
                    print(f"    block sigma: {comp_str}")
                if new_best:
                    _render_progress_overlay(
                        trace_collector, total_loss, _progress["best"],
                        n, paths.get("plot_path"),
                        param_names=param_names, param_values=x_lin,
                        model_name=paths.get("MODEL_NAME", ""),
                        experiment_id=groups_tag, method=method,
                        blocks=blocks,
                    )
            else:
                if n % 10 == 0 or new_best:
                    elapsed = time.time() - _progress["t0"]
                    rate = n / elapsed if elapsed > 0 else 0.0
                    tag = "*" if new_best else " "
                    print(
                        f"  [opt]{tag}eval {n:5d}  nll={total_loss:.5g}"
                        f"  best={_progress['best']:.5g}"
                        f"  {elapsed:6.0f}s  ({rate:.1f} eval/s)",
                        flush=True,
                    )
                    if loss_components:
                        comp_str = "  ".join(f"{k}={v:.4g}" for k, v in loss_components.items())
                        print(f"         block sigma: {comp_str}", flush=True)
                    _render_progress_overlay(
                        trace_collector, total_loss, _progress["best"],
                        n, paths.get("plot_path"),
                        param_names=param_names, param_values=x_lin,
                        model_name=paths.get("MODEL_NAME", ""),
                        experiment_id=groups_tag, method=method,
                        blocks=blocks,
                    )
            _debug_calls[0] += 1
            return total_loss

        opt_kw = _prepare_optimizer_kwargs(method, optimizer_kwargs, fast, maxiter, tol)

        # The gradient from AMICI's forward sensitivities, when the spec asks for it
        # (optimizer_kwargs["analytic_gradient"]) and a fit is going to run. Built here, up front,
        # so that a problem it cannot handle stops the run before any fit rather than inside one.
        from pyantigen.engine import Multistart_amici as _MS_STAGE

        def _build_analytic():
            from pyantigen.engine.Analytic_gradient import build_gradient
            from pyantigen.engine.Multistart import GRADIENT_METHODS
            _ms_method, _ = _resolve_multistart_stage(method, optimizer_kwargs)
            if (str(method).lower() in GRADIENT_METHODS or str(_ms_method or "").lower() in GRADIENT_METHODS
                    or is_lm(method)):
                return build_gradient(
                    optimizer_kwargs, models=models, replicates=active_replicates,
                    groups=optimization_spec.groups, param_names=param_names, scales=scales,
                    x0_lin=x0_lin, bounds_lin=bounds_lin, model_text=model_text, paths=paths)
            if (optimizer_kwargs or {}).get("analytic_gradient"):
                print(f"[opt] analytic_gradient ignored: {method} does not use a gradient.")
            return None

        _analytic = None
        if (fit_mode != "evaluate_x0"
                and (fit_cache is None or fit_cache.load_complete() is None or _MS_STAGE.requested())):
            _analytic = _build_analytic()
        start_records = None
        multistart_report = None
        # Where the optimum came from when it was not fitted here: the path of
        # the cached fit. None means the optimizer ran in this process.
        fit_source = None
        res = None
        if fit_mode == "evaluate_x0":
            from scipy.optimize import OptimizeResult
            print("[opt] fit_mode='evaluate_x0' — skipping the fit and evaluating x0 "
                  "so diagnostics run against the supplied parameters.")
            x0_arr = np.array(x0)
            with _overlay_suspended():
                _f_x0 = objective(x0_arr)
            res = OptimizeResult(x=x0_arr, fun=_f_x0, success=True,
                                 message="Optimization bypassed (fit_mode=evaluate_x0)",
                                 nit=0, nfev=1)
        elif (fit_cache is not None and fit_cache.load_complete() is not None
              and not _MS_STAGE.requested()):
            # (Not on a multi-start stage: the starts are fitted whatever the cache holds, and never written to it.)
            # A finished fit of exactly this problem. Re-evaluated here rather
            # than trusted: one evaluation is cheap, it proves the model still
            # integrates at that point, and it is the last line of defence
            # against a change the fingerprint does not see. A value that has
            # moved is treated as a miss and the fit runs.
            from scipy.optimize import OptimizeResult
            cached = fit_cache.load_complete()
            x_cached = _to_opt_space(cached["x_lin"], scales)
            with _overlay_suspended():
                fun_now = objective(np.array(x_cached))
            fun_then = cached.get("fun")
            drift = (abs(fun_now - fun_then)
                     if fun_then is not None and np.isfinite(fun_now) else float("inf"))
            if drift <= 1e-3 + 1e-6 * abs(fun_then or 0.0):
                print(f"[opt] reusing the fitted optimum from {cached['path']}\n"
                      f"      (saved {cached.get('saved')}, nll {fun_then:.6g}; "
                      f"re-evaluated here as {fun_now:.6g}). The profile is "
                      f"anchored on it. Pass --refit to fit again.")
                res = OptimizeResult(
                    x=np.array(x_cached), fun=fun_now, success=True,
                    message=f"Optimum reused from {cached['path']}",
                    nit=cached.get("nit", 0), nfev=cached.get("nfev", 1))
                fit_source = cached["path"]
                multistart_report, start_records = _load_saved_multistart(fit_cache)
            else:
                print(f"[opt] a cached fit exists at {cached['path']} but its NLL "
                      f"re-evaluates as {fun_now:.6g} against the stored "
                      f"{fun_then}; something outside the fingerprint has "
                      f"changed, so the fit runs afresh.")
                if _analytic is None:
                    # The gradient is only built up front when no fit is cached; a cached fit that no longer holds means a fit runs.
                    _analytic = _build_analytic()
        if res is not None:
            pass  # settled above: x0 evaluated, or a cached fit reused
        elif method.lower() == "differential_evolution":
            # Not scipy's: the search in pyantigen.engine.Differential_evolution, which
            # evaluates a generation at a time on the worker pool in solver
            # search mode, keeps its state in the fit cache so a kill costs one
            # generation, and hands its best point to Nelder-Mead to polish.
            partial = fit_cache.load_partial() if fit_cache is not None else None
            x_start = x0
            if partial is not None:
                x_start = _to_opt_space(partial["x_lin"], scales)
                print(f"[opt] resuming an unfinished fit from its best point "
                      f"(nll {partial.get('fun')}, after {partial.get('n_evals')} "
                      f"evaluation(s), saved {partial.get('saved')}).")

            def _build_search_pool(search_max_steps):
                return _try_build_evaluator(
                    model_text, paths, models, active_replicates, param_names,
                    scales, optimization_spec, {}, _events_dynamic, n_workers,
                    preequil_cache=preequil_ok,
                    search_max_steps=search_max_steps)

            from pyantigen.engine.Deadline import (
                DeadlineReached, RunBudget, resolve_deadline,
            )
            budget = RunBudget(deadline=resolve_deadline())
            if budget.is_limited:
                print(f"[opt] {budget.describe()}")
            _progress["driver_saves"] = True
            try:
                res = _run_fit_differential_evolution(
                    objective, x_start, bounds, opt_kw, scales, fit_cache,
                    partial, budget, _build_search_pool)
            except DeadlineReached:
                print("\n[opt] INCOMPLETE: this run reached its stop time before "
                      "the fit converged. The search state is saved; relaunch the "
                      "same command to continue.")
                import sys
                sys.exit(0)
        elif is_lm(method):
            # Bounded Levenberg-Marquardt on the AMICI residuals (Fit_lm): its own trust region, no multi-start.
            if _analytic is None:
                raise RuntimeError("method LM needs the AMICI gradient: run with --backend amici (a spec "
                                   "analytic_gradient block) and PYANTIGEN_SIGMA_FLOOR=fixed")
            from pyantigen.engine.Deadline import resolve_deadline
            from pyantigen.engine.Fit_lm import lm_fit
            from pyantigen.engine import Multistart_amici as _MA
            _ms_task = _MA.task_from_env(getattr(optimization_spec, "n_starts", 1) or 1)
            if _ms_task is not None:
                # One start of a multi-start (or the collect of them) and nothing else: the fit cache is not touched.
                import sys
                _ms_dir = _MA.start_dir(fit_cache)
                _ms_n = int(getattr(optimization_spec, "n_starts", 1) or 1)
                if _ms_task == "collect":
                    _MA.collect(_ms_dir, param_names, _ms_n)
                else:
                    _ms_pts = _multistart_points(x0, bounds, scales, _ms_n,
                                                 search_decades=getattr(optimization_spec, "search_decades", None),
                                                 seed=getattr(optimization_spec, "start_seed", None), verbose=False,
                                                 sampler=getattr(optimization_spec, "start_sampler", "lhs"))
                    _MA.run_task(_ms_task, _ms_pts, _analytic, bounds, scales, _ms_dir,
                                 options=(opt_kw or {}).get("options"), deadline=resolve_deadline(),
                                 log=lambda m: print(m, flush=True))
                sys.exit(0)
            partial = fit_cache.load_partial() if fit_cache is not None else None
            x_start = x0
            if partial is not None:
                x_start = _to_opt_space(partial["x_lin"], scales)
                print(f"[opt] resuming an unfinished fit from its best point "
                      f"(nll {partial.get('fun')}, after {partial.get('n_evals')} evaluation(s), "
                      f"saved {partial.get('saved')}).")
            _progress["driver_saves"] = True

            def _save_best(x, f, n):
                if fit_cache is not None:
                    fit_cache.save_partial(_to_linear(x, scales), f, n_evals=n)
                # The progress file of a RoadRunner fit, without its plot (an AMICI fit has no traces to draw): the best point and
                # loss so far, for watching a long fit.
                _plot_path = paths.get("plot_path")
                if _plot_path and _progress_overlay_state["enabled"]:
                    _write_progress_json(_plot_path, _progress_stem(paths.get("MODEL_NAME", ""), groups_tag),
                                         _progress_overlay_state.get("timestamp") or datetime.now().strftime("%Y%m%d_%H%M%S"),
                                         param_names, _to_linear(x, scales), f, n,
                                         model_name=paths.get("MODEL_NAME", ""), experiment_id=groups_tag, method=method)

            res = lm_fit(_analytic, x_start, bounds, scales, options=(opt_kw or {}).get("options"),
                         deadline=resolve_deadline(), on_best=_save_best, log=lambda m: print(m, flush=True))
            if not res.success and str(res.message) != "deadline reached":
                # A fit that did not converge is not "the optimum": caching it would hand it to every later stage (the FIM and the
                # profile anchor on it). The best point so far is kept as the partial state, so a rerun continues from it.
                raise RuntimeError(f"the LM fit did not converge: {res.message}. Nothing is cached as a fit. A failed start usually "
                                   "means a block has no known sigma; a stalled fit means the objective is not smooth near the point "
                                   "(see the rejected steps in the log).")
            if fit_cache is not None:
                fit_cache.save_partial(_to_linear(res.x, scales), res.fun, n_evals=res.nfev, force=True)
            # One evaluation of the engine's own objective at the result: it writes the progress file and plot for
            # this point and gives res.fun the value everything downstream compares against.
            res.fun = float(objective(np.asarray(res.x, float)))
            if not res.success and res.message == "deadline reached":
                print("\n[opt] INCOMPLETE: this run reached its stop time before the fit converged. The best point "
                      "is saved; relaunch the same command to continue.")
                import sys
                sys.exit(0)
        elif method.lower() in _GLOBAL_METHODS:
            # A global method searches the whole domain by construction, so
            # wrapping it in multi-start would only pay for the same thing twice.
            res = _run_global_optimization(objective, x0, bounds, method, opt_kw)
        else:
            # A separate multi-start stage, when the spec asks for one
            # (multistart_method): a triage of many Sobol candidates -- see
            # pyantigen.engine.Multistart -- then local fits from the few that
            # survive it, and the best point reached is where the standard fit
            # below starts. Without it, the branch further down fits every
            # sampled start with the spec's own method and the best of them is
            # the answer. n_starts is the cap on local fits either way.
            n_fits = getattr(optimization_spec, "n_starts", 1)
            ms_method, ms_kw_raw = _resolve_multistart_stage(method, optimizer_kwargs)
            staged = bool(ms_method) and int(n_fits or 1) > 1
            from pyantigen.engine.Multistart import resolve_triage
            tri = resolve_triage(optimizer_kwargs) if staged else None
            starts = _multistart_points(
                x0, bounds, scales,
                (tri["n_candidates"] + 1) if staged else n_fits,
                search_decades=getattr(optimization_spec, "search_decades", None),
                seed=getattr(optimization_spec, "start_seed", None),
                sampler=getattr(optimization_spec, "start_sampler", "lhs"),
            )
            staged_start = None
            if staged and len(starts) > 1:
                if fit_cache is not None and fit_cache.load_partial() is not None:
                    # The standard fit already started in an earlier launch, so
                    # the stage finished then; its answer is in the partial.
                    print("[opt] multi-start stage skipped: an earlier launch "
                          "already began the standard fit from its result.")
                    multistart_report, start_records = _load_saved_multistart(fit_cache)
                else:
                    def _triage_pool():
                        # Built after x0 has been scored in this process (see
                        # _run_multistart_stage) so workers inherit its
                        # calibration; shared by the fast pass and the local fits'
                        # gradients and closed when the stage ends.
                        return _try_build_evaluator(
                            model_text, paths, models, active_replicates,
                            param_names, scales, optimization_spec, {},
                            _events_dynamic, n_workers, preequil_cache=preequil_ok)

                    # The objective writes the fit's best-so-far partial whenever
                    # it is not told a driver does that. During the stage it must
                    # not: that record would be the best of triage scores (some at
                    # relaxed tolerances) and stage fits, and the standard fit
                    # below would prefer it to the start the stage chose.
                    _saves_before = _progress["driver_saves"]
                    _progress["driver_saves"] = True
                    from pyantigen.engine.Deadline import (
                        DeadlineReached, RunBudget, resolve_deadline,
                    )
                    _stage_budget = RunBudget(deadline=resolve_deadline())
                    if _stage_budget.is_limited:
                        print(f"[opt] {_stage_budget.describe()}")
                    from pyantigen.engine.Multistart import resolve_gradient
                    _gradient = resolve_gradient(optimizer_kwargs)
                    # A pool is offered if either the fast pass or the gradients
                    # may use one; each decides for itself whether to.
                    _pool_wanted = (n_workers != 1 and (
                        tri["parallel"] is not False or _gradient["parallel"] is not False))
                    try:
                        staged_start, start_records, multistart_report = _run_multistart_stage(
                            objective, starts, x0, bounds, scales, ms_method, ms_kw_raw,
                            tri, _resolve_multistart_limits(optimizer_kwargs),
                            n_fits=int(n_fits), method=method, fast=fast,
                            pool_builder=(_triage_pool if _pool_wanted else None),
                            n_workers_hint=n_workers,
                            fit_cache=fit_cache, budget=_stage_budget,
                            gradient=_gradient, analytic=_analytic)
                    except DeadlineReached as exc:
                        # Like the standard fit: nothing finished to hand the rest
                        # of the pipeline, so stop the run cleanly. The stage's
                        # checkpoint is saved; the same command continues it.
                        print(f"\n[opt] INCOMPLETE: this run reached its stop time "
                              f"during the multi-start stage ({exc}). Its progress is "
                              f"saved; relaunch the same command to continue.")
                        import sys
                        sys.exit(0)
                    finally:
                        _progress["driver_saves"] = _saves_before
                    _persist_stage_result(fit_cache, multistart_report, start_records,
                                          staged_start, x0_lin, scales)
                    # The stage's evaluations are not the standard fit's: a
                    # relaxed-tolerance score must not stand as its best-so-far.
                    _progress["best"] = float("inf")
                    _progress["best_x"] = None
                    _progress["best_dirty"] = False
                starts = starts[:1]
            if len(starts) == 1:
                x_start = x0 if staged_start is None else staged_start
                partial = fit_cache.load_partial() if fit_cache is not None else None
                if partial is not None:
                    # A previous launch of this same fit was killed before it
                    # returned. Its best point is a better start than x0 by
                    # exactly the work it did.
                    x_start = _to_opt_space(partial["x_lin"], scales)
                    msg = (f"[opt] resuming an unfinished fit from its best point "
                          f"(nll {partial.get('fun')}, after "
                          f"{partial.get('n_evals')} evaluation(s), saved "
                          f"{partial.get('saved')}) rather than from x0.")
                    if partial.get("nm_state") is not None:
                        msg += (" Its saved optimizer state will be reused: the "
                                "same search continues, and nothing already "
                                "evaluated is evaluated again.")
                    elif partial.get("nm_simplex") is not None:
                        msg += (" Its saved simplex (an older checkpoint, with no "
                                "function values) will be reused, at the cost of "
                                "re-evaluating it: n+1 evaluations.")
                    else:
                        msg += (" No optimizer state was saved for it; the simplex "
                                "is rebuilt around the best point, costing n+1 "
                                "evaluations rather than the hours.")
                    print(msg)

                # The resumable driver runs wherever there is somewhere to
                # keep its state and it implements what the spec asks for; it
                # is scipy's optimizer step for step, so nothing about the
                # answer depends on which one ran. Anything else is the plain
                # scipy call it always was.
                from pyantigen.engine.Nelder_mead import can_run
                use_driver = (
                    fit_cache is not None and method.lower() == "nelder-mead"
                    and can_run(opt_kw.get("options"),
                                {k: v for k, v in opt_kw.items()
                                 if k != "options"}))
                if use_driver:
                    from pyantigen.engine.Deadline import (
                        DeadlineReached, RunBudget, resolve_deadline,
                    )
                    budget = RunBudget(deadline=resolve_deadline())
                    if budget.is_limited:
                        print(f"[opt] {budget.describe()}")
                    _progress["driver_saves"] = True
                    try:
                        res = _run_fit_nelder_mead(
                            objective, x_start, bounds, opt_kw, scales,
                            fit_cache, partial, budget)
                    except DeadlineReached:
                        # Unlike a stopped profile -- which still has an anchor
                        # from an earlier fit and can report a partial curve --
                        # there is no res.x here at all, so nothing past this
                        # point (simulate-at-optimum, Wald, profile, plots) can
                        # run. The driver has already saved the state; the only
                        # honest thing left to do is stop cleanly rather than
                        # let an empty result fall through 150 lines of code
                        # that assume one exists.
                        print("\n[opt] INCOMPLETE: this run reached its stop "
                              "time before the fit converged. The optimizer "
                              "state is saved; relaunch the same command to "
                              "continue.")
                        import sys
                        sys.exit(0)
                else:
                    res = _local_minimize(objective, x_start, method, bounds, opt_kw,
                                          _analytic, scales)
            else:
                _summary = {}
                res, start_records, _best_start = _run_multistart(
                    objective, starts, method, bounds, opt_kw, scales,
                    summary=_summary, analytic=_analytic,
                )
                multistart_report = {"mode": "all-starts", **_summary}
                if res is None:
                    print("[opt] every multi-start fit failed; falling back to "
                          "a single fit from the spec's x0.")
                    res = _local_minimize(objective, x0, method, bounds, opt_kw,
                                          _analytic, scales)

        flush_progress_overlay()      # the one progress figure of this fit, at its best point
        if _debug_calls[0] > 3:
            elapsed = time.time() - _progress["t0"]
            print(f"\n  [opt] done — {_debug_calls[0]} evals in {elapsed:.0f}s"
                  f"  best={_progress['best']:.5g}")

        # res.x is in opt space; everything reported out is linear.
        x_lin_opt = _to_linear(res.x, scales)

        # Written now, before any diagnostic starts, because the diagnostics are
        # where a job on a preemptible partition spends its life and where it
        # gets killed. The optimum has to be on disk before that can happen or
        # the next launch fits it all over again.
        if fit_cache is not None and fit_source is None:
            if fit_cache.save_complete(
                    x_lin_opt, res.fun, param_names=param_names,
                    nit=getattr(res, "nit", None), nfev=getattr(res, "nfev", None),
                    success=bool(res.success), message=str(res.message),
                    x0_lin=[float(v) for v in np.atleast_1d(x0_lin)]):
                print(f"[opt] fitted optimum saved to {fit_cache.path}; a relaunch "
                      f"of this same fit will reuse it instead of refitting.")

        out = {
            "x": x_lin_opt, "fun": res.fun, "success": res.success,
            "message": res.message, "stats": {},
            "groups": sorted(selected_group_names),
            "nit":  getattr(res, "nit",  None),
            "nfev": getattr(res, "nfev", None),
            "timestamp": _progress_overlay_state.get("timestamp"),
            "parameter_scale": list(scales),
            "x0": list(np.asarray(x0_lin, dtype=float)),
            "fit_mode": fit_mode,
            # Path of the cached fit the optimum was taken from, or None when
            # the optimizer ran in this process.
            "fit_source": fit_source,
            # Every start and where it landed, so the spread that justified
            # (or did not justify) the extra fits is on the record.
            "starts": start_records,
            # What the multi-start did and found: the triage counts, the
            # reference set, and the basins the fits ended in. None at one start.
            "multistart": multistart_report,
            # The spec's n_starts, so that the result writer can tell a multi-start
            # run even when its report is not to hand (a reused fit from a cache
            # that predates the report).
            "n_starts": int(getattr(optimization_spec, "n_starts", 1) or 1),
        }

        param_dict = dict(zip(param_names, x_lin_opt.tolist()))
        best_results = {}
        # total_n and the effective parameter count are derived from the loss
        # blocks below, so that they and the objective can never disagree.

        # Simulate every replicate once at the optimum -- this is where passive
        # (plot-only) simulations get their curves, instead of on every eval.
        for sim_name, replicate in replicates.items():
            m = models[sim_name]
            res_dict = run_all(m["r"], sim_name, replicate, m["df_dict"],
                               set_parameters=set_params, parameters=param_dict)
            best_results.update(res_dict)

        # Every sigma_floor_from_data block calibrated its trusted window once,
        # on the LIVE run's first evaluation -- typically x0, a poor fit, so a
        # poor shape reference. Clearing here forces every one of them to
        # recalibrate against best_results (the converged fit) instead, right
        # before it's used for anything reported as "the" final result. This
        # also means every diagnostic after this point (nll_func_fixed, Wald,
        # profile likelihood, Sobol -- all of which route through the same
        # cache via collect_loss_blocks) sees one stable, better-calibrated
        # floor from here on, not the one the live search happened to start
        # with. See pyantigen.engine.Noise_floor.clear_cache.
        #
        # The one thing this does NOT retroactively fix is res.fun itself --
        # it was already returned by the live optimizer, minimized under the
        # OLD calibration, and can't be un-computed. total_loss_at_opt below
        # is the recalibrated equivalent, and replaces res.fun everywhere a
        # "final" total loss is reported (out["fun"], the print below, and the
        # diagnostic-vs-fit drift check), so those stay mutually consistent
        # with opt_blocks/sigma_by_block instead of anchored on a stale value.
        #
        # Not in fixed-sigma mode: there the floors the fit minimized under ARE its sigmas, and recalibrating
        # here would score the reported optimum and every later diagnostic (profile, Wald) with other sigmas
        # than the fit used. Recalibrating at the optimum is then a deliberate second pass
        # (pyantigen.engine.Floors.calibrate / compare), not a side effect of finishing a fit.
        _recalibrate_floors_at_optimum()

        # Blocks at the optimum. These are the same (SSE, n) the objective
        # accumulated, so the sigmas reported here are exactly the ones the
        # concentrated likelihood profiled out -- no second, differently-scaled
        # estimate that the diagnostics would then disagree with.
        #
        # This replaces a hand-rolled residual walk that estimated
        #     sigma = sqrt(SSE / (n_block - k/n_obs))
        # per block, which deducted the *whole* parameter count from *every*
        # block (4 arms x 4 parameters removed 16 df from 75 points, inflating
        # each sigma ~13% and widening every interval). The concentrated
        # likelihood wants the ML estimator sqrt(SSE/n) and no df correction --
        # a corrected sigma substituted back is no longer the profile
        # likelihood, and the 1.9207 threshold stops being exact.
        opt_contributions = set()
        opt_blocks = collect_loss_blocks(
            best_results, optimization_spec.groups, replicates, param_names,
            x_lin_opt, param_dict, seen=opt_contributions,
        )
        sigma_by_block = block_sigmas(opt_blocks)
        total_n = total_points(opt_blocks)
        k_eff = effective_k(param_names, opt_blocks)

        # The recalibrated stand-in for res.fun -- see the note above the
        # cache clear. Same convention as res.fun (include_constant=False),
        # so it's a drop-in replacement everywhere res.fun was "the" loss.
        total_loss_at_opt = concentrated_nll(opt_blocks)
        out["fun"] = total_loss_at_opt

        # Kept so the frozen-sigma path (evaluate_nll_fixed(concentrated=False))
        # and describe_nll_terms still resolve, and so archived runs remain
        # comparable. It no longer feeds the fit or any diagnostic.
        fixed_sigmas = {}
        for (block_key, _obs_label), sig in sigma_by_block.items():
            for _g in optimization_spec.groups.values():
                for _i, _e in enumerate(_g.get("loss_elements", [])):
                    if _e.get("simulation") == block_key:
                        _lcf = _e.get("loss_config")
                        _lc = _lcf(replicates[block_key]) if callable(_lcf) else _lcf
                        for _oc in (_lc or {}).get("observables", []):
                            if _short_obs_label(_pool_label_source(_oc["observed_variable"], _oc)) == _obs_label:
                                fixed_sigmas[(block_key, _oc["observed_variable"])] = sig

        _n_active_obs = 0
        for _g in optimization_spec.groups.values():
            for _e in _g.get("loss_elements", []):
                _sim = _e.get("simulation")
                if _sim not in replicates:
                    continue
                _lcf = _e.get("loss_config")
                _lc = _lcf(replicates[_sim]) if callable(_lcf) else _lcf
                _n_active_obs += len((_lc or {}).get("observables", []))

        if not opt_blocks:
            print()
            print("*** WARNING: no loss blocks resolved at the optimum. No observable "
                  "matched its data, so there is no likelihood to profile. ***")
            print()
        elif _n_active_obs and len(opt_contributions) < _n_active_obs:
            # Count CONTRIBUTIONS, not blocks. Comparing block count against
            # observable count reports a false miss the moment several elements
            # share a sigma_block -- twelve pooled arms are one block but twelve
            # contributions, and the earlier version called that "1 of 12
            # resolved".
            print()
            print(f"*** WARNING: {len(opt_contributions)} of {_n_active_obs} active "
                  f"observable(s) resolved to data. The rest contribute nothing to "
                  f"the likelihood — check their data_column / time_column mapping. ***")
            print()

        print(f"\n[fit] concentrated NLL at optimum: {total_loss_at_opt:.6g}"
              + (f"  (res.fun was {res.fun:.6g} before floor recalibration)"
                 if abs(total_loss_at_opt - float(res.fun)) > 1e-6 * max(1.0, abs(float(res.fun)))
                 else ""))
        _known = known_sigma_blocks(opt_blocks)
        _zero_cost = zero_cost_sigma_blocks(opt_blocks)
        _states = block_sigma_states(opt_blocks)
        print(f"[fit] {len(opt_blocks)} block(s), {total_n:.0f} points, "
              f"k={len(param_names)} parameters + "
              f"{len(opt_blocks) - len(_zero_cost)} estimated sigma(s) = {k_eff}"
              + (f"   ({len(_zero_cost)} zero-cost sigma(s): declared or "
                 f"floor-capped, not charged)" if _zero_cost else ""))
        for (block_key, obs_label), sig in sorted(sigma_by_block.items()):
            _, n_b, _ks, _floor = _unpack_block(opt_blocks[(block_key, obs_label)])
            tag = _states.get((block_key, obs_label), "estimated")
            print(f"    sigma[{block_key} · {obs_label}] = {sig:.4g}  "
                  f"(n={n_b:.0f}, {tag})")

        # PYANTIGEN_NLL_TERMS=1: the per-block contributions to the concentrated NLL at the optimum (the formula of describe_nll_terms), so two fits can be
        # compared block by block: one NLLTERM line per block (n, sigma, rms residual, contribution); NLLTERM_SUM adds them up.
        if os.environ.get("PYANTIGEN_NLL_TERMS"):
            _sum_terms = 0.0
            for (block_key, obs_label), _v in sorted(opt_blocks.items()):
                _sse, _n_t, _known_t, _floor_t = _unpack_block(_v)
                if _n_t <= 0:
                    continue
                _sg, _cost_t, _st = _block_sigma_resolution(_sse, _n_t, _known_t, _floor_t)
                if _st == "declared":
                    _c = _sse / (2.0 * _sg * _sg) + _block_log_sigma(_v)
                elif _st in ("floored_binding", "floored_free"):
                    _c = _n_t * np.log(_sg) + _sse / (2.0 * _sg * _sg)
                elif _st.startswith("clamped_"):
                    _c = block_term(_v).value
                else:
                    _c = 0.5 * _n_t * np.log(max(_sg * _sg, _SIGMA2_FLOOR))
                _sum_terms += float(_c)
                print(f"    NLLTERM|{block_key} · {obs_label}|n={_n_t:.0f}|sigma={_sg:.6g}|rms={np.sqrt(_sse / _n_t):.6g}|contrib={float(_c):.6f}")
            print(f"    NLLTERM_SUM|{_sum_terms:.6f}")

        # Estimating a variance from very few points is the one failure mode the
        # concentrated form introduces: a block's contribution is
        # (n/2)log(SSE/n), which runs to -inf as SSE -> 0, so a small block that
        # the model *can* drive to a near-exact fit will dominate the objective.
        # Shared parameters normally prevent that (no single block can be zeroed
        # on its own), so this is a warning rather than a guard -- it bites when
        # a block has few points and a parameter that is effectively private
        # to it. A declared sigma is bounded by construction and so exempt.
        _degen = [(bk, ob, _unpack_block(v)[1]) for (bk, ob), v in opt_blocks.items()
                  if 0 < _unpack_block(v)[1] < 2 and (bk, ob) not in _known]
        _tiny = [(bk, ob, _unpack_block(v)[1]) for (bk, ob), v in opt_blocks.items()
                 if 2 <= _unpack_block(v)[1] < _MIN_BLOCK_POINTS
                 and (bk, ob) not in _known]
        if _degen:
            print()
            print(f"*** WARNING: {len(_degen)} block(s) have a single data point. A "
                  f"variance cannot be estimated from one observation: the block's "
                  f"contribution is log|residual|, which is UNBOUNDED BELOW, so the "
                  f"optimizer can drive the objective to -inf by fitting that one "
                  f"point exactly. ***")
            for bk, ob, n in _degen:
                print(f"      {bk} · {ob}  (n={n:.0f})")
            print('    Fix by pooling: give these elements a shared '
                  '"sigma_block": "<name>" in the spec (or, for observables of one '
                  'simulation, "sigma_pool": "<name>" in the observable entries) so '
                  'they estimate one sigma together, or supply a known sigma for them.')
            print()
        if _tiny:
            print()
            print(f"*** NOTE: {len(_tiny)} block(s) have fewer than "
                  f"{_MIN_BLOCK_POINTS} points. Their sigma rests on very little "
                  f"data, and a block the model can fit almost exactly pulls the "
                  f"objective sharply negative: ***")
            for bk, ob, n in sorted(_tiny, key=lambda t: t[2]):
                print(f"      {bk} · {ob}  (n={n:.0f})")
            print('    Check that no parameter is private to one of these blocks. '
                  'Pooling arms that share a noise process via '
                  '"sigma_block": "<name>" (or, for observables of one simulation, '
                  '"sigma_pool": "<name>") is the usual fix, and it also stops each '
                  'one costing a parameter in AIC/BIC.')
            print()


        def nll_func_fixed(p):
            # Identical to the fit objective by construction: same blocks, same
            # concentrated form. That identity is the whole point -- it is what
            # makes res.x the minimizer of the curve the profile walks.
            return evaluate_nll_fixed(
                p, models, active_replicates, param_names, scales,
                optimization_spec.groups, optimization_spec.group_normalization,
                fixed_sigmas, model_text=model_text, paths=paths,
                events_dynamic=_events_dynamic, concentrated=True,
            )

        out["results_dict"] = best_results

        # Recorded on EVERY run, not just diagnostic ones. The blocks are already
        # in hand, so nll_proper / AIC / BIC / sigma cost no extra simulation --
        # and _NO_DIAGNOSTICS is the default path, the one whose parameters get
        # copied into the registry. Leaving its output unlabelled is how a number
        # ends up in the registry with nothing recorded about what produced it.
        out["stats"]["nll_proper"] = concentrated_nll(opt_blocks, include_constant=True)
        out["stats"]["aic"] = 2 * k_eff + 2 * out["stats"]["nll_proper"]
        out["stats"]["bic"] = (k_eff * np.log(max(total_n, 1))
                               + 2 * out["stats"]["nll_proper"])
        out["stats"]["k_effective"] = k_eff
        out["stats"]["n_data_points"] = total_n
        out["stats"]["fixed_sigmas"] = fixed_sigmas
        out["stats"]["block_sigmas"] = {
            f"{bk} · {ob}": sg for (bk, ob), sg in sigma_by_block.items()
        }
        out["stats"]["block_n"] = {
            f"{bk} · {ob}": _unpack_block(v)[1] for (bk, ob), v in opt_blocks.items()
        }

        _needs_diagnostics = (wald_analysis or slice_analysis
                              or profile_likelihood_analysis
                              or fast_profile_likelihood_analysis or sobol_analysis)

        # ── Parallel evaluation pool ──────────────────────────────────────
        # Every diagnostic below is a large batch of independent nll_func_fixed
        # calls, so it runs on a worker pool when one can be built. Falls back
        # to serial silently-but-loudly: the reason is always printed.
        evaluator = None
        if _needs_diagnostics and n_workers != 1:
            evaluator = _try_build_evaluator(
                model_text, paths, models, active_replicates, param_names, scales,
                optimization_spec, fixed_sigmas, _events_dynamic, n_workers,
                preequil_cache=preequil_ok,
            )
        out["stats"]["parallel"] = evaluator is not None

        _pool_state = {"evaluator": evaluator}

        def nll_batch(xs, label=None):
            """Evaluate many parameter vectors, in parallel when available.

            If the pool breaks mid-run — a worker segfaulting in the integrator
            leaves ProcessPoolExecutor permanently broken — fall back to serial
            for this and every later batch rather than losing hours of work.
            """
            ev = _pool_state["evaluator"]
            if ev is not None:
                try:
                    return ev.evaluate_batch(xs, label=label)
                except Exception as exc:
                    print(f"[pool] batch failed ({type(exc).__name__}: {exc}); "
                          f"falling back to serial evaluation for the rest of "
                          f"this run.")
                    try:
                        ev.shutdown()
                    except Exception:
                        pass
                    _pool_state["evaluator"] = None
                    out["stats"]["parallel"] = False
            return [nll_func_fixed(np.asarray(x, dtype=float)) for x in xs]

        try:
            if wald_analysis:
                # Cached only when profile checkpointing is on. That is the
                # same switch, and the same directory, as the points the
                # Hessian is computed in order to place.
                _attach_wald_stats(
                    out, nll_func_fixed, res.x, bounds, param_names,
                    scales=scales, nll_batch=nll_batch,
                    # groups_tag, not the profile's run_id: the Hessian is
                    # computed here, before the profile closure exists to
                    # supply one. They agree in every normal run, since the
                    # profile also falls back to groups_tag; a caller that
                    # passes an explicit run_id just puts the cache in a
                    # different directory, which costs sharing, not
                    # correctness -- the key is the fingerprint either way.
                    cache=_make_anchor_cache(
                        paths, groups_tag, param_names, res.x,
                        optimization_spec.groups, scales, model_text,
                        fixed_sigmas, bounds, enabled=settings_checkpoint,
                        sigma_bounds_hash=sigma_bounds_fingerprint(optimization_spec.groups, replicates),
                    ),
                )

            if slice_analysis or profile_likelihood_analysis or fast_profile_likelihood_analysis:
                # Re-evaluated rather than reusing a stored value: this asserts
                # that the diagnostic objective and the fit objective really do
                # agree at the optimum. They are the same function now, so a
                # mismatch here means the two paths have drifted apart and
                # every dNLL below would be measured from the wrong place.
                #
                # Anchored on total_loss_at_opt, not res.fun: the two are
                # expected to differ whenever floor recalibration (the cache
                # clear above) actually changed a block's sigma, which is not
                # drift -- nll_func_fixed routes through the same
                # already-recalibrated cache as opt_blocks, so it is
                # total_loss_at_opt this has to agree with. Comparing against
                # res.fun here would false-alarm on exactly the runs where
                # recalibration did something useful.
                nll_at_optimum = nll_func_fixed(res.x)
                drift = abs(nll_at_optimum - total_loss_at_opt)
                if drift > 1e-6 * max(1.0, abs(total_loss_at_opt)):
                    print()
                    print(f"*** WARNING: the diagnostic objective disagrees with the "
                          f"fit objective at the optimum by {drift:.4g} "
                          f"({nll_at_optimum:.8g} vs {total_loss_at_opt:.8g}). They are "
                          f"supposed to be the same function — every dNLL below is "
                          f"anchored on a value the fit did not minimize. ***")
                    print()
                out["stats"]["nll_at_optimum"] = nll_at_optimum

                def likelihood_slice_func(param_idx, n_points=20, range_factor=2.0):
                    return _run_likelihood_slice_single(
                        param_idx, nll_func_fixed, res.x, nll_at_optimum, param_names,
                        n_points=n_points, range_factor=range_factor, scales=scales,
                        nll_batch=nll_batch,
                    )

                if slice_analysis:
                    out["stats"]["likelihood_slice"] = likelihood_slice_func
                    # All parameters at once is the whole point: k x n_points
                    # independent evaluations with no dependencies between them.
                    out["stats"]["likelihood_slice_all"] = (
                        lambda n_points=20, range_factor=2.0:
                        _run_likelihood_slice_all(
                            nll_batch, res.x, nll_at_optimum, param_names,
                            n_points=n_points, range_factor=range_factor, scales=scales,
                        )
                    )

                if fast_profile_likelihood_analysis:
                    # One capped profile point per side at the slice crossing,
                    # through the pool and into the same checkpoint the full
                    # profile reads. See pyantigen.engine.Fast_profile.
                    if _pool_state["evaluator"] is None:
                        print("[opt] the fast profile needs the worker pool "
                              "(n_workers > 1); none was built, so nothing "
                              "was profiled.")
                    else:
                        out["stats"]["fast_profile_all"] = (
                            lambda round_evals=None, n_rounds=None,
                            near_zero_frac=None, run_id=None,
                            screen_span_decades=None,
                            screen_min_reach_decades=None,
                            screen_window_hi=None:
                            _run_fast_profile_with_checkpoint(
                                _pool_state["evaluator"], res.x, nll_at_optimum,
                                param_names, bounds, scales,
                                groups=optimization_spec.groups,
                                model_text=model_text, paths=paths,
                                method=profile_method,
                                optimizer_kwargs=profile_opt_kwargs,
                                wald_se=out["stats"].get("wald_se_opt"),
                                wald_cov=out["stats"].get("wald_cov"),
                                run_id=run_id or groups_tag,
                                checkpoint_enabled=settings_checkpoint,
                                fixed_sigmas=fixed_sigmas,
                                replicates=active_replicates,
                                round_evals=round_evals, n_rounds=n_rounds,
                                near_zero_frac=near_zero_frac,
                                screen_span_decades=screen_span_decades,
                                screen_min_reach_decades=(
                                    screen_min_reach_decades),
                                screen_window_hi=screen_window_hi,
                                sigma_by_block=sigma_by_block,
                            )
                        )
                elif profile_likelihood_analysis:
                    def true_profile_likelihood_func(param_idx, n_points=20, range_factor=2.0):
                        se_array = out["stats"].get("wald_se_opt")
                        wald_se_val = se_array[param_idx] if se_array is not None else None
                        return _run_pypesto_profile_single(
                            param_idx, nll_func_fixed, bounds, res.x, nll_at_optimum,
                            param_names, n_points=n_points, range_factor=range_factor,
                            fallback_func=likelihood_slice_func, wald_se_val=wald_se_val,
                            method=profile_method, optimizer_kwargs=profile_opt_kwargs,
                            scales=scales,
                        )
                    out["stats"]["profile_likelihood"]  = true_profile_likelihood_func

                    # Parallel, checkpointed alternative to the sequential
                    # walker. Model_optimize prefers this when a pool exists.
                    if os.environ.get("PYANTIGEN_PROFILE_BACKEND") == "amici":
                        # The profile stage on AMICI: one side per process (PYANTIGEN_PROFILE_SIDE), or every side
                        # in turn. No pool is involved; AMICI solver objects are not thread-safe.
                        from pyantigen.engine import Profile_amici as _PA
                        out["stats"]["profile_likelihood_all"] = (
                            lambda run_id=None, **_unused:
                            _run_amici_profile_stage(
                                res.x, param_names, bounds, scales, optimizer_kwargs,
                                models=models, replicates=active_replicates, groups=optimization_spec.groups,
                                x0_lin=x0_lin, bounds_lin=bounds_lin, model_text=model_text, paths=paths,
                                run_id=run_id or groups_tag, checkpoint_enabled=settings_checkpoint,
                                fixed_sigmas=fixed_sigmas, recheck=bool(os.environ.get("PYANTIGEN_PROFILE_RECHECK")),
                                side=_PA.side_from_env(len(param_names)), fit_method=method))
                    elif _pool_state["evaluator"] is not None:
                        out["stats"]["profile_likelihood_all"] = (
                            lambda n_grid=5, range_factor=2.0, se_span=4.0,
                            n_refine=4, run_id=None, warm_passes=1,
                            max_extend=8, extend_growth=2.0,
                            bracket_rtol=0.05, screen_span_decades=None,
                            screen_min_reach_decades=None,
                            open_from_screen=False, open_decades=None,
                            grid_spacing="linear", screen_window_hi=None,
                            adaptive_pass1=False, max_step_decades=0.7,
                            first_probe="max":
                            _run_parallel_profile_with_checkpoint(
                                _pool_state["evaluator"], res.x, nll_at_optimum,
                                param_names, bounds, scales,
                                groups=optimization_spec.groups,
                                model_text=model_text, paths=paths,
                                method=profile_method,
                                optimizer_kwargs=profile_opt_kwargs,
                                wald_se=out["stats"].get("wald_se_opt"),
                                n_grid=n_grid, range_factor=range_factor,
                                se_span=se_span, n_refine=n_refine,
                                run_id=run_id or groups_tag,
                                checkpoint_enabled=settings_checkpoint,
                                fixed_sigmas=fixed_sigmas,
                                warm_passes=warm_passes,
                                max_extend=max_extend,
                                extend_growth=extend_growth,
                                bracket_rtol=bracket_rtol,
                                screen_span_decades=screen_span_decades,
                                screen_min_reach_decades=(
                                    screen_min_reach_decades),
                                replicates=active_replicates,
                                sigma_by_block=sigma_by_block,
                                open_from_screen=open_from_screen,
                                open_decades=open_decades,
                                grid_spacing=grid_spacing,
                                screen_window_hi=screen_window_hi,
                                adaptive_pass1=adaptive_pass1,
                                max_step_decades=max_step_decades,
                                first_probe=first_probe,
                            )
                        )

            if sobol_analysis:
                from pyantigen.engine.Sensitivity_analysis import run_sobol_analysis
                skwargs = sobol_kwargs or {}
                out["stats"]["sobol"] = run_sobol_analysis(
                    nll_func_fixed, param_names, bounds, res.x,
                    nll_batch=nll_batch, **skwargs
                )
        except Exception as e:
            import traceback
            print(f"Warning: diagnostics failed: {e}")
            traceback.print_exc()
        finally:
            # The closures above are consumed by Model_optimize *after* this
            # function returns, so the pool cannot be torn down here. Hand it to
            # the caller and let it close the pool once plotting is done.
            if _pool_state["evaluator"] is not None:
                out["stats"]["_evaluator"] = _pool_state["evaluator"]

        out["r"] = list(models.values())[0]["r"] if models else None
        return out

    # The legacy / flat replicate route lived here until 2026-09-09: roughly
    # 500 lines that selected replicates by a per-replicate "Opt_group" key and
    # ran one optimization per group, so that e.g. four antibodies could be
    # fitted in one process.
    #
    # Removed because nothing could reach it. Model_run always passes an
    # Optimization dataclass, which takes the spec route above, and every entry
    # in OPTIMIZATION_REGISTRY resolves to one. It also carried the second
    # source of truth for which replicates are scored, which is what let
    # OPTIMIZATION_microglia_clearance name its groups after drugs while every
    # Figure5 replicate said "Figure5" -- a fit that would have scored nothing,
    # silently, had this route been live.
    #
    # Running several independent fits is a job for several invocations, which
    # is also how they get their own logs, their own fit-cache entries and
    # their own wall-clock budget.
    raise TypeError(
        "run_optimization_from_groups requires an optimization_spec. The "
        "legacy route that selected replicates by each replicate's 'Opt_group' "
        "was removed on 2026-09-09; build an Optimization spec whose groups' "
        "loss_elements name the simulations to score, and run one invocation "
        "per fit."
    )



# ---------------------------------------------------------------------------
# Legacy / standalone helpers (kept for backward compatibility)
# ---------------------------------------------------------------------------

def predict_concentrations(params, observable_data, model, param_names, observable_defs=None):
    """
    Simulate the model with given parameters and return predicted concentrations
    for multiple observables.
    """
    model.reset()
    for name, value in zip(param_names, params):
        model[name] = value

    try:
        model.setIntegrator('cvode')
        model.integrator.absolute_tolerance = 1e-8
        _model_cache.put(model, "_scalar_abs_tol", 1e-8)
        # This helper takes no solver settings, so it cannot ask for pinning.
        # Drop any policy an earlier configure_integrator left on the model, or
        # its reference scale -- taken for a different parameter vector -- would
        # keep pinning here.
        _model_cache.put(model, "_tolerance_policy", None)
        model.integrator.relative_tolerance = 1e-8
        model.integrator.setValue('stiff', True)
        model.integrator.variable_step_size = True
        model.integrator.setValue('initial_time_step', 1e-6)
        model.integrator.setValue('maximum_num_steps', 100000)
    except Exception:
        pass

    if isinstance(observable_data, dict):
        predictions    = {}
        all_observables = list(observable_data.keys())
        all_times       = [obs_data['times'] for obs_data in observable_data.values()]
        if not all_times or all(len(t) == 0 for t in all_times):
            return {obs_id: np.array([]) for obs_id in all_observables}

        max_time = float(max(t.max() for t in all_times if len(t) > 0))

        try:
            observed_species = (['time'] + list(model.getFloatingSpeciesIds())
                                + list(model.getBoundarySpeciesIds())
                                + list(model.getAssignmentRuleIds()))
            from pyantigen.engine.Simulate import safe_simulate
            block = {
                "start": 0.0,
                "end": 1.0,
                "n_points": 2,
                "variable_step_size": True
            }
            test_result, _ = safe_simulate(model, block, observed_species)
            available_variables = set(test_result.colnames) - {'time'}
        except Exception:
            try:
                available_variables = set(
                    list(model.getFloatingSpeciesIds())
                    + list(model.getBoundarySpeciesIds())
                    + list(model.getAssignmentRuleIds())
                )
            except Exception:
                available_variables = set()
                warnings.warn("Could not determine available variables from model")

        variables_to_simulate  = ['time']
        formulas_to_evaluate   = {}
        parameters_in_formulas = set()

        import re
        for obs_id in all_observables:
            formula = (observable_defs[obs_id].get('observableFormula', obs_id)
                       if observable_defs and obs_id in observable_defs else obs_id)
            if obs_id in available_variables:
                if obs_id not in variables_to_simulate:
                    variables_to_simulate.append(obs_id)
            else:
                formulas_to_evaluate[obs_id] = formula
                for var in re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*)\b', formula):
                    if var not in ('time', 'and', 'or', 'not', 'if', 'else',
                                   'True', 'False', 'None', 'np', 'numpy'):
                        if var in available_variables:
                            if var not in variables_to_simulate:
                                variables_to_simulate.append(var)
                        else:
                            parameters_in_formulas.add(var)

        n_points = max(10000, sum(len(t) for t in all_times) * 100)
        try:
            from pyantigen.engine.Simulate import safe_simulate
            block = {
                "start": 0.0,
                "end": max_time,
                "n_points": n_points,
                "variable_step_size": True
            }
            result, _ = safe_simulate(model, block, variables_to_simulate)
        except Exception as e:
            warnings.warn(f"Simulation error: {e}")
            for obs_id, obs_data in observable_data.items():
                predictions[obs_id] = np.zeros_like(obs_data['times'])
            return predictions

        time_sim    = result['time']
        result_cols = set(getattr(result, 'colnames',
                                  result.keys() if hasattr(result, 'keys') else []))

        for obs_id, obs_data in observable_data.items():
            times = obs_data['times']
            if obs_id in formulas_to_evaluate:
                formula = formulas_to_evaluate[obs_id]
                try:
                    cols      = getattr(result, 'colnames', result.keys())
                    namespace = {col: result[col] for col in cols}
                    for pn in list(param_names) + list(parameters_in_formulas):
                        if pn not in namespace:
                            try:
                                namespace[pn] = model[pn]
                            except Exception:
                                pass
                    try:
                        for pid in model.getGlobalParameterIds():
                            if pid not in namespace:
                                try:
                                    namespace[pid] = model[pid]
                                except Exception:
                                    pass
                    except Exception:
                        pass
                    namespace.update({'np': np, 'numpy': np})
                    obs_values = eval(formula, namespace, {})
                    if np.isscalar(obs_values):
                        obs_values = np.full_like(time_sim, obs_values)
                    predictions[obs_id] = np.interp(times, time_sim, obs_values)
                except Exception as e:
                    warnings.warn(f"Could not evaluate formula for {obs_id}: {formula}. Error: {e}")
                    predictions[obs_id] = np.zeros_like(times)
            elif obs_id in result_cols:
                predictions[obs_id] = np.interp(times, time_sim, result[obs_id])
            else:
                warnings.warn(f"Observable {obs_id} not found in simulation results")
                predictions[obs_id] = np.zeros_like(times)

        return predictions

    # Legacy single-observable path
    if isinstance(observable_data, (list, tuple)) and len(observable_data) == 2:
        observed_var, times = observable_data
    else:
        raise ValueError("Legacy format requires (observed_var, times) tuple")
    from pyantigen.engine.Simulate import safe_simulate
    block = {
        "start": 0.0,
        "end": times[-1],
        "n_points": len(times)*1000,
        "variable_step_size": True
    }
    result, _ = safe_simulate(model, block, ['time', observed_var])
    return np.interp(times, result['time'], result[observed_var])


def neg_log_likelihood(params, observable_data, model, param_names, observable_defs=None):
    if np.any(params <= 0):
        return 1e10
    try:
        predictions = predict_concentrations(params, observable_data, model, param_names, observable_defs)
        total_nll = 0.0
        for obs_id, obs_data in observable_data.items():
            pred      = predictions[obs_id]
            residuals = obs_data['values'] - pred
            sigma2    = max(np.var(residuals), 1e-6)
            total_nll += -np.sum(stats.norm.logpdf(obs_data['values'], loc=pred, scale=np.sqrt(sigma2)))
        return total_nll
    except Exception as e:
        warnings.warn(f"Error in neg_log_likelihood: {e}")
        return 1e10


def neg_log_likelihood_fixed_sigma(params, observable_data, model, param_names,
                                   sigmas, observable_defs=None):
    if np.any(params <= 0):
        return 1e10
    try:
        predictions = predict_concentrations(params, observable_data, model, param_names, observable_defs)
        total_nll = 0.0
        for obs_id, obs_data in observable_data.items():
            sigma     = sigmas.get(obs_id, 1e-6) if isinstance(sigmas, dict) else sigmas
            total_nll += -np.sum(stats.norm.logpdf(
                obs_data['values'], loc=predictions[obs_id], scale=sigma))
        return total_nll
    except Exception as e:
        warnings.warn(f"Error in neg_log_likelihood_fixed_sigma: {e}")
        return 1e10


def likelihood_slice(param_idx, params_estimated, observable_data, model,
                     param_names, sigmas, observable_defs=None,
                     n_points=20, range_factor=2.0):
    param_values = np.linspace(
        params_estimated[param_idx] / range_factor,
        params_estimated[param_idx] * range_factor,
        n_points,
    )
    nll_values = []
    for val in param_values:
        p_test             = params_estimated.copy()
        p_test[param_idx]  = val
        nll_values.append(neg_log_likelihood_fixed_sigma(
            p_test, observable_data, model, param_names, sigmas, observable_defs))
    return param_values, np.array(nll_values)


def profile_ci_status(param_vals, nll_vals_rel, lo, hi, flat_tol=1e-3):
    """Why a bound is missing: 'ok', 'flat', 'open_lower', 'open_upper', 'open'.

    A bare nan told you nothing -- "this parameter is structurally
    non-identifiable" and "the grid was too narrow to reach the threshold" both
    came out as None, and they call for opposite responses (drop or fix the
    parameter, versus widen se_span and re-run).
    """
    y = np.asarray(nll_vals_rel, dtype=float)
    if y.size == 0:
        return "empty"
    if np.ptp(y) < flat_tol:
        return "flat"
    missing_lo = not np.isfinite(lo)
    missing_hi = not np.isfinite(hi)
    if missing_lo and missing_hi:
        return "open"
    if missing_lo:
        return "open_lower"
    if missing_hi:
        return "open_upper"
    return "ok"


def _extract_profile_ci(param_vals, nll_vals_rel, threshold=1.9207):
    """Interpolate lower/upper CI bounds where ΔNLL crosses threshold (default 95%).

    The threshold is a height above the profile's *own* minimum, so the search
    starts at ``argmin`` and walks outward. Callers must hand in traces that are
    already anchored on the shared profile minimum, or this and the stepping
    rule will disagree about where the crossing is.
    """
    mle_idx = int(np.argmin(nll_vals_rel))
    lo, hi = float('nan'), float('nan')
    for i in range(mle_idx - 1, -1, -1):
        if nll_vals_rel[i] >= threshold:
            x0, x1 = param_vals[i], param_vals[i + 1]
            y0, y1 = nll_vals_rel[i], nll_vals_rel[i + 1]
            if y1 != y0:
                lo = x0 + (threshold - y0) * (x1 - x0) / (y1 - y0)
            break
    for i in range(mle_idx + 1, len(nll_vals_rel)):
        if nll_vals_rel[i] >= threshold:
            x0, x1 = param_vals[i - 1], param_vals[i]
            y0, y1 = nll_vals_rel[i - 1], nll_vals_rel[i]
            if y1 != y0:
                hi = x0 + (threshold - y0) * (x1 - x0) / (y1 - y0)
            break
    return lo, hi

