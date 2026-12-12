"""The fitted optimum, saved the moment the fit ends and reused on relaunch.

The profile is anchored on the fit that precedes it: every point is centred on
``res.x`` and every dNLL is measured against ``nll(res.x)``. Inside one process
that anchor is simply handed from the fit to the profile. The problem is the
process does not survive. On a preemptible partition the whole script is
restarted every 4-5 hours, and a restart with ``fit_mode="optimize"`` used to
re-run the fit from the spec's x0 -- hours of serial Nelder-Mead charged again
on every link, before a single profile point could start.

That refit is also what put the profile's checkpoint at risk. The checkpoint
directory is named from a hash that includes the optimum, so a refit that lands
even six significant figures away from the last one opens a *new* directory and
the profile starts over. Nelder-Mead from an identical start is deterministic,
so in practice the refit usually lands on the same point; but "usually" is not
a property a five-day run should rest on.

So the fit is cached. The key is the *problem* -- model text, parameter names,
the spec's x0, bounds, scaling, groups, method, the optimizer's own settings,
the multi-start configuration, the solver settings and the data -- and the
value is where the fit landed. A relaunch that poses the same problem gets the
same answer without paying for it; any change in the problem is a miss, and
the fit runs as it always has.

Two records live under one key:

* ``complete`` -- a fit that returned. Reused as the optimum outright.
* ``partial`` -- a fit that has not returned. Always the best point seen so far,
  so a fit killed at hour three restarts from hour three's best point rather
  than from x0. For Nelder-Mead it also carries ``nm_state``, the optimizer's
  complete state (pyantigen.engine.Nelder_mead), written every few seconds by the fit
  driver: a restart then continues the exact search, repeating no evaluation,
  and a kill costs the evaluation in flight. Records written before that
  existed carry at most a simplex (``nm_simplex``), which restarts the search
  from that shape at the cost of n+1 evaluations to re-measure it.

Layout::

    results/<MODEL>/fits/<tag>_<model_hash>_<fit_hash>.json

beside the ``profiles/`` tree the checkpoint uses, and following the same
write-temp-then-rename discipline: a kill mid-write leaves a temp file, never
a truncated record.
"""

import hashlib
import json
import os
import time
from datetime import datetime

import numpy as np

from pyantigen.engine.Profile_checkpoint import _safe_name, sweep_stale_temp_files

# Bumped when the meaning of a stored record changes, so old files miss.
_FORMAT = "fit-v1"

# How often the partial record may be rewritten. An evaluation costs tens of
# seconds on the specs this exists for, so once a minute is at most one write
# per few evaluations and negligible against them; on a toy problem that runs
# thousands of evaluations a second it stops the objective becoming a disk
# benchmark.
PARTIAL_SAVE_INTERVAL_S = 60.0

# The same for the Nelder-Mead state, which is the record a kill is recovered
# from, so it is written more often: at ~20 s an evaluation this is about one
# write per iteration, and a kill loses the evaluation in flight.
NM_STATE_SAVE_INTERVAL_S = 15.0


def _json_default(obj):
    """Make optimizer settings hashable: arrays to lists, the rest to repr."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return repr(obj)


def data_fingerprint(models):
    """Hash of every data table the objective reads.

    Nothing else in the fingerprint sees the data: the model text and the spec
    say which files are read, not what is in them. Editing a data file changes
    the objective without changing anything a hash of the code would notice,
    and a cached optimum for the *old* data would then anchor a profile of the
    new one. The tables are already loaded on every replicate by the time the
    fit could be looked up, so hashing their contents is cheap.

    Every value that cannot be hashed contributes its type name only. That is a
    weaker key, not a broken one, and it is deterministic, which is what makes
    a stale record a miss rather than a wrong hit.
    """
    h = hashlib.sha256()

    def _feed(v):
        if v is None:
            h.update(b"None")
        elif hasattr(v, "to_csv"):
            # pandas: the CSV text is a stable, complete rendering.
            h.update(v.to_csv(index=True).encode("utf-8"))
        elif isinstance(v, np.ndarray):
            h.update(repr(v.shape).encode("utf-8"))
            h.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=str):
                h.update(str(k).encode("utf-8"))
                _feed(v[k])
        elif isinstance(v, (list, tuple)):
            for item in v:
                _feed(item)
        elif isinstance(v, (str, bytes, int, float, bool, np.generic)):
            h.update(repr(v).encode("utf-8"))
        else:
            h.update(type(v).__name__.encode("utf-8"))

    for sim_name in sorted(models or {}, key=str):
        h.update(str(sim_name).encode("utf-8"))
        try:
            _feed((models[sim_name] or {}).get("df_dict"))
        except Exception:
            h.update(b"unhashable")
    return h.hexdigest()[:16]


def parameter_fingerprint(models, exclude=()):
    """Hash of every model parameter that is held, not fitted, as each replicate starts a run.

    A project can set values after the model text is read (an ``Update_parameters`` hook, a registry), so neither the model
    hash nor the spec sees them. The values are read from the baseline each model recorded just after that hook ran, with
    the fitted parameters left out (their start is in ``x0``) and the assignment-rule parameters left out (they follow
    from the others).
    """
    from pyantigen.engine import Model_cache as _model_cache
    skip = set(exclude)
    h = hashlib.sha256()
    for name in sorted(models or {}, key=str):
        h.update(str(name).encode("utf-8"))
        base = _model_cache.get((models[name] or {}).get("r"), "_pyantigen_param_baseline")
        if base is None:
            h.update(b"no-baseline")
            continue
        ids, idx, vals = base
        for j, v in zip(idx, vals):
            if ids[j] not in skip:
                h.update(f"{ids[j]}={float(v)!r};".encode("utf-8"))
    return h.hexdigest()[:16]


def loss_fingerprint(groups, replicates):
    """Hash of the loss configuration of every scored block: observables, declared sigmas, weights.

    ``groups`` carry the key names only in :func:`fit_fingerprint`, but a loss config (a dict, or a function of the
    replicate that returns one) holds what the fit minimizes -- the declared sigma of a block among it -- so a changed
    value is a different fit. Functions are hashed by name; whatever cannot be read contributes its type name, which is
    deterministic and so makes a stale record a miss.
    """
    def _norm(v):
        if isinstance(v, dict):
            return {str(k): _norm(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
        if isinstance(v, (list, tuple)):
            return [_norm(x) for x in v]
        if isinstance(v, (bool, str)) or v is None:
            return v
        if isinstance(v, (int, float, np.integer, np.floating)):
            return round(float(v), 12) if np.isfinite(float(v)) else None
        if callable(v):
            return f"<{getattr(v, '__module__', '')}.{getattr(v, '__qualname__', type(v).__name__)}>"
        return f"<{type(v).__name__}>"

    out = {}
    for g_name, g in sorted((groups or {}).items(), key=lambda kv: str(kv[0])):
        elems = []
        for elem in (g or {}).get("loss_elements", []):
            e = {k: _norm(v) for k, v in elem.items() if k != "loss_config"}
            fn = elem.get("loss_config")
            sims = elem.get("simulations") or [elem.get("data_simulation") or elem.get("simulation")]
            try:
                sim = next(s for s in sims if s in (replicates or {}))
                e["loss_config"] = _norm(fn(replicates[sim]) if callable(fn) else fn)
            except Exception:
                e["loss_config"] = _norm(fn)
            elems.append(e)
        out[str(g_name)] = elems
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def fit_fingerprint(param_names, x0_lin, bounds_lin, scales, groups, model_text,
                    method, optimizer_kwargs, n_starts=1, start_seed=None,
                    search_decades=None, solver_hash=None, data_hash=None,
                    start_sampler="lhs", parameter_hash=None, loss_hash=None,
                    sigma_bounds_hash=None):
    """Hashes identifying a fit *problem*, before it has been solved.

    Deliberately distinct from :func:`pyantigen.engine.Profile_checkpoint.spec_fingerprint`,
    which hashes the *answer* (the optimum) and so cannot be used to look the
    answer up. Everything that decides where Nelder-Mead lands from here is
    included; nothing that only decides what is done with the result (the
    profile's own settings, the diagnostics requested) is.

    x0 is in the key on purpose. Two fits from different starting points are
    two different fits -- Nelder-Mead is local -- and copying fitted values
    into the registry, which is how this project moves a fit forward, changes
    x0 and so asks for a fresh fit from there. That is the right behaviour;
    the cache is for the *same* launch repeated, not for skipping fits.
    """
    model_hash = hashlib.sha256((model_text or "").encode("utf-8")).hexdigest()[:16]

    def _r(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return round(v, 12) if np.isfinite(v) else None

    kwargs = dict(optimizer_kwargs or {})
    # The sigma rule decides what the fit minimizes. It is hashed from the mode in force (the spec key or the
    # environment variable), and only when it is not the default, so existing fits keep their hash.
    kwargs.pop("sigma_floor", None)
    from pyantigen.engine.Optimize import sigma_floor_mode
    _sigma_mode = sigma_floor_mode()
    # Profile-only keys configure what happens after the fit, not the fit.
    for k in ("profile_method", "profile_optimizer_kwargs", "profile_grid",
              "profile_without_opt"):
        kwargs.pop(k, None)
    # The multi-start stage decides where the fit starts, which matters only
    # when there is more than one start. Dropped otherwise so that giving every
    # spec a default stage does not invalidate the fits already cached.
    if int(n_starts or 1) <= 1:
        for k in ("multistart_method", "multistart_optimizer_kwargs",
                  "multistart_limits", "multistart_triage", "multistart_gradient"):
            kwargs.pop(k, None)

    key = {
            "format": _FORMAT,
            "param_names": list(param_names),
            "x0": [_r(v) for v in np.atleast_1d(x0_lin)],
            "bounds": None if bounds_lin is None else [
                None if b is None else [_r(v) for v in b] for b in bounds_lin
            ],
            "scales": list(scales),
            "groups": sorted(groups.keys()) if hasattr(groups, "keys") else None,
            "method": str(method).lower(),
            "optimizer_kwargs": kwargs,
            "n_starts": int(n_starts or 1),
            "start_seed": start_seed,
            "search_decades": search_decades,
            "solver": solver_hash,
            "data": data_hash,
    }
    if _sigma_mode != "cap":
        key["sigma_floor"] = _sigma_mode
    # Clamped sigmas (Optimize.sigma_bounds_fingerprint): their bounds and factors decide what the fit minimizes. Present
    # only when some observable sets sigma_bounds, sigma_factor or sigma_factor_column, so every other fit keeps its hash.
    if sigma_bounds_hash is not None:
        key["sigma_bounds"] = str(sigma_bounds_hash)
    # Held parameter values and the loss configuration (see parameter_fingerprint, loss_fingerprint). Left out when not
    # given, so callers without the replicates in hand keep the hash they had.
    if parameter_hash is not None:
        key["held_parameters"] = parameter_hash
    if loss_hash is not None:
        key["loss"] = loss_hash
    # Left out at the default so fits cached before the sampler existed keep
    # their hash, and left out at one start, where nothing is sampled, so that
    # a project-wide default of "sobol" does not invalidate single-start fits.
    if int(n_starts or 1) > 1 and (start_sampler or "lhs") != "lhs":
        key["start_sampler"] = start_sampler
    blob = json.dumps(key, sort_keys=True, default=_json_default)
    fit_hash = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    return model_hash, fit_hash


class FitCache:
    """Reads and writes the fitted optimum for one fit problem."""

    def __init__(self, root, tag, model_hash, fit_hash, n_params, enabled=True):
        self.enabled = bool(enabled and root)
        self.model_hash = model_hash
        self.fit_hash = fit_hash
        self.n_params = int(n_params)
        self.dir = os.path.join(root, "fits") if root else None
        self._name = f"{_safe_name(tag)}_{model_hash[:8]}_{fit_hash[:8]}.json"
        self._last_partial_save = 0.0
        if self.enabled and self.dir:
            try:
                os.makedirs(self.dir, exist_ok=True)
                sweep_stale_temp_files(self.dir)
            except OSError:
                self.enabled = False

    @property
    def path(self):
        return os.path.join(self.dir, self._name) if self.dir else None

    # -- reading -----------------------------------------------------------

    def _read(self):
        """The record on disk, or None on any miss.

        Every failure is a miss rather than an error: a corrupt or stale file
        must cost the refit it was meant to save, never the run.
        """
        if not (self.enabled and self.path and os.path.exists(self.path)):
            return None
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return None
        if (not isinstance(data, dict)
                or data.get("format") != _FORMAT
                or data.get("model_hash") != self.model_hash
                or data.get("fit_hash") != self.fit_hash
                or int(data.get("n_params") or -1) != self.n_params):
            return None
        return data

    def _vector(self, block):
        if not isinstance(block, dict):
            return None
        try:
            x = np.asarray(block.get("x_lin"), dtype=float)
        except (TypeError, ValueError):
            return None
        if x.shape != (self.n_params,) or not np.all(np.isfinite(x)):
            return None
        return x

    def _calibration_point(self, block):
        """Where the noise floors were first calibrated, or None on any miss."""
        if not isinstance(block, dict) or block.get("cal_x_lin") is None:
            return None
        return self._vector({"x_lin": block.get("cal_x_lin")})

    def _de_state(self, block):
        """The saved differential-evolution state, validated, or None on any miss.

        A miss costs the exact resume of the global search and nothing else: it
        restarts from a fresh population seeded with the best point on record.
        """
        if not isinstance(block, dict):
            return None
        from pyantigen.engine.Differential_evolution import state_from_json
        return state_from_json(block.get("de_state"), self.n_params)

    def _nm_state(self, block):
        """The saved Nelder-Mead state, validated, or None on any miss.

        A miss costs the exact resume and nothing else: the fit falls back to
        the legacy simplex or to its best point. Never a reason to fail the run.
        """
        if not isinstance(block, dict):
            return None
        from pyantigen.engine.Nelder_mead import state_from_json
        return state_from_json(block.get("nm_state"), self.n_params)

    def _simplex(self, block):
        """A simplex from a record written before ``nm_state`` existed, or None.

        In opt space. A miss here costs exactly what it always cost before this
        existed: the fit resumes from its best point and rebuilds a simplex around
        it in n+1 evaluations, rather than resuming its exact search path. Never
        a reason to fail the run over -- a corrupt or wrongly-shaped array is
        silently equivalent to no simplex having been saved at all.
        """
        if not isinstance(block, dict):
            return None
        raw = block.get("nm_simplex")
        if raw is None:
            return None
        try:
            sim = np.asarray(raw, dtype=float)
        except (TypeError, ValueError):
            return None
        if (sim.ndim != 2 or sim.shape[0] != self.n_params + 1
                or sim.shape[1] != self.n_params or not np.all(np.isfinite(sim))):
            return None
        return sim

    def load_complete(self):
        """A finished fit for this problem: ``{"x_lin", "fun", ...}`` or None."""
        data = self._read()
        if data is None:
            return None
        block = data.get("complete")
        x = self._vector(block)
        if x is None:
            return None
        out = dict(block)
        out["x_lin"] = x
        out["path"] = self.path
        return out

    def load_partial(self):
        """The best point of an unfinished fit, or None.

        ``nm_state`` in the returned dict is the optimizer's complete state, as
        :func:`pyantigen.engine.Nelder_mead.state_from_json` returns it, when one was saved
        and still matches ``n_params``, else None. ``nm_simplex`` is the older,
        simplex-only form, likewise validated (an ``np.ndarray`` in opt space).
        A caller never has to re-validate what this already checked.
        """
        data = self._read()
        if data is None:
            return None
        block = data.get("partial")
        x = self._vector(block)
        if x is None:
            return None
        out = dict(block)
        out["x_lin"] = x
        out["nm_state"] = self._nm_state(block)
        out["de_state"] = self._de_state(block)
        out["cal_x_lin"] = self._calibration_point(block)
        out["nm_simplex"] = self._simplex(block)
        out["path"] = self.path
        return out

    # -- writing -----------------------------------------------------------

    def _write(self, data):
        if not (self.enabled and self.path):
            return False
        data = dict(data)
        data.update({
            "format": _FORMAT,
            "model_hash": self.model_hash,
            "fit_hash": self.fit_hash,
            "n_params": self.n_params,
        })
        tmp = f"{self.path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
            os.replace(tmp, self.path)
            return True
        except (OSError, TypeError, ValueError):
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return False

    @staticmethod
    def _block(x_lin, fun, **extra):
        block = {
            "x_lin": [float(v) for v in np.atleast_1d(x_lin)],
            "fun": None if fun is None or not np.isfinite(fun) else float(fun),
            "saved": datetime.now().isoformat(timespec="seconds"),
        }
        block.update(extra)
        return block

    def save_complete(self, x_lin, fun, param_names=None, **extra):
        """Record a finished fit. Clears any partial record: it is superseded."""
        if not self.enabled:
            return False
        block = self._block(x_lin, fun, **extra)
        if param_names is not None:
            # Registry-shaped, so the file is readable by a person too.
            block["parameters"] = {
                str(n): float(v) for n, v in zip(param_names, np.atleast_1d(x_lin))
            }
        data = self._read() or {}
        data.pop("partial", None)
        data["complete"] = block
        return self._write(data)

    def save_stage(self, state):
        """Checkpoint of the multi-start stage in progress.

        Written after every candidate scored and every local fit finished, so a
        kill costs the evaluation or fit in flight and nothing before it. Kept
        under its own key: the stage is not the fit, and the fit's partial must
        not appear until the stage is over (see ``_persist_stage_result``). Must
        already be plain JSON data.
        """
        if not self.enabled:
            return False
        data = self._read() or {}
        data["multistart_stage"] = state
        return self._write(data)

    def load_stage(self):
        """The stage checkpoint :meth:`save_stage` kept, or None."""
        data = self._read()
        block = data.get("multistart_stage") if data else None
        return block if isinstance(block, dict) else None

    def clear_stage(self):
        """Drop the stage checkpoint, once the stage's result is on record."""
        if not self.enabled:
            return False
        data = self._read()
        if not data or "multistart_stage" not in data:
            return False
        data.pop("multistart_stage")
        return self._write(data)

    def save_multistart(self, report):
        """Keep the multi-start stage's report with the fit it produced.

        Stored beside the ``complete``/``partial`` records, not inside them, so it
        survives both: a relaunch that resumes the standard fit skips the stage,
        and one that reuses a finished fit skips both, yet the result written at
        the end should still say how the starting point was found. *report* must
        already be plain JSON data (see ``Multistart.json_safe``).
        """
        if not self.enabled:
            return False
        data = self._read() or {}
        data["multistart"] = report
        return self._write(data)

    def load_multistart(self):
        """The report :meth:`save_multistart` kept, or None."""
        data = self._read()
        block = data.get("multistart") if data else None
        return block if isinstance(block, dict) else None

    def save_partial(self, x_lin, fun, n_evals=None, force=False, nm_state=None,
                     interval=None, de_state=None, cal_x_lin=None):
        """Record the best point so far, at most once per *interval*.

        Never overwrites a ``complete`` record: a finished fit is strictly
        better information than any point along the way to it, and a partial
        from a *later* process (a relaunch that found no complete record yet,
        then raced one that did) must not demote it.

        *nm_state*, when given, is the optimizer's state as
        :func:`pyantigen.engine.Nelder_mead.state_to_json` returns it -- plain lists and
        numbers -- and is what lets a resumed fit continue its exact
        Nelder-Mead search instead of rebuilding a simplex from the best point.
        It carries its own evaluation and iteration counts, so a resume's
        allowance is what remains of the spec's budget rather than a fresh one.
        A best-point-only write (no *nm_state*) leaves a saved state alone
        rather than erasing it, so the two writers cannot undo each other.

        *de_state* is the differential-evolution search's state
        (:func:`pyantigen.engine.Differential_evolution.state_to_json`). A fit that runs
        that search and then polishes with Nelder-Mead writes both, in turn, and
        each write keeps the other's block: a ``nm_state`` on record therefore
        means the search finished and the polish is what a resume continues.

        *cal_x_lin* is the parameter vector (linear units) at which the run's noise
        floors were first calibrated. The objective is NOT the same function in
        every process: pyantigen.engine.Noise_floor calibrates a floored observable on the
        first call it sees and freezes the result, so a process that resumes a fit
        and evaluates the best point first calibrates *there*, and scores every
        vector differently from the process that wrote the saved energies. The
        first writer wins and later writes keep it, so a resume can re-evaluate
        exactly this point, before anything else, and be scoring against the same
        floors again.
        """
        if not self.enabled:
            return False
        now = time.time()
        wait_s = PARTIAL_SAVE_INTERVAL_S if interval is None else float(interval)
        if not force and now - self._last_partial_save < wait_s:
            return False
        data = self._read() or {}
        if data.get("complete") is not None:
            return False
        extra = {"n_evals": n_evals}
        prior = data.get("partial")
        prior = prior if isinstance(prior, dict) else {}
        for key, new in (("nm_state", nm_state), ("de_state", de_state)):
            if new is not None:
                extra[key] = new
            elif prior.get(key) is not None:
                extra[key] = prior[key]
        if prior.get("cal_x_lin") is not None:
            extra["cal_x_lin"] = prior["cal_x_lin"]          # first writer wins
        elif cal_x_lin is not None:
            extra["cal_x_lin"] = [float(v) for v in np.atleast_1d(cal_x_lin)]
        data["partial"] = self._block(x_lin, fun, **extra)
        ok = self._write(data)
        if ok:
            self._last_partial_save = now
        return ok
