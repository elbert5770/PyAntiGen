"""Forward sensitivities through an InputSchedule with AMICI, one segment at a time.

The model is rewritten by :func:`pyantigen.generate.scaled_time.scale_model` so
that every segment is integrated on ``s`` in [0, 1] and AMICI differentiates
the segment's duration and start time as functions of the parameters. This
module compiles that model, then for each segment

* sets the segment's constants (``ScaledModel.segment_constants``),
* gives the input states the values and derivatives ``InputSchedule.plan``
  worked out, keeps every other state and sensitivity from the previous segment,
* integrates ``s`` from 0 to 1 with forward sensitivities.

AMICI never sees an event. Observation times are segment ends, so they are fixed
points of ``s``.

AMICI is optional and, on Windows, needs WSL (no wheel, no compiler); this
module imports it only when a runner is built.
"""
import json
import os
import re
import types

import numpy as np

_OUTPUT_PREFIX = "out_"


def _amici():
    try:
        import amici
        import amici.sim.sundials as sundials
        from amici.importers.sbml import SbmlImporter
    except ImportError as exc:                 # pragma: no cover - environment dependent
        raise ImportError(
            "AMICI >= 1.1 is required for the scaled-time backend "
            "(pip install amici; on Windows run it under WSL)") from exc
    return amici, sundials, SbmlImporter


def _plain_parameters(sbml):
    """Ids of the parameters that are constants no rule or initial assignment defines: the ones a fit can move."""
    import libsbml
    model = libsbml.readSBMLFromString(sbml).getModel()
    return [p.getId() for p in model.getListOfParameters()
            if p.getConstant() and model.getRuleByVariable(p.getId()) is None
            and model.getInitialAssignmentBySymbol(p.getId()) is None]


def concentration_outputs(sbml, columns):
    """``{column: formula}`` for the result columns of a RoadRunner run, to compile as AMICI outputs.

    ``[S]`` is the concentration of species S: ``S / compartment`` when the species is
    in amount units (``hasOnlySubstanceUnits``, which is what AMICI's state holds),
    ``S`` otherwise. A reaction id is that reaction's rate law as the source model
    writes it (the unscaled flux, amount per unit time, as RoadRunner reports it).
    Any other column (an assigned variable, a parameter, a state) is its own
    formula. ``time`` is not an output; it is the observation time.
    """
    import libsbml
    model = libsbml.readSBMLFromString(sbml).getModel()
    out = {}
    for col in columns:
        if col == "time":
            continue
        if col.startswith("[") and col.endswith("]"):
            sp = model.getSpecies(col[1:-1])
            if sp is None:
                raise KeyError(f"{col}: not a species of the model")
            out[col] = (f"{sp.getId()} / {sp.getCompartment()}" if sp.getHasOnlySubstanceUnits()
                        else sp.getId())
        else:
            reaction = model.getReaction(col)
            out[col] = col if reaction is None else _rate_formula(model, reaction)
    return out


def _rate_formula(model, reaction):
    """The text of *reaction*'s rate law, for use as an output formula. The source model's law, so not multiplied by ``sched_Delta``; a law that cannot stand alone is refused."""
    import libsbml
    law = reaction.getKineticLaw()
    if law is None or not law.isSetMath():
        raise ValueError(f"{reaction.getId()}: the reaction has no rate law")
    if law.getNumParameters() or law.getNumLocalParameters():
        raise ValueError(f"{reaction.getId()}: a rate law with local parameters cannot be an output")
    text = libsbml.formulaToL3String(law.getMath())
    names = set(re.findall(r"(?<![A-Za-z0-9_.])[A-Za-z_][A-Za-z0-9_]*", text))
    others = sorted(n for n in names if n == "time" or model.getReaction(n) is not None)
    if others:
        raise ValueError(f"{reaction.getId()}: a rate law that reads {', '.join(others)} cannot be an output")
    return text


def compile_model(scaled, name, output_dir, free=None, outputs=None, verbose=False):
    """Compile *scaled* (a ScaledModel) with AMICI and return the model module.

    Conservation laws are switched off so the state vector is the model's own;
    the schedule's constants are AMICI fixed parameters. *free* lists the
    parameters to differentiate with respect to: every other plain parameter is
    compiled as a fixed one, which keeps the generated sensitivity code (and the
    compile time) small for a large model. Default: all of them stay free.

    *outputs* is ``{name: formula}``: quantities AMICI evaluates, and differentiates
    itself, at the end of every segment (see :func:`concentration_outputs`). A
    runner returns them from :meth:`AmiciSegmentRunner.run_outputs`; their names
    are written beside the model (``outputs.json``) so the runner knows the order.
    """
    amici, _sundials, SbmlImporter = _amici()
    fixed = list(scaled.constants)
    if free is not None:
        free = set(free)
        unknown = free - set(_plain_parameters(scaled.sbml))
        if unknown:
            raise KeyError(f"not parameters of the model: {sorted(unknown)}")
        fixed += [p for p in _plain_parameters(scaled.sbml) if p not in free and p not in fixed]
    outputs = dict(outputs or {})
    channels = [amici.MeasurementChannel(id_="o_clock", formula="sched_clock")]
    channels += [amici.MeasurementChannel(id_=f"{_OUTPUT_PREFIX}{i}", formula=f)
                 for i, f in enumerate(outputs.values())]
    importer = SbmlImporter(scaled.sbml, from_file=False)
    importer.sbml2amici(
        name, str(output_dir), fixed_parameters=fixed,
        compute_conservation_laws=False, verbose=verbose, observation_model=channels)
    with open(os.path.join(str(output_dir), "outputs.json"), "w") as fh:
        json.dump(list(outputs), fh)
    return amici.import_model_module(name, str(output_dir))


class AmiciSegmentRunner:
    """Run a compiled scaled model over an InputSchedule and return states and sensitivities.

    Parameters
    ----------
    scaled, schedule : the ScaledModel and the InputSchedule it was built from.
    module : the compiled model module (:func:`compile_model`).
    states : names of the model's states to report, in the order wanted. A name
        AMICI had to rename (``y`` -> ``amici_y``) is found either way.
    """

    def __init__(self, scaled, schedule, module, states, rtol=1e-12, atol=1e-14, max_steps=100000, retry=None, fsa=None):
        amici, sundials, _ = _amici()
        # ``fsa``: (rtol, atol) of the sensitivities where they are not those of the states (None, or a None entry: the states'). A sharp switch (Lang: an APC/Cdh1
        # complex rising 68-fold within seconds) makes the sensitivities of hundreds of parameters spike, and CVODES then fails its error test on them at a step of
        # 1e-10 of the time, though the states are easy: a gradient needs its sensitivities to 1e-3 or so, not to the states' 1e-8.
        self._fsa = tuple(fsa) if fsa else None
        self.retry = [(float(r), float(t)) for r, t in (retry or ())]
        self.retries_used = 0       # segments that needed a retry, over the life of the runner (the caller may report it)
        self._tol = (rtol, atol)
        self._sundials = sundials
        self.scaled, self.schedule, self.module = scaled, schedule, module
        self.model = module.get_model()
        self.solver = self.model.create_solver()
        self.solver.set_sensitivity_order(sundials.SensitivityOrder.first)
        self.solver.set_sensitivity_method(sundials.SensitivityMethod.forward)
        self.solver.set_relative_tolerance(rtol)
        self.solver.set_absolute_tolerance(atol)
        self._set_fsa_tolerances(rtol, atol)
        self.solver.set_max_steps(max_steps)
        self.state_ids = list(self.model.get_state_ids())
        self.free_ids = list(self.model.get_free_parameter_ids())
        self.fixed_ids = list(self.model.get_fixed_parameter_ids())
        self._fixed_defaults = list(self.model.get_fixed_parameters())
        self.states = list(states)
        self._index = {n: self._state_index(n) for n in set(self.states) | set(scaled.inputs)
                       | set(scaled.jump_states)}
        # every state by the name the schedule's expressions use (AMICI renames y -> amici_y)
        self._named = {(n[len("amici_"):] if n.startswith("amici_") and n[len("amici_"):] not in self.state_ids
                        else n): i for i, n in enumerate(self.state_ids)}
        # the outputs the model was compiled with (compile_model(outputs=...)), in order
        self.output_names = self._read_output_names(module)
        observables = list(self.model.get_observable_ids())
        self._output_index = [observables.index(f"{_OUTPUT_PREFIX}{i}") for i in range(len(self.output_names))]

    def _set_tolerances(self, rtol, atol):
        self.solver.set_relative_tolerance(rtol)
        self.solver.set_absolute_tolerance(atol)
        self._set_fsa_tolerances(rtol, atol)

    def _set_fsa_tolerances(self, rtol, atol):
        """The sensitivities' tolerances: the ones given for them (``fsa``), else those of the states."""
        r_fsa, a_fsa = self._fsa if self._fsa else (None, None)
        self.solver.set_relative_tolerance_fsa(rtol if r_fsa is None else r_fsa)
        self.solver.set_absolute_tolerance_fsa(atol if a_fsa is None else a_fsa)

    @staticmethod
    def _read_output_names(module):
        directory = os.path.dirname(os.path.dirname(os.path.abspath(module.__file__)))
        try:
            with open(os.path.join(directory, "outputs.json")) as fh:
                return list(json.load(fh))
        except OSError:
            return []

    def _state_index(self, name):
        for candidate in (name, "amici_" + name):
            if candidate in self.state_ids:
                return self.state_ids.index(candidate)
        raise KeyError(f"{name!r} is not a state of the compiled model ({self.state_ids})")

    def run(self, theta, t_start, t_end, observation_times, wrt=None, initial=None, initial_inputs=None):
        """States and sensitivities at the observation times.

        theta : every parameter value the schedule or the model needs (name -> value).
        wrt : parameters to differentiate with respect to (default: the schedule's).
        initial : state values at *t_start* (name -> value); default: the model's own.
        initial_inputs : what the assigned variables hold before their first
            assignment (default: the model's own, expressions included).

        Returns ``(X, S)``: X[k, i] the i-th requested state at the k-th
        observation time, S[k, i, j] its derivative with respect to ``wrt[j]``.
        """
        x, s, _y, _sy = self._run(theta, t_start, t_end, observation_times, wrt, initial, initial_inputs,
                                  outputs=False)
        return x, s

    def run_outputs(self, theta, t_start, t_end, observation_times, wrt=None, initial=None,
                    initial_inputs=None):
        """The compiled outputs (``compile_model(outputs=...)``) and their derivatives at the observation times.

        Same arguments as :meth:`run`. Returns ``(Y, SY)``: Y[k, i] the i-th output
        (``self.output_names[i]``) at the k-th observation time, SY[k, i, j] its
        derivative with respect to ``wrt[j]``, which AMICI takes through the output's own formula.
        """
        if not self.output_names:
            raise ValueError("the model was compiled without outputs (compile_model(outputs=...))")
        _x, _s, y, sy = self._run(theta, t_start, t_end, observation_times, wrt, initial, initial_inputs,
                                  outputs=True)
        return y, sy

    def _run(self, theta, t_start, t_end, observation_times, wrt, initial, initial_inputs, outputs):
        wrt = sorted(self.schedule.params) if wrt is None else list(wrt)
        model, solver = self.model, self.solver
        for name in wrt:
            if name not in self.free_ids:
                raise KeyError(f"cannot differentiate with respect to {name!r}: not a free parameter "
                               f"of the compiled model ({self.free_ids})")
        # every name an initial expression may mention, with the model's own value unless given
        # a parameter the SBML gives no value (it has an initial assignment) is NaN in parameter_values:
        # leave it to AMICI, which evaluates the assignment, rather than overwrite it with NaN
        theta = {**{k: v for k, v in self.scaled.parameter_values.items() if np.isfinite(v)},
                 **{k: v for k, v in theta.items()}}
        values = list(model.get_free_parameters())
        for name, v in theta.items():
            if name in self.free_ids:
                values[self.free_ids.index(name)] = float(v)
        model.set_free_parameters(values)
        nx, npar = len(self.state_ids), len(wrt)
        # with nothing to differentiate the run is a plain forward integration
        solver.set_sensitivity_order(
            self._sundials.SensitivityOrder.first if npar else self._sundials.SensitivityOrder.none)
        if npar:
            model.set_parameter_list([self.free_ids.index(n) for n in wrt])

        # A custom initial state set by an earlier run would be returned here; an empty
        # vector hands the initial state back to the model (its initial assignments).
        model.set_initial_state([])
        model.set_initial_state_sensitivities([])
        x = np.array(model.get_initial_state(), dtype=float)
        if npar:
            # The sensitivities come from a run that stops at t0, not from ``get_initial_state_sensitivities()``: with several
            # parameters in the list that call (AMICI 1.1.0) puts every parameter's entries in the FIRST parameter's slot,
            # so a fitted parameter that feeds an initial amount (Schwen's receptor number, Rec1 = ini_R1) got the wrong
            # sensitivity, or none. The simulation's own sx at t0 is right.
            model.set_t0(0.0)
            model.set_timepoints([0.0])
            init = self._sundials.run_simulation(model, solver)
            if int(init.status) != self._sundials.AMICI_SUCCESS:
                raise RuntimeError(f"AMICI failed to evaluate the initial state sensitivities: status {int(init.status)}")
            sx = np.array(init.sx)[0].reshape(npar, nx).copy()
        else:
            sx = np.zeros((0, nx))
        for name, v in (initial or {}).items():
            x[self._state_index(name)] = float(v)
            sx[:, self._state_index(name)] = 0.0

        model.set_t0(0.0)
        model.set_timepoints([1.0])
        out_x, out_s, out_y, out_sy = [], [], [], []
        if initial_inputs is None:
            initial_inputs = self.scaled.initial_inputs
        plan = self.schedule.plan(t_start, t_end, observation_times, params=theta, wrt=wrt,
                                  initial=initial_inputs, states=self.scaled.jump_states)
        plan = self._merge_plain(plan)
        for seg in plan:
            constants = self.scaled.segment_constants(seg)
            fixed = dict(zip(self.fixed_ids, self._fixed_defaults))
            fixed.update({k: float(v) for k, v in theta.items() if k in fixed})
            fixed.update(constants)
            model.set_fixed_parameters([fixed[i] for i in self.fixed_ids])
            if seg.jumps:                  # boluses: every right-hand side sees the states from before
                live = {n: (x[i], tuple(sx[:, i])) for n, i in self._named.items()}
                new = {v: seg.evaluate_jump(text, live) for v, text in seg.jumps.items()}
                for v, (value, grad) in new.items():
                    i = self._index[v]
                    x[i] = value
                    sx[:, i] = grad
            for v in self.scaled.inputs:
                i = self._index[v]
                x[i] = seg.values[v]
                sx[:, i] = seg.grads[v]
            model.set_initial_state(list(x))
            if npar:
                model.set_initial_state_sensitivities(list(sx.ravel()))
            # a time read right after the switch that opens this segment is its t = 0 output
            taus = getattr(seg, "merged_times", None)
            if taus is not None:
                model.set_timepoints(([0.0] if seg.observed_start else []) + list(taus))
            else:
                model.set_timepoints([0.0, 1.0] if seg.observed_start else [1.0])
            rdata = self._sundials.run_simulation(model, solver)
            if int(rdata.status) != self._sundials.AMICI_SUCCESS and self.retry:
                # CVODES's error test can fail at a step of ~1e-8 h right after a bolus at some parameter values and not at the next ones, whether the
                # tolerances are tight or loose, so the segment is run again under the other tolerances of ``retry`` (state and sensitivity alike)
                # until one succeeds; the solver goes back to its own tolerances afterwards.
                for rtol_r, atol_r in self.retry:
                    self._set_tolerances(rtol_r, atol_r)
                    rdata = self._sundials.run_simulation(model, solver)
                    if int(rdata.status) == self._sundials.AMICI_SUCCESS:
                        self.retries_used += 1
                        break
                self._set_tolerances(*self._tol)
            if int(rdata.status) != self._sundials.AMICI_SUCCESS:
                raise RuntimeError(f"AMICI failed on the segment [{seg.t0:.6g}, {seg.t1:.6g}] h: "
                                   f"status {int(rdata.status)}; {list(rdata.messages)[:2]}")
            cols = [self._index[n] for n in self.states]

            # each result field is converted once per segment (the conversion from AMICI's vectors is element by element, and the sensitivities of
            # many parameters at many outputs are most of what it moves)
            RX = np.array(rdata.x)
            RSX = np.array(rdata.sx) if npar else None
            RY = RSY = None

            def read(k):
                nonlocal RY, RSY
                out_x.append(RX[k][cols])
                out_s.append(RSX[k].reshape(npar, nx)[:, cols].T if npar else np.zeros((len(cols), 0)))
                if outputs:
                    if RY is None:
                        RY = np.array(rdata.y)
                        RSY = np.array(rdata.sy) if npar else None
                    out_y.append(RY[k][self._output_index])
                    out_sy.append(RSY[k].reshape(npar, -1)[:, self._output_index].T
                                  if npar else np.zeros((len(self._output_index), 0)))

            if seg.observed_start:
                read(0)
            x = RX[-1].copy()
            if npar:
                sx = RSX[-1].reshape(npar, nx).copy()
            if taus is not None:                   # a merged run: every observed boundary of the segments it replaces
                first = 1 if seg.observed_start else 0
                for j in range(len(taus)):
                    read(first + j)
            elif seg.observed:
                read(-1)
        return np.array(out_x), np.array(out_s), np.array(out_y), np.array(out_sy)

    def _merge_plain(self, plan):
        """One segment, with an output time for each observed boundary, in place of a run of segments that nothing separates.

        The schedule cuts the window at every observation time, so that outputs are read only at fixed points of ``s``. That is needed where something is clock-driven
        (an input, a boundary that moves with a parameter, a curve, a step or a bolus). A model with none of those (``replicate["no_inputs"]``: an unperturbed run) has the
        same constants in every segment but its start and end, and time is a plain rescaling, ``t = t0 + (t1 - t0) s``: the segments are one run of AMICI whose output times are
        ``s_k = (t_k - t0) / (t1 - t0)``. With 600 observation times that is one call instead of 600, each of which sets up the sensitivities of every parameter again.
        """
        scaled = self.scaled
        if (len(plan) < 2 or scaled.inputs or scaled.moving or getattr(scaled, "curves", None)
                or any(g.jumps or g.step is not None or any(g.dt0) or any(g.dt1) for g in plan)):
            return plan
        first, last = plan[0], plan[-1]
        merged = types.SimpleNamespace(**{name: getattr(first, name) for name in type(first).__slots__})     # PlanSegment has fixed slots
        merged.end, merged.t1, merged.observed = last.end, last.t1, last.observed
        span = float(last.t1) - float(first.t0)
        times = [(float(g.t1) - float(first.t0)) / span for g in plan if g.observed]
        if last.observed:
            times[-1] = 1.0
        merged.merged_times = times
        return [merged]
