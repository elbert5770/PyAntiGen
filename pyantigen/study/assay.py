"""What was measured, where its data live, how noisy it is, and contrasts.

  Obs         a model quantity: an expression string, optionally log10- or
              baseline-transformed. Always carries a name, which is what the
              Engine keys sigma blocks and plots by.
  DataSource  where an observable's data are, declared: file, the rows that
              belong to a simulation (``where``, with "{attr}" placeholders
              filled from the simulation), the time column, and one or more
              value columns (several = replicate draws, stacked).
  Noise       declared sigma, per-point SD column, data-derived floor, and
              which factors a sigma is POOLED across.
  Assay       a dataset: observables measured together, on= which
              simulations it exists for (a selection, or a Contrast), and
              source= where in the paper it comes from.
  Contrast    numerator simulations against paired denominators, drug over
              vehicle or drug minus placebo. Pairs are formed within each
              subject by default, which is the correct operation for a
              crossover and reduces to the cohort-mean case when the subject
              is a cohort.
"""
from dataclasses import dataclass, field

import numpy as np

from .refs import from_ref, to_ref


# --- model observables ------------------------------------------------------

@dataclass
class Obs:
    """A model quantity, in one of two forms.

    expression   ``expr`` evaluated by the Engine on the simulation output,
                 optionally log10-transformed (``Obs.log10``).
    baseline     the sum of ``columns``, divided by its own value at the last
                 output time at or before ``baseline_at`` and multiplied by
                 ``scale`` (100 = percent of baseline, 1 = fraction). The
                 baseline time is an arithmetic expression over the
                 simulation's attributes, e.g. "Age*365.0*24.0 + 1.0", so one
                 declaration serves every simulation (``Obs.of_baseline``).
    """
    expr: str = None
    name: str = None
    transform: str = None           # None | "log10"
    floor: float = 1e-12            # log10 guard, as in the 1.x Flipflop spec
    columns: list = None
    baseline_at: str = None
    scale: float = 100.0
    tol: float = 1e-6               # baseline = last output time <= baseline_at + tol

    def __post_init__(self):
        if self.transform not in (None, "log10"):
            raise ValueError(f"Obs {self.expr!r}: unknown transform {self.transform!r}")
        if (self.expr is None) == (self.columns is None):
            raise ValueError("Obs: give either expr or columns (with baseline_at)")
        if self.columns is not None:
            if not self.baseline_at or not self.name:
                raise ValueError("Obs: a baseline observable needs baseline_at and a name")
            _check_arith(self.baseline_at)
            self.columns = list(self.columns)
        if self.name is None:
            self.name = self.expr if self.transform is None else f"log10({self.expr})"

    @classmethod
    def log10(cls, expr, name=None, floor=1e-12):
        return cls(expr, name=name, transform="log10", floor=floor)

    @classmethod
    def of_baseline(cls, columns, at, name, scale=100.0, tol=1e-6):
        return cls(columns=list(columns), baseline_at=at, name=name, scale=scale, tol=tol)

    def engine_form(self, attrs=None):
        """What the Engine's observed_variable receives for one simulation.

        For an expression, a plain string identical to what a hand-written 1.x
        loss_config would have used. For a baseline observable, a picklable
        callable whose arithmetic is the 1.x one's, operation for operation,
        so a lowered study scores exactly as its 1.x original did.
        """
        if self.columns is not None:
            t0 = _eval_arith(self.baseline_at, attrs or {})
            return BaselineObs(self.columns, t0, self.name, self.scale, self.tol)
        if self.transform == "log10":
            return f"np.log10(np.maximum({self.expr}, {self.floor!r}))"
        return self.expr

    def to_json(self):
        if self.columns is not None:
            d = {"columns": self.columns, "baseline_at": self.baseline_at, "name": self.name}
            if self.scale != 100.0:
                d["scale"] = self.scale
            if self.tol != 1e-6:
                d["tol"] = self.tol
            return d
        d = {"expr": self.expr}
        if self.name != self.expr:
            d["name"] = self.name
        if self.transform:
            d["transform"] = self.transform
            if self.floor != 1e-12:
                d["floor"] = self.floor
        return d

    @classmethod
    def from_json(cls, d):
        if isinstance(d, str):
            return cls(d)
        if "columns" in d:
            return cls.of_baseline(d["columns"], d["baseline_at"], d["name"],
                                   d.get("scale", 100.0), d.get("tol", 1e-6))
        return cls(d["expr"], d.get("name"), d.get("transform"), d.get("floor", 1e-12))


class BaselineObs:
    """sum(columns) / its value at the last output time <= t0, times scale.

    Module-level and holding only plain fields, so it pickles to pool
    workers. ``__name__`` is what the Engine keys sigma blocks and plots by.
    """

    def __init__(self, columns, t0, name, scale=100.0, tol=1e-6):
        self.columns = list(columns)
        self.t0 = t0
        self.scale = scale
        self.tol = tol
        self.__name__ = name

    def __call__(self, result):
        total = None
        cols = getattr(result, "colnames", None)
        for c in self.columns:
            if cols is not None and c not in cols:
                raise KeyError(f"{c} is not in the simulation output, so {self.__name__} "
                               "cannot be built; add it to the protocol's observed species.")
            v = np.asarray(result[c], dtype=float)
            total = v if total is None else total + v
        t = np.asarray(result["time"], dtype=float)
        pre = np.flatnonzero(t <= self.t0 + self.tol)
        if pre.size == 0:
            raise ValueError(f"No simulation output at or before t={self.t0}, so "
                             f"{self.__name__} has no baseline to normalize by.")
        base = float(total[pre[-1]])
        if not np.isfinite(base) or base <= 0:
            raise ValueError(f"{self.__name__} baseline is not positive; got {base!r}.")
        if self.scale == 100.0:
            return 100.0 * total / base
        if self.scale == 1.0:
            return total / base
        return self.scale * total / base


def _check_arith(expr):
    import ast
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult,
               ast.Div, ast.USub, ast.UAdd, ast.Constant, ast.Name, ast.Load)
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"{expr!r}: only + - * / numbers and attribute names are allowed")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ValueError(f"{expr!r}: only numeric constants are allowed")
    return tree


def _eval_arith(expr, attrs):
    """Evaluate +-*/ arithmetic over simulation attributes, left to right as Python does."""
    import ast
    tree = _check_arith(expr)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    missing = names - set(attrs)
    if missing:
        raise KeyError(f"{expr!r} names {sorted(missing)}, which this simulation does not have")
    return eval(compile(tree, "<baseline_at>", "eval"), {"__builtins__": {}},
                {n: attrs[n] for n in names})


# --- data ------------------------------------------------------------------

@dataclass
class DataSource:
    """Where one observable's data are.

    Either a CSV ``file`` (relative to the data folder; may use "{attr}"), or
    ``input``: the name of a table the simulation's protocol loader produced
    (Protocol.data), for data that need Python to prepare -- unit
    conversion, vehicle correction, a shared time grid. Both may use
    "{attr}" placeholders, so each simulation can name its own table
    (``input="{tracer_data}"`` with a per-cohort ``tracer_data`` covariate).
    """
    file: str = None
    time: str = None
    value: object = None             # column name, or list of replicate columns
    where: dict = field(default_factory=dict)   # column -> value or "{attr}"
    sd: str = None                   # per-point SD column, if the data have one
    dropna: bool = True
    input: str = None

    def __post_init__(self):
        if (self.file is None) == (self.input is None):
            raise ValueError("DataSource: give exactly one of file= or input=")
        if self.time is None or self.value is None:
            raise ValueError("DataSource: time= and value= are required")

    def rows_for(self, attrs, data_path, _cache=None, inputs=None):
        """The rows belonging to one simulation, as a (time, value[, sd]) frame.

        Replicate value columns are stacked into one "value" column, in the
        order listed, which is how the 1.x loaders stacked B1/B2/B3.
        ``inputs`` is the protocol loader's output, needed for ``input=``.
        """
        import os
        import pandas as pd
        if self.input is not None:
            name = _fill(self.input, attrs)
            if inputs is None or name not in inputs:
                raise KeyError(f"protocol data has no table {name!r}")
            df = inputs[name]
            if df is None:
                raise KeyError(f"protocol data table {name!r} is empty for this simulation")
        else:
            path = os.path.join(data_path, _fill(self.file, attrs))
            if _cache is not None and path in _cache:
                df = _cache[path]
            else:
                df = pd.read_csv(path)
                if _cache is not None:
                    _cache[path] = df
        mask = np.ones(len(df), dtype=bool)
        for col, want in self.where.items():
            if col not in df.columns:
                raise KeyError(f"{self.file}: no column {col!r} to filter on")
            want = _fill(want, attrs)
            mask &= (df[col].astype(str) == str(want)).to_numpy()
        sub = df[mask]
        cols = self.value if isinstance(self.value, (list, tuple)) else [self.value]
        parts = []
        for c in cols:
            if c not in sub.columns:
                raise KeyError(f"{self.file}: no value column {c!r}")
            keep = [self.time, c] + ([self.sd] if self.sd else [])
            part = sub[keep].rename(columns={self.time: "time", c: "value"})
            if self.sd:
                part = part.rename(columns={self.sd: "sd"})
            parts.append(part)
        out = pd.concat(parts, ignore_index=True)
        if self.dropna:
            out = out.dropna(subset=["time", "value"]).reset_index(drop=True)
        return out

    def to_json(self):
        d = {"input": self.input} if self.input else {"file": self.file}
        d.update({"time": self.time, "value": self.value})
        if self.where:
            d["where"] = dict(self.where)
        if self.sd:
            d["sd"] = self.sd
        if not self.dropna:
            d["dropna"] = False
        return d

    @classmethod
    def from_json(cls, d):
        return cls(d.get("file"), d["time"], d["value"], d.get("where", {}),
                   d.get("sd"), d.get("dropna", True), d.get("input"))


def _fill(template, attrs):
    if isinstance(template, str) and "{" in template:
        try:
            return template.format(**attrs)
        except KeyError as exc:
            raise KeyError(f"data filter {template!r} names {exc.args[0]!r}, "
                           "which this simulation does not have") from None
    return template


# --- noise -----------------------------------------------------------------

@dataclass
class Noise:
    """How an observable's residuals are scored.

    sigma       a declared constant. The block then costs no parameter.
    sd_column   use the DataSource's per-point ``sd`` column instead.
    floor_from_data  cap a profiled sigma at a floor estimated from the data
                (the 1.x sigma_floor_from_data).
    pool        which simulations share one estimated sigma:
                  None     one sigma per simulation (the 1.x default)
                  "all"    one sigma across every simulation of the measurement
                  [f, ...] one sigma per combination of the OTHER factors,
                           i.e. pooled across the listed ones
    Neither sigma nor sd_column: the sigma is profiled out (concentrated).
    """
    sigma: float = None
    sd_column: bool = False
    floor_from_data: bool = False
    pool: object = None

    def engine_keys(self):
        d = {}
        if self.sigma is not None:
            d["sigma_method"] = "fixed"
            d["sigma_value"] = self.sigma
        if self.sd_column:
            d["noise_column"] = "sd"
        if self.floor_from_data:
            d["sigma_floor_from_data"] = True
        return d

    def to_json(self):
        d = {}
        if self.sigma is not None:
            d["sigma"] = self.sigma
        if self.sd_column:
            d["sd_column"] = True
        if self.floor_from_data:
            d["floor_from_data"] = True
        if self.pool is not None:
            d["pool"] = self.pool
        return d

    @classmethod
    def from_json(cls, d):
        return cls(d.get("sigma"), d.get("sd_column", False),
                   d.get("floor_from_data", False), d.get("pool"))


# --- assays ----------------------------------------------------------------

@dataclass
class Measured:
    """One observable of an assay: the model side, the data side, the noise."""
    name: str
    model: Obs
    data: DataSource
    noise: Noise = field(default_factory=Noise)
    # Only score simulations whose attributes match this (e.g. {"has_A_data":
    # True}); the 1.x equivalent was an if-statement inside a loss_config.
    only: dict = field(default_factory=dict)
    # Applied to the prediction AFTER it is interpolated onto the data times,
    # to match data normalized the same way: "peak" divides by its own
    # maximum over those times (relative tracer signal, arbitrary units).
    normalize: str = None

    def __post_init__(self):
        if self.normalize not in (None, "peak"):
            raise ValueError(f"Measured {self.name!r}: normalize must be None or 'peak'")

    def to_json(self):
        d = {"model": self.model.to_json(), "data": self.data.to_json()}
        nj = self.noise.to_json()
        if nj:
            d["noise"] = nj
        if self.only:
            d["only"] = dict(self.only)
        if self.normalize:
            d["normalize"] = self.normalize
        return d

    @classmethod
    def from_json(cls, name, d):
        return cls(name, Obs.from_json(d["model"]), DataSource.from_json(d["data"]),
                   Noise.from_json(d.get("noise", {})), d.get("only", {}),
                   d.get("normalize"))


@dataclass
class Assay:
    """Observables measured together, and which simulations they score.

    on  None      every simulation
        {filter}  the simulations Study.select(**filter) picks, e.g.
                  {"subject": "crossover", "dose": ["60", "240"]}
        Contrast  numerator simulations against their paired denominators
                  (drug over vehicle, drug minus placebo)
    """
    name: str
    observables: list               # [Measured]
    on: object = None
    source: str = None              # where in the paper: a figure or table

    def __post_init__(self):
        if isinstance(self.on, dict) and "contrast" in self.on:
            raise ValueError(f"assay {self.name!r}: 'contrast' is not an attribute; "
                             "pass a Contrast object as on=")
        names = [m.name for m in self.observables]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise ValueError(f"assay {self.name!r}: observable names repeat: {sorted(dup)}")

    @property
    def contrast(self):
        return self.on if isinstance(self.on, Contrast) else None

    def to_json(self):
        d = {}
        if self.source:
            d["source"] = self.source
        d["observables"] = {m.name: m.to_json() for m in self.observables}
        if isinstance(self.on, Contrast):
            d["on"] = {"contrast": self.on.to_json()}
        elif self.on:
            d["on"] = dict(self.on)
        return d

    @classmethod
    def from_json(cls, name, d):
        on = d.get("on")
        if isinstance(on, dict) and "contrast" in on:
            on = Contrast.from_json(on["contrast"])
        return cls(name, [Measured.from_json(k, v) for k, v in d["observables"].items()],
                   on, d.get("source"))


# --- contrasts -------------------------------------------------------------

def _pair(parts, op):
    # The Engine builds this list from the pair's simulations, skipping any
    # that did not run or had no data table -- which would otherwise surface
    # as a one-armed "contrast" that looks like a plausible curve.
    if len(parts) != 2:
        raise ValueError(
            f"{op} needs exactly two predictions (numerator, denominator); got "
            f"{len(parts)}. One simulation of the pair failed or had no data table.")
    return (np.asarray(p, dtype=float) for p in parts)


def ratio_pct(parts):
    """100 * numerator / denominator, on predictions already at the data times."""
    num, den = _pair(parts, "ratio_pct")
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100.0 * num / den


def difference(parts):
    """numerator - denominator, on predictions already at the data times."""
    num, den = _pair(parts, "diff")
    return num - den


def peak_normalize(parts):
    """One prediction, already at the data times, divided by its own peak.

    A prediction with no positive peak (no tracer at all) returns zeros, so
    the objective stays finite and simply scores badly.
    """
    if len(parts) != 1:
        raise ValueError(f"peak_normalize expects one prediction; got {len(parts)}")
    y = np.asarray(parts[0], dtype=float)
    peak = np.nanmax(y) if y.size else np.nan
    if not np.isfinite(peak) or peak <= 0:
        return np.zeros_like(y)
    return y / peak


CONTRAST_OPS = {"ratio_pct": ratio_pct, "diff": difference}


@dataclass
class Contrast:
    """Numerator simulations against their matching denominator simulations.

    Build with ``Contrast.ratio_pct(numerator, denominator)`` (100 x num/den)
    or ``Contrast.diff(numerator, denominator)`` (num - den), where numerator
    and denominator are ``Study.select`` filters. Each numerator simulation is
    paired with exactly one denominator simulation:

      pairing="subject"  the denominator must be the SAME subject, and agree
                         on every factor in ``match``. Within-subject: right
                         for crossovers, and for cohort-mean data where the
                         cohort is the subject.
      pairing="between"  any subject; agreement on ``match`` only. For
                         parallel-group designs compared at the arm level.

    Zero or more than one candidate raises: a silently missing or ambiguous
    control is exactly the failure the 1.x positional composites could hide.
    Both simulations of a pair are predicted at the numerator's data times.
    """
    op: str
    numerator: dict
    denominator: dict
    pairing: str = "subject"
    match: list = field(default_factory=list)

    def __post_init__(self):
        if self.op not in CONTRAST_OPS:
            raise ValueError(f"contrast: op must be one of {sorted(CONTRAST_OPS)}")
        if self.pairing not in ("subject", "between"):
            raise ValueError("contrast: pairing must be 'subject' or 'between'")
        self.numerator, self.denominator = dict(self.numerator), dict(self.denominator)
        self.match = list(self.match)

    @classmethod
    def ratio_pct(cls, numerator, denominator, pairing="subject", match=()):
        return cls("ratio_pct", numerator, denominator, pairing, list(match))

    @classmethod
    def diff(cls, numerator, denominator, pairing="subject", match=()):
        return cls("diff", numerator, denominator, pairing, list(match))

    def describe(self):
        sym = "/" if self.op == "ratio_pct" else "-"
        return f"{self.op}: {self.numerator} {sym} {self.denominator} (pairing={self.pairing})"

    def pairs(self, study):
        nums = study.select(**self.numerator)
        dens = study.select(**self.denominator)
        if not nums:
            raise ValueError(f"contrast {self.describe()}: numerator selects no simulations")
        out = []
        for n in nums:
            na = study.attributes(n)
            cands = [d for d in dens
                     if d.id != n.id
                     and (self.pairing == "between" or d.subject == n.subject)
                     and all(study.attributes(d).get(m) == na.get(m) for m in self.match)]
            if len(cands) != 1:
                what = "no" if not cands else f"{len(cands)} ({[c.id for c in cands]})"
                raise ValueError(
                    f"contrast {self.describe()}: numerator {n.id!r} has {what} matching "
                    f"denominator simulations (match={self.match})")
            out.append((n, cands[0]))
        return out

    def to_json(self):
        d = {"op": self.op, "numerator": self.numerator, "denominator": self.denominator}
        if self.pairing != "subject":
            d["pairing"] = self.pairing
        if self.match:
            d["match"] = list(self.match)
        return d

    @classmethod
    def from_json(cls, d):
        return cls(d["op"], d["numerator"], d["denominator"],
                   d.get("pairing", "subject"), d.get("match", []))


# Re-exported so a lowered replicate can pickle a reference to the op.
__all__ = ["Obs", "DataSource", "Noise", "Measured", "Assay", "Contrast",
           "ratio_pct", "difference", "peak_normalize", "CONTRAST_OPS",
           "to_ref", "from_ref"]
