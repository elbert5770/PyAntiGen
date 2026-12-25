"""The definition of a prediction: a plain dict in the project's ``PREDICTION_REGISTRY`` that says which figure gets a band, from which parameter vectors, and how it is reduced and drawn.

    PREDICTION_REGISTRY = {
        "tracer_profile": {
            "pyantigen_prediction": 1,
            "figure": "Figure_tracer",                                     # a key of EXPERIMENT_dict
            "source": {"kind": "profile", "store": "results/<MODEL>/profiles/<run>/amici"},
        },
        "response_draws": {
            "pyantigen_prediction": 1,
            "figure": "Figure_response",
            "source": {"kind": "file", "path": "data/draws.json", "sha256": "...", "optimum": "hook"},
            "reduce": {"method": "percentile", "q": [0.025, 0.975]},
            "graft": [{"from": "tracer_profile", "lines": {"S10.": "M6."}}],
            "needs": [{"from": "tracer_profile", "files": ["figure/tracer_panel.csv"]}],
            "plot": {"figure": "Figure_response_pub", "note": "none", "edges": "all"},
        },
    }

``figure`` and ``source`` decide what is simulated; ``reduce``, ``graft``, ``needs``, ``plot``, ``title`` and ``description`` do not. Only the first two, with the model, name the output folder, so a
footnote or a percentile can be changed without simulating anything again. ``Prediction_command`` runs a definition.

A dict and not a class, so that it is stored beside the outputs as it is and can be read without importing the engine. No project imports here.
"""
import hashlib
import json
import os
import re

from pyantigen.engine import Prediction_ensemble as PE

FORMAT = 1
KEYS = ("pyantigen_prediction", "figure", "source", "reduce", "graft", "needs", "plot", "title", "description")
SOURCES = {"profile": ({"store"}, {"level"}),                          # kind: (needed, optional)
           "file": ({"path"}, {"sha256", "optimum"}),
           "hook": (set(), {"options"})}
OPTIMA = ("file", "hook")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


class SpecError(ValueError):
    """A prediction definition that cannot be used; the message names the registry key and the field."""


def _fields(where, d, needed, optional):
    if not isinstance(d, dict):
        raise SpecError(f"{where}: a dict is needed, not {d!r}")
    missing, unknown = sorted(set(needed) - set(d)), sorted(set(d) - set(needed) - set(optional))
    if missing:
        raise SpecError(f"{where}: {', '.join(missing)} missing")
    if unknown:
        raise SpecError(f"{where}: unknown {', '.join(map(str, unknown))} (known: {', '.join(sorted(set(needed) | set(optional)))})")


def _path(where, text):
    """A path inside the project: relative to its root, so that the definition means the same on every machine."""
    if not isinstance(text, str) or not text:
        raise SpecError(f"{where}: a path is needed")
    if os.path.isabs(text) or ".." in re.split(r"[\\/]", text):
        raise SpecError(f"{where}: {text!r} must be a path inside the project, relative to its root (copy a file from elsewhere into the project's data)")


def _figure(where, key, figures):
    if key not in figures:
        raise SpecError(f"{where}: {key!r} is not a figure of the project ({', '.join(sorted(figures))})")


def validate(key, spec, figures, registry=()):
    """Raise :class:`SpecError` unless *spec* is a usable definition; returns it. *figures* are the keys of ``EXPERIMENT_dict``, *registry* the registry's (for ``graft`` and ``needs``)."""
    if not isinstance(key, str) or not NAME.fullmatch(key):
        raise SpecError(f"{key!r}: a key is a folder name: letters, digits, '_', '.' and '-'")
    _fields(key, spec, KEYS[:3], KEYS[3:])
    if spec["pyantigen_prediction"] != FORMAT:
        raise SpecError(f"{key}.pyantigen_prediction: format {spec['pyantigen_prediction']!r}; this PyAntiGen reads format {FORMAT}")
    _figure(f"{key}.figure", spec["figure"], figures)
    for text in ("title", "description"):
        if not isinstance(spec.get(text, ""), str):
            raise SpecError(f"{key}.{text}: text is needed")
    _source(f"{key}.source", spec["source"])
    if "reduce" in spec:
        _reduce(f"{key}.reduce", spec["reduce"])
    if not isinstance(spec.get("graft", []), list):
        raise SpecError(f"{key}.graft: a list is needed")
    for i, g in enumerate(spec.get("graft", [])):
        where = f"{key}.graft[{i}]"
        _fields(where, g, ("from", "lines"), ())
        if g["from"] == key or g["from"] not in registry:
            raise SpecError(f"{where}.from: {g['from']!r} is not another definition of the registry")
        if not isinstance(g["lines"], dict) or not g["lines"] or not all(isinstance(p, str) and p.endswith(".") for kv in g["lines"].items() for p in kv):
            raise SpecError(f"{where}.lines: the axes to copy are needed, as {{'S10.': 'M6.'}}")
    if not isinstance(spec.get("needs", []), list):
        raise SpecError(f"{key}.needs: a list is needed")
    for i, n in enumerate(spec.get("needs", [])):
        where = f"{key}.needs[{i}]"
        _fields(where, n, ("from", "files"), ())
        if n["from"] == key or n["from"] not in registry:
            raise SpecError(f"{where}.from: {n['from']!r} is not another definition of the registry")
        if not isinstance(n["files"], list) or not n["files"]:
            raise SpecError(f"{where}.files: a list of files of that definition's folder is needed, as ['figure/points.csv']")
        for f in n["files"]:
            _path(f"{where}.files", f)
    plot = spec.get("plot", {})
    _fields(f"{key}.plot", plot, (), ("figure", "note", "edges"))
    if "figure" in plot:
        _figure(f"{key}.plot.figure", plot["figure"], figures)
    if not isinstance(plot.get("note", ""), str):
        raise SpecError(f"{key}.plot.note: text is needed ('none' for no footnote)")
    edges = plot.get("edges", [])
    if edges != "all" and not (isinstance(edges, list) and all(isinstance(e, str) and e for e in edges)):
        raise SpecError(f"{key}.plot.edges: 'all' or a list of axes such as ['M0', 'M1'] is needed")
    try:
        _canonical(spec)
    except (TypeError, ValueError) as exc:
        raise SpecError(f"{key}: it cannot be written as JSON ({exc})") from None
    return spec


def _source(where, source):
    if not isinstance(source, dict) or source.get("kind") not in SOURCES:
        raise SpecError(f"{where}.kind: one of {', '.join(SOURCES)} is needed")
    needed, optional = SOURCES[source["kind"]]
    _fields(where, source, needed | {"kind"}, optional)
    for name in ("store", "path"):
        if name in source:
            _path(f"{where}.{name}", source[name])
    level = source.get("level", PE.LEVEL)
    if not isinstance(level, (int, float)) or isinstance(level, bool) or not 0 < level < float("inf"):
        raise SpecError(f"{where}.level: a dnll above 0 is needed, not {level!r}")
    if source.get("optimum", "file") not in OPTIMA:
        raise SpecError(f"{where}.optimum: one of {', '.join(OPTIMA)} is needed")
    if "sha256" in source and not re.fullmatch(r"[0-9a-f]{64}", str(source["sha256"])):
        raise SpecError(f"{where}.sha256: 64 hexadecimal digits are needed")


def _reduce(where, reduce):
    method = reduce.get("method") if isinstance(reduce, dict) else None
    if method not in ("minmax", "percentile"):
        raise SpecError(f"{where}.method: minmax or percentile is needed")
    _fields(where, reduce, ("method",), ("q",) if method == "percentile" else ())
    try:
        PE.parse_reduce(reduce_text(reduce))
    except (TypeError, ValueError):
        raise SpecError(f"{where}.q: two quantiles, 0 < low < high < 1, are needed, not {reduce.get('q')!r}") from None


def reduce_text(reduce):
    """*reduce* as the ``--predict-reduce`` option takes it; empty for None (the default of the members' kind)."""
    if reduce is None:
        return ""
    return ":".join([reduce["method"], *(repr(float(q)) for q in reduce.get("q", []))])


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def source_digest(spec):
    """What names the folder besides the model: the figure and the source of the parameter vectors."""
    return hashlib.sha256(_canonical({"figure": spec["figure"], "source": spec["source"]}).encode()).hexdigest()[:8]


def folder_name(key, spec, model):
    """``<key>_<model>_<source>``: *model* is the digest of the model text (``Prediction_stamp.model_digest``)."""
    return f"{key}_{model[:8]}_{source_digest(spec)}"
