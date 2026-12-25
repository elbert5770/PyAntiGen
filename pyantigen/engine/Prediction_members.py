"""The members file: one format for every set of parameter vectors a prediction is simulated at.

A profile's points, the states of a Markov chain, the draws of a cut posterior, the solved points of an exact prediction profile and the points of a finite difference are the same
thing to the stages that simulate and reduce them: an ordered set of parameter vectors, the first of which is the optimum (the line that is drawn). This module defines the file that
carries them (``members.json``, format 1), checks it, writes it, and reads the files made before the format existed.

    {"pyantigen_members": 1, "kind": "profile", "names": [...], "scales": ["log10", "lin", ...],
     "source": {...}, "selection": {...}, "provenance": {...}, "groups": {"stage1": [...]},
     "members": [{"id": 0, "role": "optimum", "label": "optimum", "values": {name: linear value}, "dnll": 0.0, "weight": null, "origin": {}},
                 {"id": 1, "role": "member", "label": "kdeg up", "values": {...}, "dnll": 0.31, "weight": null,
                  "origin": {"param": "kdeg", "side": "up", "x_fixed": -1.2, "verdict": "converged"}}]}

The rules (``validate``; an error names the member and the field):

- ``kind`` is one of ``KINDS``. ``names`` and ``scales`` are in the order of the optimizer's vector (``scales`` may be null for draws, which nothing maps back to that vector); ``values`` are linear, and every member has exactly the names in ``names``, all finite.
- The first member is the optimum: id 0, role ``optimum``, the only one.
- ``dnll`` is the negative log-likelihood above the optimum ON THE OBJECTIVE THE OPTIMUM MINIMIZES, so that it can be compared with the 95 % level. Only the kinds in ``DNLL_KINDS`` have it;
  it is null for the others. The value a chain recorded is kept in the member's ``origin``: a posterior draw of d parameters lies about d/2 nats above the optimum, most of them above
  1.92 and rightly so, and a reader that took that number for a profile's dnll would drop them.
- ``weight`` is reserved for importance weights and must be null (equal) until a reducer uses it.
- The file is strict JSON: no NaN. An unknown key at the top level or in a member is an error; what else a source wants to say goes in ``source``, ``selection`` or ``origin``.

How the band is reduced from the members (minimum and maximum, percentiles) is not in this file: it is a choice about a figure, and the same members can be reduced either way.

This module has no project imports and no plotting.
"""
import hashlib
import json
import math
import os

import numpy as np

FORMAT = 1
KINDS = ("profile", "chain", "cut", "ppl", "fd")
DNLL_KINDS = ("profile", "ppl", "unknown")         # the kinds whose members have a dnll on the optimum's own objective ('unknown': only an old file, taken at its word)
DRAW_KINDS = ("chain", "cut")                      # the kinds whose members are draws from a distribution
SCALES = ("log10", "lin")
TOP_KEYS = ("pyantigen_members", "kind", "names", "scales", "source", "selection", "provenance", "groups", "members")
MEMBER_KEYS = ("id", "role", "label", "values", "dnll", "weight", "origin")


class MembersError(ValueError):
    """A members file, or a set of member files, that cannot be used as it is."""


# ---------------------------------------------------------------------------------------------- checks
def _number(v):
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _fail(where, message):
    raise MembersError(f"members file: {where}: {message}")


def validate(data, legacy=False):
    """Raise :class:`MembersError` unless *data* is a members file of format 1; returns *data*. *legacy* (``read`` of an old file) also takes ``scales`` None and the kind ``unknown``."""
    if not isinstance(data, dict):
        _fail("top level", "not a JSON object")
    if data.get("pyantigen_members") != FORMAT:
        _fail("pyantigen_members", f"format {data.get('pyantigen_members')!r}; this PyAntiGen reads format {FORMAT}")
    unknown = sorted(set(data) - set(TOP_KEYS))
    if unknown:
        _fail("top level", f"unknown key(s) {unknown}")
    kinds = KINDS + (("unknown",) if legacy else ())
    kind = data.get("kind")
    if kind not in kinds:
        _fail("kind", f"{kind!r} is not one of {', '.join(kinds)}")
    names, scales = data.get("names"), data.get("scales")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
        _fail("names", "a list of parameter names is needed")
    if len(set(names)) != len(names):
        _fail("names", f"repeated: {sorted({n for n in names if names.count(n) > 1})}")
    if not (scales is None and (legacy or kind in DRAW_KINDS)):
        if not isinstance(scales, list) or len(scales) != len(names) or any(s not in SCALES for s in scales):
            _fail("scales", f"one of {', '.join(SCALES)} is needed for each of the {len(names)} names")
    for group, members_of in (data.get("groups") or {}).items():
        if set(members_of) - set(names):
            _fail(f"groups.{group}", f"not in names: {sorted(set(members_of) - set(names))}")
    members = data.get("members")
    if not isinstance(members, list) or not members:
        _fail("members", "there are none")
    seen = set()
    for i, m in enumerate(members):
        _validate_member(m, i, kind, names, scales, seen)
    return data


def _validate_member(m, i, kind, names, scales, seen):
    where = f"member {m.get('id', f'number {i}') if isinstance(m, dict) else f'number {i}'}"
    if not isinstance(m, dict):
        _fail(where, "not a JSON object")
    unknown = sorted(set(m) - set(MEMBER_KEYS))
    if unknown:
        _fail(where, f"unknown key(s) {unknown}")
    mid = m.get("id")
    if not isinstance(mid, (int, np.integer)) or isinstance(mid, bool) or mid < 0:
        _fail(where, "id must be a whole number, 0 or more")
    if mid in seen:
        _fail(where, "its id is used twice")
    seen.add(mid)
    role = "optimum" if i == 0 else "member"
    if m.get("role") != role or (i == 0) != (mid == 0):
        _fail(where, f"role {m.get('role')!r} at position {i}: the first member, and only it, is the optimum, with id 0")
    values = m.get("values")
    if not isinstance(values, dict):
        _fail(where, "it has no values")
    missing, extra = sorted(set(names) - set(values)), sorted(set(values) - set(names))
    if missing or extra:
        _fail(where, "its values do not have the names of the file" + (f"; missing {missing}" if missing else "") + (f"; extra {extra}" if extra else ""))
    for k, n in enumerate(names):
        v = values[n]
        if not _number(v) or not math.isfinite(v):
            _fail(where, f"{n} = {v!r} is not a finite number")
        if scales is not None and scales[k] == "log10" and not v > 0:
            _fail(where, f"{n} = {v!r} on a log10 scale")
    dnll = m.get("dnll")
    if dnll is not None:
        if kind not in DNLL_KINDS:
            _fail(where, f"a {kind} member has no dnll (put the value its source recorded in origin)")
        if not _number(dnll) or not math.isfinite(dnll):
            _fail(where, f"dnll = {dnll!r} is not a finite number or null")
    if m.get("weight") is not None:
        _fail(where, "weights are not supported yet: no reducer uses them, and a band that ignored them would be wrong")
    if not isinstance(m.get("origin", {}), dict):
        _fail(where, "origin must be an object")


# ---------------------------------------------------------------------------------------------- building
def member(id, values, label="", dnll=None, **origin):
    """One member; id 0 is the optimum."""
    return {"id": int(id), "role": "optimum" if id == 0 else "member", "label": label or ("optimum" if id == 0 else f"member {id}"),
            "values": {n: float(v) for n, v in values.items()}, "dnll": None if dnll is None else float(dnll), "weight": None, "origin": origin}


def make(kind, names, scales, members, source=None, selection=None, groups=None):
    """A checked members file of format 1 (a dict for :func:`write`)."""
    data = {"pyantigen_members": FORMAT, "kind": kind, "names": list(names), "scales": None if scales is None else list(scales), "source": dict(source or {}), "selection": dict(selection or {}),
            "provenance": {"pyantigen": engine_version()}}
    if groups:
        data["groups"] = {g: list(v) for g, v in groups.items()}
    data["members"] = list(members)
    return validate(data)


def from_records(kind, names, scales, records, source=None, selection=None):
    """A members file from the flat records of ``Prediction_ensemble.extract_members`` and ``fd_members`` (``id, param, side, x_fixed, dnll, verdict, values``)."""
    return make(kind, names, scales, [_from_flat(r, kind) for r in records], source, selection)


def select_evenly(n_states, start, count):
    """The indices of *count* states evenly spaced from *start* to the last of *n_states*: a fixed rule, not a draw. Refuses a range that would pick a state twice."""
    if count < 1 or not 0 <= start < n_states:
        raise ValueError(f"cannot take {count} state(s) from {start} on of a chain of {n_states}")
    idx = np.linspace(start, n_states - 1, count).round().astype(int)
    if len(set(idx.tolist())) != count:
        raise ValueError(f"{count} states from {start} to {n_states - 1} would repeat a state")
    return idx


def with_optimum(data, values):
    """*data* with *values* as its member 0: draws made by another fit, drawn around this one's optimum. Only for draws: the dnll of a profile's points is measured from the optimum they have."""
    if data["kind"] not in DRAW_KINDS:
        raise MembersError(f"only draws can be given another optimum, not members of kind {data['kind']}")
    old = data["members"][0]
    new = member(0, values, "optimum", replaces=old["values"])
    return validate(dict(data, members=[new] + data["members"][1:]))


def flat(m):
    """*m* with ``param``, ``side``, ``x_fixed`` and ``verdict`` at the top as well: what the project hooks and the open-side check are given."""
    o = m["origin"]
    return {"param": o.get("param", m["label"]), "side": o.get("side", ""), "x_fixed": o.get("x_fixed"), "verdict": o.get("verdict", "converged"), **m}


# ---------------------------------------------------------------------------------------------- reading and writing
def write(path, data):
    """Check *data* and write it, atomically, as strict JSON."""
    validate(data)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w") as fh:
            json.dump(data, fh, indent=1, allow_nan=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def read(path):
    """The members file at *path* as format 1, checked. A file without ``pyantigen_members`` is one of the shapes written before the format: it is converted in memory, its ``scales`` are
    None when it has none, and its ``kind`` is ``unknown`` when nothing in it says."""
    with open(path) as fh:
        data = json.load(fh)
    try:
        if isinstance(data, dict) and "pyantigen_members" in data:
            return validate(data)
        return validate(_from_legacy(data), legacy=True)
    except MembersError as exc:
        raise MembersError(f"{path}: {exc}") from None


def need(data, what, kinds, scales=True):
    """Refuse *data* for the use *what* when its kind is not in *kinds*, or it has no scales."""
    if data["kind"] not in kinds:
        raise MembersError(f"{what} needs members of kind {' or '.join(k for k in kinds if k != 'unknown')}; this file holds kind {data['kind']}")
    if scales and data["scales"] is None:
        raise MembersError(f"{what} needs the parameters' scales, and this members file (made before format 1) has none")


def _legacy_kind(data, members):
    if any(m.get("verdict") == "fd" for m in members):
        return "fd"
    if any(str(m.get("param", "")).startswith("ppl:") for m in members):
        return "ppl"
    if any(m.get("x_fixed") is not None for m in members):
        return "profile"
    if "agg_source" in data:
        return "cut"
    return "chain" if "source" in data else "unknown"


def _from_flat(m, kind):
    optimum = m.get("id") == 0
    param, side = m.get("param"), m.get("side")
    keep = {k: v for k, v in m.items() if k not in ("id", "values", "dnll", "param", "side")}
    dnll = m.get("dnll")
    if dnll is not None and not (_number(dnll) and math.isfinite(dnll)):
        dnll = None                                                       # the NaN of a finite-difference member
    if kind in DNLL_KINDS or kind == "fd":
        if param is not None and not optimum:
            keep.update(param=param, side=side or "")
        label = " ".join(str(v) for v in (param, side) if v)
        dnll = None if kind == "fd" else dnll
    else:
        label = str(param or "")                                          # 'pair3': a label, not a parameter; side repeats its number
        if dnll is not None and not optimum:
            keep["dnll_recorded"] = dnll                                  # above some optimum of the chain's own objective
        dnll = None
    out = {"id": m.get("id"), "role": "optimum" if optimum else "member", "label": label or f"member {m.get('id')}", "dnll": dnll, "weight": None, "origin": keep}
    if "values" in m:
        out["values"] = m["values"]
    return out


def _from_legacy(data):
    members = data.get("members") if isinstance(data, dict) else None
    if not isinstance(members, list) or not members or not all(isinstance(m, dict) for m in members):
        raise MembersError("members file: no list of members")
    if members[0].get("id") != 0 or str(members[0].get("param", "optimum")) != "optimum":
        raise MembersError("members file: its first member is not the optimum (id 0), the line a band is drawn around. Points that extend another ensemble belong in one file with it")
    kind = _legacy_kind(data, members)
    names = data.get("names") or list(members[0].get("values") or {})
    return {"pyantigen_members": FORMAT, "kind": kind, "names": list(names), "scales": data.get("scales"), "selection": {}, "provenance": {},
            "source": {k: v for k, v in data.items() if k not in ("names", "scales", "members")}, "members": [_from_flat(m, kind) for m in members]}


# ---------------------------------------------------------------------------------------------- identity
def file_sha256(*paths):
    """The sha256 of the files *paths*, in that order (names not included)."""
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def engine_version():
    """The commit of this PyAntiGen when it runs from a git checkout (``-dirty`` when tracked files are changed), else its version."""
    import subprocess

    import pyantigen
    folder = os.path.dirname(os.path.abspath(pyantigen.__file__))
    if os.path.exists(os.path.join(os.path.dirname(folder), ".git")):
        try:
            out = subprocess.run(["git", "-C", folder, "describe", "--always", "--dirty", "--exclude=*"], capture_output=True, text=True, timeout=30)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return pyantigen.__version__
