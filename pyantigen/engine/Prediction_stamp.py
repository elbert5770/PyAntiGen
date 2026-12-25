"""What a member's file was made from, and whether a folder of member files is one set.

``member_<id>.npz`` holds the curves of one parameter vector. Its name says which member it is and nothing about the members file, the figure, the model or the plotting code behind it, so a
file left from another run was reused, and a band was reduced from whatever the folder held. Each file now carries a *stamp* (the array ``stamp:json``):

    member   the digest of its parameter values           figure   the --simulate key
    model    the digest of the model text, comments left out       code     the digest of the project's Modules/*.py, read when the task starts

``run`` skips a file only when all four are what it would write now. ``band`` (and the stages that compare curves) refuses a folder whose files do not agree on figure, model and code, that lacks
a member, or that holds one that is not in the members file. The members file as a whole is not part of the comparison, so an ensemble can be extended without simulating its first members again;
the stamp records its digest and size for information.

Code outside ``Modules`` (a project's tools, the engine, the data files) is not in the stamp.

What was made before the stamp cannot be checked. ``--predict-allow`` names what to accept: ``unstamped`` files, ``mixed`` model and code, a ``partial`` set. A wrong member or figure and a missing
optimum are never accepted.
"""
import hashlib
import importlib
import json
import os
import re
import time

import numpy as np

from pyantigen.engine.Prediction_members import MembersError

KEY = "stamp:json"
ALLOW = ("partial", "unstamped", "mixed")
MUST_MATCH = ("member", "figure")              # never waived
MAY_MIX = ("model", "code")                    # waived by 'mixed'


def _digest(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()[:16]


def values_digest(values):
    return _digest(json.dumps({n: float(v) for n, v in values.items()}, sort_keys=True))


def model_digest(text):
    """The digest of an Antimony model without its comments, trailing blanks and empty lines: an edit of a comment is not another model."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    lines = (re.split(r"//|#", line, maxsplit=1)[0].rstrip() for line in text.splitlines())
    return _digest("\n".join(line for line in lines if line.strip()))


def settled(read, expected=None, pause=2.0, tries=5):
    """The value of *read()* once it is *expected*, or once two reads in a row agree. The tasks of an array generate the same model files into the same folder as each of them starts, so one
    read can see a file that another task is writing; that is not a changed model."""
    last = read()
    for _ in range(tries):
        if last == expected:
            break
        time.sleep(pause)
        last, before = read(), last
        if last == before:
            break
    return last


DEFINITIONS = "Prediction_registry.py"


def code_digest(package="Modules"):
    """The digest of every ``.py`` file of the project's *package*, names included; ``none`` when there is no such package. The definitions (``Prediction_registry.py``) are left out: what they say
    about a simulation, the figure and the members, is in the stamp itself, and the rest (the reducer, the footnote) must be free to change while members are run."""
    try:
        folders = list(importlib.import_module(package).__path__)
    except ModuleNotFoundError as exc:
        if exc.name != package:
            raise
        return "none"
    h = hashlib.sha256()
    for folder in folders:
        for root, dirs, names in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for name in sorted(n for n in names if n.endswith(".py") and n != DEFINITIONS):
                path = os.path.join(root, name)
                with open(path, "rb") as fh:
                    h.update(os.path.relpath(path, folder).encode() + b"\0" + fh.read() + b"\0")
    return h.hexdigest()[:16]


def make(values, figure, model, code, **info):
    return {"member": values_digest(values), "figure": figure, "model": model, "code": code, **info}


def array(stamp):
    """*stamp* as the array saved under :data:`KEY`."""
    return np.array(json.dumps(stamp, sort_keys=True))


def read(path):
    """The stamp of a member file, None when it has none."""
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z[KEY])) if KEY in z.files else None


def parse_allow(text):
    words = {w for w in re.split(r"[,:;\s]+", text or "") if w}
    if words - set(ALLOW):
        raise MembersError(f"--predict-allow takes {', '.join(ALLOW)} (':' separated), not {', '.join(sorted(words - set(ALLOW)))}")
    return words


def reusable(path, want, allow=()):
    """True when the member file *path* is what a run with the stamp *want* would write; an error, which says what differs, when it is not."""
    have = read(path)
    if have is None:
        if "unstamped" in allow:
            return True
        raise MembersError(f"{path} exists and has no stamp, so what it was made from is not known. Use another --predict-out folder, or --predict-allow unstamped to take it as it is")
    differ = [k for k in MUST_MATCH + MAY_MIX if have.get(k) != want[k] and not (k in MAY_MIX and "mixed" in allow)]
    if differ:
        hint = "" if set(differ) & set(MUST_MATCH) else ", or --predict-allow mixed to keep it"
        raise MembersError(f"{path} was made with another {_words(differ)}. Use another --predict-out folder{hint}")
    return True


def _words(keys):
    names = {"member": "parameter vector", "figure": "figure", "model": "model", "code": "version of the project's Modules"}
    return " and ".join(names[k] for k in keys)


def _some(ids):
    ids = sorted(ids)
    return ", ".join(map(str, ids[:8])) + (f" ... ({len(ids)} in all)" if len(ids) > 8 else "")


def check(files, data=None, allow=(), log=print):
    """Refuse a set of member files *files* (``{id: path}``) that is not one complete set; returns what the files say of themselves (``figure``, ``model``, ``code``, ``kind``, ``complete``).

    *data* is the members file (``Prediction_members.read``). Without it the parameter vectors cannot be compared, and a missing member is only reported, from the number the stamps recorded."""
    allow = set(allow)
    if 0 not in files:
        raise MembersError("member 0, the optimum the band is drawn around, has no file")
    stamps = {i: read(p) for i, p in files.items()}
    bare = [i for i, s in stamps.items() if s is None]
    if data is not None:
        want = {m["id"]: m for m in data["members"]}
        extra, missing = set(files) - set(want), set(want) - set(files)
        if extra:
            raise MembersError(f"the folder has files of members that are not in the members file: {_some(extra)}")
        if missing and "partial" not in allow:
            raise MembersError(f"{len(missing)} of {len(want)} members have no file: {_some(missing)}. A band without them is too narrow; finish the run, or --predict-allow partial")
        wrong = [i for i, s in stamps.items() if s is not None and s["member"] != values_digest(want[i]["values"])]
        if wrong:
            raise MembersError(f"these files were made with other parameter values than the members file has: {_some(wrong)}")
    if bare and len(bare) < len(files) and "unstamped" not in allow:
        raise MembersError(f"some files have no stamp (members {_some(bare)}) and the others do, so they are not from one run; --predict-allow unstamped takes them as they are")
    if bare and data is not None and "unstamped" not in allow:
        raise MembersError("the files have no stamp (made before it existed), so they cannot be checked against the members file; --predict-allow unstamped takes them as they are")
    if bare:
        log(f"WARNING: {len(bare)} of {len(files)} member file(s) have no stamp: the model, code and parameter values they were made with are not checked")
    out = {}
    for key in ("figure",) + MAY_MIX:
        groups = {}
        for i, s in stamps.items():
            if s is not None:
                groups.setdefault(s.get(key), []).append(i)
        if len(groups) > 1 and not (key in MAY_MIX and "mixed" in allow):
            parts = "; ".join(f"{k}: members {_some(v)}" for k, v in groups.items())
            hint = " (--predict-allow mixed takes them together)" if key in MAY_MIX else ""
            raise MembersError(f"the files were made with more than one {_words([key])}: {parts}{hint}")
        out[key] = next(iter(groups)) if len(groups) == 1 else (sorted(groups) or None)
    stamped = [s for s in stamps.values() if s is not None]
    if data is not None:
        out["complete"] = not (set(want) - set(files))
    else:
        expected = max((s.get("n_members") or 0 for s in stamped), default=0)
        out["complete"] = len(files) >= expected if expected else None
        if expected > len(files):
            log(f"WARNING: {len(files)} of {expected} members have a file: the band is too narrow if the run is not finished (--predict-members makes this an error)")
    kinds = {s.get("kind") for s in stamped}
    out["kind"] = data["kind"] if data is not None else (kinds.pop() if len(kinds) == 1 else None)
    return out
