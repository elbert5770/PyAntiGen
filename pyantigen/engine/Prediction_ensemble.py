"""Pointwise 95% prediction bands from the parameter vectors of a stored profile: the profile ensemble.

METHOD. For a model output z = g(theta) at one time, the pointwise 95% confidence interval is the range of g over the set of parameter vectors whose negative
log-likelihood is within chi2(1, 0.95) / 2 = 1.9207 of its minimum, the interval of the prediction profile likelihood (Kreutz, Raue and Timmer, BMC Systems Biology
2012; check the reference before use). Every point of every profile stored by the AMICI profile stage carries the full parameter vector of that point, fitted with the
profiled parameter held; those with dnll <= 1.9207 are the *members* of the set. The band is the minimum and maximum, at each time, of the model curve over the members
(the optimum included).

WHAT IT IS NOT. The band is pointwise, not simultaneous; it is a band for the model curve conditional on the declared noise floors and the model structure, not a
prediction interval for new observations; and it is only as independent as the residuals the likelihood assumed. It is an INNER APPROXIMATION of the exact interval: the
members lie on the one-dimensional profile paths, not throughout the set, so the exact band can be wider where a prediction is extreme in a direction between them.
:func:`build_band` reports how the band grows as members are added, which shows whether the profile paths are exhausted (not that the set is covered). The delta-method
band (:func:`delta_band`) is the cross-check: symmetric, quadratic, built from the Fisher information of the fit.

This module has no project imports and no plotting. ``Prediction_record`` records and draws lines, ``Prediction`` drives the stages from ``Model_run.py --predict ensemble``.
"""
import glob
import json
import math
import os
import re

import numpy as np

from pyantigen.engine.Profile_record import DNLL_95 as LEVEL

KINDS = ("profile", "pins", "relax", "confirm", "fill", "dense", "recheck", "backfill")     # the files of a profile side that hold points


# ---------------------------------------------------------------------------------------------- members
def to_values(names, scales, x):
    """Linear parameter values from an optimizer-space vector: 10**x for the log10 parameters, x itself for the others."""
    return {n: (10.0 ** float(v) if sc == "log10" else float(v)) for n, sc, v in zip(names, scales, x)}


def extract_members(records_by_side, names, scales, optimum, level=LEVEL):
    """The members of the sublevel set from stored profile records.

    *records_by_side* is ``{(param, side): [PointRecord, ...]}`` (every kind of the side); the lowest dnll at each x is taken as the profile does (``curve``),
    points with dnll <= *level* and a full vector are kept, duplicates (the same vector) dropped. The optimum is member 0.
    """
    from pyantigen.engine.Profile_record import curve
    members = [{"id": 0, "param": "optimum", "side": "", "x_fixed": None, "dnll": 0.0, "verdict": "converged", "values": to_values(names, scales, optimum)}]
    seen = {tuple(np.round(np.asarray(optimum, float), 9))}
    for (param, side), records in sorted(records_by_side.items()):
        for q in curve(records):
            if q.dnll > level or q.x is None or len(q.x) != len(names):
                continue
            key = tuple(np.round(np.asarray(q.x, float), 9))
            if key in seen:
                continue
            seen.add(key)
            members.append({"id": len(members), "param": param, "side": side, "x_fixed": float(q.x_fixed), "dnll": float(q.dnll), "verdict": q.verdict,
                            "values": to_values(names, scales, q.x)})
    return members


def read_store(store_dir):
    """``(names, scales, optimum, records_by_side)`` of an AMICI profile store folder (``meta.json`` and the ``<kind>_<k>_<up|down>`` files)."""
    from pyantigen.engine import Profile as PR
    meta = json.load(open(os.path.join(store_dir, "meta.json")))
    names, scales = meta["names"], meta["scales"]
    by_side = {}
    for k, n in enumerate(names):
        for lab in ("up", "down"):
            st = PR.JsonlStore(store_dir, f"{k}_{lab}")
            by_side[(n, lab)] = [r for kind in KINDS for r in st.read(kind)]
    return names, scales, meta["x"], by_side


def store_files(store_dir):
    """The files of a profile store that :func:`read_store` reads, in a fixed order: what a members file made from it is a function of."""
    n = len(json.load(open(os.path.join(store_dir, "meta.json")))["names"])
    points = (os.path.join(store_dir, f"{kind}_{k}_{lab}.jsonl") for k in range(n) for lab in ("up", "down") for kind in KINDS)
    return [os.path.join(store_dir, "meta.json")] + [p for p in points if os.path.exists(p)]


def fd_members(names, scales, optimum, delta=0.01):
    """The members for central finite differences: the optimum (id 0) and every parameter moved by +delta (id 1 + 2j) and -delta (id 2 + 2j) in optimizer space."""
    nan = float("nan")
    members = [{"id": 0, "param": "optimum", "side": "", "x_fixed": None, "dnll": 0.0, "verdict": "converged", "values": to_values(names, scales, optimum)}]
    for j, n in enumerate(names):
        for sign, lab in ((1.0, "+"), (-1.0, "-")):
            x = np.array(optimum, float)
            x[j] += sign * delta
            members.append({"id": len(members), "param": n, "side": lab, "x_fixed": float(x[j]), "dnll": nan, "verdict": "fd", "values": to_values(names, scales, x)})
    return members


def member_id(path):
    return int(os.path.basename(path).split("_")[1].split(".")[0])


def member_files(directory):
    """``{member id: path}`` of the finished ``member_<id>.npz`` files in *directory* (a ``.tmp.`` file is a member still being written)."""
    return {member_id(f): f for f in glob.glob(os.path.join(directory, "member_*.npz")) if ".tmp." not in f}


# ---------------------------------------------------------------------------------------------- band
def curve_order(k):
    m = re.match(r"^([A-Z]+)(\d*)_?(\d+)\.([fa]?)(\d+)$", k)
    if not m:
        return (k, 0, 0, 0)
    fig, n_fig, ax, kind, line = m.groups()
    return (fig, int(n_fig or 0), int(ax), int(line) + {"": 0, "f": 10**6, "a": 2 * 10**6}[kind])


def curve_keys(files):
    """The line keys found in the member files, from the first one (a key ``M0.3`` has the arrays ``M0.3:t``, ``M0.3:y`` and ``M0.3:label``), in figure order."""
    with np.load(files[0], allow_pickle=False) as z:
        return sorted({k.rsplit(":", 1)[0] for k in z.files if k.endswith(":t")}, key=curve_order)


MINMAX = {"method": "minmax"}
PERCENTILE = {"method": "percentile", "q": [0.025, 0.975]}
KEYS_AT_ONCE = 48          # lines reduced in one pass over the member files: each pass opens every file once and holds this many lines of every member


def parse_reduce(text):
    """``minmax``, ``percentile`` (2.5 to 97.5 %) or ``percentile:0.05:0.95`` as a reducer: ``{"method": ...}``, with ``q`` the two quantiles."""
    words = [w for w in re.split(r"[,:;]", (text or "").strip()) if w]
    if words == ["minmax"]:
        return dict(MINMAX)
    if words[:1] == ["percentile"] and len(words) in (1, 3):
        try:
            q = [float(w) for w in words[1:]] or list(PERCENTILE["q"])
        except ValueError:
            q = []
        if len(q) == 2 and 0.0 < q[0] < q[1] < 1.0:
            return {"method": "percentile", "q": q}
    raise ValueError(f"reducer {text!r}: minmax, percentile, or percentile:LO:HI with 0 < LO < HI < 1")


def default_reduce(kind):
    """The reducer that gives members of *kind* their meaning: the points of a profile are inside or on the edge of a confidence set, so their extremes are its extent; draws from a posterior
    have extremes that only grow with their number, so theirs is the central 95 %."""
    return dict(PERCENTILE, q=list(PERCENTILE["q"])) if kind in ("chain", "cut") else dict(MINMAX)


def reduced(reduce, Y):
    """The rows of *Y* (one per member, the optimum first) that the reducer uses: all of them for ``minmax``, without the optimum for ``percentile`` (it is not a draw)."""
    if reduce["method"] == "minmax":
        return Y
    if len(Y) < 3:
        raise ValueError("a percentile band needs the optimum and at least two draws")
    return Y[1:]


def limits(reduce, rows):
    """``(lo, hi)`` over the first axis of *rows* (what :func:`reduced` returned)."""
    if reduce["method"] == "minmax":
        return rows.min(axis=0), rows.max(axis=0)
    return tuple(np.quantile(rows, reduce["q"], axis=0))


def build_band(files, keys=None, reduce=MINMAX):
    """``{key: dict(t, lo, hi, opt, n, peak_lo, peak_hi, ...)}`` from member files (``member_0.npz`` is the optimum); members are on the first file's t grid
    (interpolated onto it if they are not). *reduce* is ``{"method": "minmax"}`` (the envelope, the optimum included) or ``{"method": "percentile", "q": [lo, hi]}`` (pointwise quantiles of the
    members, linear interpolation, the optimum left out: it is a fit, not a draw). Also ``growth``: the band's mean width from the first 1, 2, 4, 8, ... rows, in file order, and ``outside``: the
    share of times at which the optimum's curve lies outside the band (never with ``minmax``)."""
    files = sorted(files, key=member_id)
    if not files or member_id(files[0]) != 0:
        raise ValueError("member 0, the optimum the band is drawn around, has no file")
    with np.load(files[0], allow_pickle=False) as z:
        grid = {k: z[f"{k}:t"] for k in (keys or curve_keys(files))}
        grid = {k: t for k, t in grid.items() if len(t) >= 20}                # fewer points: a reference mark or a two-point segment, not a curve of the model
        labels = {k: str(z[f"{k}:label"]) if f"{k}:label" in z.files else "" for k in grid}
    out, keys = {}, list(grid)
    for start in range(0, len(keys), KEYS_AT_ONCE):
        batch = keys[start:start + KEYS_AT_ONCE]
        Ys = {k: np.empty((len(files), len(grid[k]))) for k in batch}
        for i, f in enumerate(files):
            with np.load(f, allow_pickle=False) as z:
                for k in batch:
                    t, y, t0 = z[f"{k}:t"], z[f"{k}:y"], grid[k]
                    Ys[k][i] = y if (len(t) == len(t0) and np.allclose(t, t0)) else np.interp(t0, t, y)
        for k in batch:
            out[k] = dict(_band_of(grid[k], Ys.pop(k), reduce), label=labels[k])
    return out


def _band_of(t0, Y, reduce):
    rows = reduced(reduce, Y)
    lo, hi = limits(reduce, rows)
    growth, n = [], 1
    while True:
        m = min(n, len(rows))
        a, b = limits(reduce, rows[:m])
        growth.append((m, float(np.mean(b - a))))
        if m == len(rows):
            break
        n *= 2
    tol = 1e-9 * (float(np.ptp(Y[0])) or 1.0)
    peak, tpeak = limits(reduce, rows.max(axis=1)), limits(reduce, t0[rows.argmax(axis=1)])
    return {"t": t0, "lo": lo, "hi": hi, "opt": Y[0], "n": len(rows), "outside": float(np.mean((Y[0] < lo - tol) | (Y[0] > hi + tol))), "nonfinite": int((~np.isfinite(Y)).sum()),
            "peak_opt": float(Y[0].max()), "peak_lo": float(peak[0]), "peak_hi": float(peak[1]), "tpeak_opt": float(t0[Y[0].argmax()]), "tpeak_lo": float(tpeak[0]),
            "tpeak_hi": float(tpeak[1]), "growth": growth}


def write_band(band, path, meta=None):
    """Write *band*; *meta* (a dict: how it was reduced, from what) is kept in the file under ``meta:json``, see :func:`read_band_meta`."""
    arrays = {}
    for key, b in band.items():
        for name in ("t", "lo", "hi", "opt"):
            arrays[f"{key}:{name}"] = b[name]
    if meta is not None:
        arrays["meta:json"] = np.array(json.dumps({"pyantigen_band": 1, **meta}, sort_keys=True))
    np.savez_compressed(path, **arrays)


def read_band(path):
    """The band file written by :func:`write_band` as ``{key: dict(t, lo, hi, opt)}``."""
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            key, name = k.rsplit(":", 1)
            if key != "meta":
                out.setdefault(key, {})[name] = z[k]
    return out


def read_band_meta(path):
    """What :func:`write_band` was told about the band; ``{}`` for a file made before it was recorded."""
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["meta:json"])) if "meta:json" in z.files else {}


def graft(target, source, prefixes, rtol=1e-6, member0=None):
    """*target* (a band) with lines of *source* (another figure's band) added under other keys: ``prefixes`` = {"S10.": "M6."} copies every line ``S10.<k>`` to ``M6.<k>``.

    For a panel that a figure draws from what another figure saved: its own ensemble never simulates those lines, and the other figure's ensemble recorded them. The band it gets is the source's, so
    it has the source's uncertainty and not the target's. Refused: a source prefix without lines, a line the target already has, and, when *member0* (the target's ``member_0.npz``) recorded
    the line, an optimum curve that differs from it by more than *rtol* of its range."""
    out = dict(target)
    for src, dst in prefixes.items():
        # a line is ``<k>`` and a stacked area's upper boundary ``f<k>``; an annotation (``a<k>``) has no band
        lines = {k[len(src):]: k for k in source if k.startswith(src) and re.fullmatch(r"f?\d+", k[len(src):])}
        if not lines:
            raise ValueError(f"graft: the source band has no lines {src}<k>")
        for k, key in sorted(lines.items(), key=lambda kv: (kv[0].startswith("f"), int(kv[0].lstrip("f")))):
            if dst + k in out:
                raise ValueError(f"graft: the target band already has the line {dst + k}")
            out[dst + k] = {n: np.array(v) if isinstance(v, np.ndarray) else v for n, v in source[key].items()}
            if member0 is not None:
                with np.load(member0, allow_pickle=False) as z:
                    if f"{dst}{k}:y" in z.files:
                        y, b = z[f"{dst}{k}:y"], out[dst + k]
                        if len(y) != len(b["opt"]) or not np.allclose(z[f"{dst}{k}:t"], b["t"]) or np.max(np.abs(y - b["opt"])) > rtol * (float(np.ptp(y)) or 1.0):
                            raise ValueError(f"graft: {key} is not the curve the target figure draws as {dst + k}")
    return out


def band_table(band, min_rel=1e-6):
    """Rows ``(key, label, max width, range of the optimum's line, relative width, growth after half the members, growth at all)`` for the lines whose band is not zero, widest first."""
    rows = []
    for key, b in band.items():
        w = float(np.max(b["hi"] - b["lo"]))
        span = float(np.ptp(b["opt"])) or 1.0
        if w / span < min_rel:
            continue
        g = b["growth"]
        half = next((v for n, v in g if n >= max(b["n"] // 2, 1)), g[-1][1])
        rows.append((key, b.get("label", ""), w, span, w / span, half, g[-1][1]))
    return sorted(rows, key=lambda r: -r[4])


def annotation_ranges(files, reduce=MINMAX):
    """``{key: dict(label, x0, lo, hi, n, ids)}`` for the annotations (``<key>.a<n>:x``) recorded in the member files: the position of each one in the optimum (member 0)
    and its range (*reduce*, as for :func:`build_band`) over the members that have it (a plot function that writes a derived number under an axis, such as the age at which a curve reaches a level)."""
    vals = {}
    for f in sorted(files, key=member_id):
        mid = member_id(f)
        with np.load(f, allow_pickle=False) as z:
            for k in z.files:
                if k.endswith(":x"):
                    key = k[:-2]
                    vals.setdefault(key, []).append((mid, float(z[k][0]), str(z[f"{key}:label"])))
    out = {}
    for key, v in vals.items():
        xs = np.array([x for mid, x, _ in v if mid != 0 or reduce["method"] == "minmax"])
        if not len(xs):
            continue                                                         # only the optimum has it
        lo, hi = limits(reduce, xs)
        zero = next((x for mid, x, _ in v if mid == 0), float("nan"))
        out[key] = {"label": v[0][2], "x0": zero, "lo": float(lo), "hi": float(hi), "n": len(xs), "ids": [mid for mid, _, _ in v]}
    return out


# ---------------------------------------------------------------------------------------------- delta method (the cross-check)
def delta_band(files_by_id, n_params, delta, cov, z=1.96):
    """``{key: dict(t, opt, lo, hi, G)}``: the delta-method band ``opt +- z * sqrt(g' cov g)`` per line, with the central-difference sensitivity g of the line to the
    parameters (columns in the order of *cov*, optimizer space). *files_by_id* maps the member ids of :func:`fd_members` to their files."""
    keys = curve_keys([files_by_id[0]])
    out = {}
    for key in keys:
        def load(i):
            with np.load(files_by_id[i], allow_pickle=False) as zz:
                return zz[f"{key}:t"], zz[f"{key}:y"]
        t0, y0 = load(0)
        G = np.zeros((len(t0), n_params))
        for j in range(n_params):
            (tp, yp), (tm, ym) = load(1 + 2 * j), load(2 + 2 * j)
            yp = yp if len(tp) == len(t0) and np.allclose(tp, t0) else np.interp(t0, tp, yp)
            ym = ym if len(tm) == len(t0) and np.allclose(tm, t0) else np.interp(t0, tm, ym)
            G[:, j] = (yp - ym) / (2.0 * delta)
        half = z * np.sqrt(np.maximum(np.einsum("tj,jk,tk->t", G, np.asarray(cov, float), G), 0.0))
        out[key] = {"t": t0, "opt": y0, "lo": y0 - half, "hi": y0 + half, "G": G}
    return out


def compare_bands(ens, dlt, min_rel=1e-6):
    """Rows ``(key, label, ensemble max width, delta max width, ratio delta/ensemble, share of times the ensemble band lies inside the delta band, ensemble width / line range)``
    for lines whose ensemble or delta band is not zero, by decreasing ratio."""
    rows = []
    for key, e in ens.items():
        d = dlt.get(key)
        if d is None:
            continue
        we, wd = float(np.max(e["hi"] - e["lo"])), float(np.max(d["hi"] - d["lo"]))
        span = float(np.ptp(e["opt"])) or 1.0
        if max(we, wd) / span < min_rel:
            continue
        tol = 1e-9 * span
        inside = float(np.mean((e["lo"] >= d["lo"] - tol) & (e["hi"] <= d["hi"] + tol)))
        rows.append((key, e.get("label", ""), we, wd, wd / we if we > 0 else float("inf"), inside, we / span))
    return sorted(rows, key=lambda r: -r[4])


# ---------------------------------------------------------------------------------------------- open sides
def open_side_check(data, member_files_by_id, band, fractions=(0.5, 0.75), min_rel=1e-6):
    """For each profile side (parameter, up or down) that has members, how much do the curves still move toward the farthest member of the side? On a side that is
    open (its last point is still inside the level, at the declared box) this is the plateau test. Returns
    ``[(param, side, decades, key, label, fraction, change, band width, change / width)]``: *change* is the largest difference over time between the curve of the
    farthest member and the curve of the member nearest to *fraction* of the way out (in optimizer units), *band width* the largest width of the whole band of that line.
    A ratio near 0 means the curve has stopped moving (a plateau, the band does not depend on where the box ends); a ratio near 1 means the end of the side still
    sets the band. *data* is the members file (``names``, ``scales``, ``members``)."""
    names, scales = data["names"], data["scales"]
    opt = data["members"][0]["values"]
    out = []
    by_side = {}
    for m in data["members"][1:]:
        by_side.setdefault((m["param"], m["side"]), []).append(m)

    def pos(m):
        return float(m["x_fixed"])                                  # the profiled parameter's value in optimizer space
    for (param, side), ms in sorted(by_side.items()):
        i = names.index(param)
        x_opt = math.log10(opt[param]) if scales[i] == "log10" else opt[param]
        ms = sorted(ms, key=lambda m: abs(pos(m) - x_opt))
        far = ms[-1]
        reach = abs(pos(far) - x_opt)
        for frac in fractions:
            near = min(ms, key=lambda m: abs(abs(pos(m) - x_opt) - frac * reach))
            if near is far:
                continue
            with np.load(member_files_by_id[far["id"]], allow_pickle=False) as zf, np.load(member_files_by_id[near["id"]], allow_pickle=False) as zn:
                for key, b in band.items():
                    width = float(np.max(b["hi"] - b["lo"]))
                    if width <= min_rel * (float(np.ptp(b["opt"])) or 1.0) or width < 1e-4 * float(np.max(np.abs(b["opt"]))):
                        continue                                      # no band, or a band that is rounding noise on a line that is itself tiny
                    t0 = zf[f"{key}:t"]
                    yf = zf[f"{key}:y"]
                    yn = np.interp(t0, zn[f"{key}:t"], zn[f"{key}:y"])
                    change = float(np.max(np.abs(yf - yn)))
                    label = str(zf[f"{key}:label"]) if f"{key}:label" in zf.files else ""
                    out.append((param, side, reach, key, label, frac, change, width, change / width if width > 0 else 0.0))
    return out
