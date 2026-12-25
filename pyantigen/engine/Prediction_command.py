"""``Model_predict.py KEY STAGE``: one command for every prediction the project's ``PREDICTION_REGISTRY`` defines (``Prediction_spec``).

    check     read the definition and build its members in memory: what would be done, and what exists. Writes nothing
    members   the parameter vectors of the source, as members.json
    run       simulate the figure once per member (--task I --ntasks N: this task's share)
    band      reduce the member files to band.npz, and graft the lines other definitions lend it
    plot      draw the figure with the band behind its lines
    status    what exists, and whether it is up to date. Writes nothing

Everything of a definition is in one folder, ``results/predict/<key>_<model>_<source>/``: ``spec.json`` (the definition as it was used), ``members.json``, ``members/member_<id>.npz``, ``band.npz``
and ``figure/``. The name follows the model and what the definition simulates, so another model or another source is another folder and nothing is overwritten by it.

The simulations themselves run in a work tree in ``$TMPDIR`` (``--work`` for another place) that is removed afterwards.

The project's script supplies what only it knows (see the template's ``Model_predict.py``)::

    main(PREDICTION_REGISTRY, EXPERIMENT_dict, settings)

where ``settings(figure, generate)`` returns the run settings of ``Model_run.py --simulate figure`` (``MODEL_NAME``, ``REPO_ROOT``, ...) and generates the model files first when *generate* is true.
"""
import argparse
import datetime
import glob
import json
import os
import re
import shutil
import tempfile

from pyantigen.engine import Prediction as P
from pyantigen.engine import Prediction_ensemble as PE
from pyantigen.engine import Prediction_members as PM
from pyantigen.engine import Prediction_spec as SP
from pyantigen.engine import Prediction_stamp as PS

STAGES = ("check", "members", "run", "band", "plot", "status")
GENERATE = ("members", "run", "plot")           # the stages that write the model files first, as Model_run.py does; the others take the files as they are


class Job:
    """One definition of the registry, with the model it runs on and its folder."""

    def __init__(self, key, registry, experiments, settings, generate=False):
        if key not in registry:
            raise SP.SpecError(f"{key!r} is not in PREDICTION_REGISTRY ({', '.join(registry) or 'it is empty'})")
        self.key, self.registry, self.experiments, self.settings = key, registry, experiments, settings
        self.spec = SP.validate(key, registry[key], experiments, registry)
        self.run_settings = settings(self.spec["figure"], generate)
        self.repo = self.run_settings["REPO_ROOT"]
        self.model = PS.settled(self._model) if generate else self._model()          # the tasks of an array generate the files at the same time
        self.folder = os.path.join(self.repo, "results", "predict", SP.folder_name(key, self.spec, self.model))
        self.members_path, self.files_dir, self.band_path = (os.path.join(self.folder, n) for n in ("members.json", "members", "band.npz"))

    @property
    def generated(self):
        """Whether the model has its generated file: before that its digest, and so the folder's name, is not the one ``members`` will use."""
        name = self.run_settings["MODEL_NAME"]
        return any(os.path.exists(os.path.join(self.repo, d, name, f"{name}_reactions.txt")) for d in ("antimony_models", "generated"))

    def _model(self):
        from pyantigen.generate.antimony_utils import load_antimony_files
        text = load_antimony_files(self.run_settings["MODEL_NAME"], self.repo)
        if not text.strip():
            raise SP.SpecError(f"{self.key}: the model {self.run_settings['MODEL_NAME']} has no files yet; 'members' generates them")
        return PS.model_digest(text)

    def rel(self, path):
        return os.path.relpath(path, self.repo)

    def args(self, **kw):
        """The options of a ``--predict ensemble`` stage, with this folder's paths."""
        a = {"simulate": self.spec["figure"], "predict_members": self.members_path, "predict_out": self.files_dir, "predict_band": self.band_path, "predict_tree": self.key,
             "predict_task": 0, "predict_ntasks": 1, "predict_only": "", "predict_allow": "", "predict_note": "", "predict_edges": "", "predict_reduce": "", "predict_work": None}
        return argparse.Namespace(**{**a, **kw})

    # ------------------------------------------------------------------------------------------ members
    def build(self):
        """The members of the definition's source, in memory."""
        source, hooks = self.spec["source"], P.project_hooks()
        if source["kind"] == "profile":
            store = os.path.join(self.repo, source["store"])
            if not os.path.exists(os.path.join(store, "meta.json")):
                raise SP.SpecError(f"{self.key}.source.store: no meta.json in {store}")
            data = P.profile_members(store, source.get("level", PE.LEVEL))
        elif source["kind"] == "hook":
            fn = getattr(hooks, "prediction_members", None)
            if fn is None:
                raise SP.SpecError(f"{self.key}.source: kind 'hook' needs prediction_members(key, options) in Modules/Predict_hooks.py")
            return PM.validate(fn(self.key, dict(source.get("options", {}))))
        else:
            path = os.path.join(self.repo, source["path"])
            if not os.path.exists(path):
                raise SP.SpecError(f"{self.key}.source.path: no file {path}")
            sha = PM.file_sha256(path)
            if source.get("sha256", sha) != sha:
                raise SP.SpecError(f"{self.key}.source.sha256: {path} is not the file the definition was written for (its sha256 is {sha})")
            data = PM.read(path)
            data["source"] = {"sha256": sha, "made_from": data.get("source", {})}
            if source.get("optimum") == "hook":
                fn = getattr(hooks, "prediction_optimum", None)
                if fn is None:
                    raise SP.SpecError(f"{self.key}.source.optimum: 'hook' needs prediction_optimum(key, names) in Modules/Predict_hooks.py")
                data = PM.with_optimum(data, fn(self.key, list(data["names"])))
        data["source"] = {**data["source"], "path": source.get("store") or source["path"]}
        return data

    def members_state(self, data):
        """``absent``, ``same``, ``extended`` (*data* has every member of the file, unchanged, and more) or ``different``: the file in the folder against *data*."""
        if not os.path.exists(self.members_path):
            return "absent"
        new, old = ({m["id"]: PS.values_digest(m["values"]) for m in d["members"]} for d in (data, PM.read(self.members_path)))
        if new == old:
            return "same"
        return "extended" if all(new.get(i) == v for i, v in old.items()) else "different"

    # ------------------------------------------------------------------------------------------ what exists
    def write_spec(self):
        os.makedirs(self.folder, exist_ok=True)
        record = {"key": self.key, "definition": self.spec, "model": {"name": self.run_settings["MODEL_NAME"], "digest": self.model}, "pyantigen": PM.engine_version()}
        tmp = os.path.join(self.folder, f"spec.json.{os.getpid()}.tmp")
        with open(tmp, "w") as fh:
            json.dump(record, fh, indent=1, allow_nan=False)
        os.replace(tmp, os.path.join(self.folder, "spec.json"))

    def need_members(self):
        if not os.path.exists(self.members_path):
            others = sorted(os.path.basename(p) for p in glob.glob(os.path.join(self.repo, "results", "predict", f"{self.key}_*")) if re.fullmatch(
                re.escape(self.key) + r"_[0-9a-f]{8}_[0-9a-f]{8}", os.path.basename(p)))
            raise SP.SpecError(f"{self.key}: no members.json in {self.rel(self.folder)}; run the stage 'members' first"
                               + (f". There are folders of another model or source: {', '.join(others)}" if others else ""))

    def grafts(self):
        """``[(definition, its Job, lines)]`` of the definitions that lend lines; each must have a band that is up to date."""
        out = []
        for g in self.spec.get("graft", []):
            job = Job(g["from"], self.registry, self.experiments, self.settings)
            state = job.band_state()
            if state != "ok":
                raise SP.SpecError(f"{self.key}.graft: the band of {g['from']} is {state}; make it first ({g['from']} band)")
            out.append((g, job))
        return out

    def needed(self):
        """``[(file, where it goes under results/)]`` of the definitions whose files the plot function reads: each where the other figure's own run would have left it. Their bands must be up to date,
        and a file of their figure no older than the band."""
        out = []
        for n in self.spec.get("needs", []):
            job = Job(n["from"], self.registry, self.experiments, self.settings)
            state = job.band_state()
            if state != "ok":
                raise SP.SpecError(f"{self.key}.needs: the band of {n['from']} is {state}; make it first ({n['from']} band)")
            for pattern in n["files"]:
                found = sorted(glob.glob(os.path.join(job.folder, pattern)))
                drawn = pattern.startswith("figure/")
                if not found:
                    raise SP.SpecError(f"{self.key}.needs: no {pattern} in {job.rel(job.folder)}" + (f"; draw that figure first ({n['from']} plot)" if drawn else ""))
                for path in found:
                    if drawn and os.path.getmtime(path) < os.path.getmtime(job.band_path):
                        raise SP.SpecError(f"{self.key}.needs: {job.rel(path)} is older than its band; draw that figure again ({n['from']} plot)")
                    out.append((path, os.path.join(job.run_settings["MODEL_NAME"], os.path.basename(path))))
        return out

    def band_state(self):
        """``absent``, ``ok``, ``partial``, or ``stale: <why>``."""
        if not os.path.exists(self.band_path):
            return "absent"
        if not os.path.exists(self.members_path):
            return "stale: there is no members.json"
        meta = PE.read_band_meta(self.band_path)
        want = self.spec.get("reduce") or PE.default_reduce(PM.read(self.members_path)["kind"])
        if meta.get("members") != PM.file_sha256(self.members_path):
            return "stale: members.json has changed since"
        if PE.parse_reduce(SP.reduce_text(want)) != meta.get("reduce"):
            return "stale: the definition reduces it in another way now"
        if [(g["from"], g["lines"]) for g in self.spec.get("graft", [])] != [(g["from"], g["lines"]) for g in meta.get("graft", [])]:
            return "stale: the definition grafts other lines now"
        for g in meta.get("graft", []):
            lender = Job(g["from"], self.registry, self.experiments, self.settings)
            if not os.path.exists(lender.band_path) or PM.file_sha256(lender.band_path) != g["sha256"]:
                return f"stale: the band of {g['from']} has changed since"
        return "ok" if meta.get("complete") else "partial"


# ---------------------------------------------------------------------------------------------- stages
def do_check(job, a):
    data = job.build()
    print(f"{job.key}: {job.spec.get('title') or job.spec['figure']}")
    print(f"  figure   {job.spec['figure']} on the model {job.run_settings['MODEL_NAME']} " + (f"({job.model[:8]})" if job.generated else "(not generated yet)"))
    print(f"  source   {job.spec['source']['kind']}: {len(data['members'])} members of kind {data['kind']} (the optimum and {len(data['members']) - 1}), {len(data['names'])} parameters")
    print(f"  band     {SP.reduce_text(job.spec.get('reduce') or PE.default_reduce(data['kind']))}" + ("" if "reduce" in job.spec else f" (the default of kind {data['kind']})"))
    for g in job.spec.get("graft", []):
        print(f"  graft    {g['lines']} from {g['from']}, whose band is {Job(g['from'], job.registry, job.experiments, job.settings).band_state()}")
    if not job.generated:
        print("  folder   named when the model is generated, by 'members'")
        return
    for n in job.spec.get("needs", []):
        print(f"  needs    {', '.join(n['files'])} of {n['from']}, whose band is {Job(n['from'], job.registry, job.experiments, job.settings).band_state()}")
    print(f"  folder   {job.rel(job.folder)}")
    print(f"  members.json is {dict(absent='not written yet', same='up to date', extended='a part of what the source gives now', different='NOT what the source gives now')[job.members_state(data)]}")


def do_members(job, a):
    data = job.build()
    state = job.members_state(data)
    if state == "different":
        if not a.replace:
            raise SP.SpecError(f"{job.key}: the source gives other members than {job.rel(job.members_path)} has, and the files in members/ are of those. --replace moves the folder aside and starts again")
        aside = f"{job.folder}.replaced_{datetime.datetime.now():%Y%m%d_%H%M%S}"
        os.rename(job.folder, aside)
        print(f"the old folder is now {job.rel(aside)}")
    job.write_spec()
    if state == "same":
        print(f"{job.rel(job.members_path)} is up to date ({len(data['members'])} members)")
        return
    PM.write(job.members_path, data)
    print(f"{len(data['members'])} members of kind {data['kind']} -> {job.rel(job.members_path)}" + (" (extended: the members it had are unchanged)" if state == "extended" else ""))


class WorkTree:
    """A folder for the private trees of one stage, removed at the end (the links in it, not what they point to)."""

    def __init__(self, job, where):
        self.job, self.where = job, where

    def __enter__(self):
        if self.where:
            os.makedirs(self.where, exist_ok=True)
        self.path = tempfile.mkdtemp(prefix=f"predict_{self.job.key}_", dir=self.where or None)
        return self.path

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)
        return False


def do_run(job, a):
    job.need_members()
    with WorkTree(job, a.work) as work:
        P.run_predict(job.args(predict_stage="run", predict_task=a.task, predict_ntasks=a.ntasks, predict_only=a.only, predict_allow=a.allow, predict_work=work), job.experiments, job.run_settings)


def do_band(job, a):
    job.need_members()
    lenders = job.grafts()                        # before the reduction, which is the slow part
    job.write_spec()
    P.run_predict(job.args(predict_stage="band", predict_allow=a.allow, predict_reduce=SP.reduce_text(job.spec.get("reduce"))), job.experiments, job.run_settings)
    if not lenders:
        return
    band, meta, record = PE.read_band(job.band_path), PE.read_band_meta(job.band_path), []
    for g, lender in lenders:
        before = len(band)
        band = PE.graft(band, PE.read_band(lender.band_path), g["lines"], member0=os.path.join(job.files_dir, "member_0.npz"))
        record.append({"from": g["from"], "lines": g["lines"], "sha256": PM.file_sha256(lender.band_path), "reduce": PE.read_band_meta(lender.band_path).get("reduce")})
        print(f"{len(band) - before} line(s) grafted from {g['from']}: {g['lines']}")
    PE.write_band(band, job.band_path, {**meta, "graft": record})


def _files(root):
    out = {}
    for folder, _dirs, names in os.walk(root):
        for n in names:
            p = os.path.join(folder, n)
            s = os.stat(p)
            out[os.path.relpath(p, root)] = (s.st_mtime_ns, s.st_size)
    return out


def do_plot(job, a):
    state, plot = job.band_state(), job.spec.get("plot", {})
    if state != "ok" and not (state == "partial" and "partial" in PS.parse_allow(a.allow)):
        raise SP.SpecError(f"{job.key}: the band is {state}" + ("; --allow partial draws it as it is" if state == "partial" else "; run the stage 'band' first"))
    edges, before, needed = plot.get("edges", []), {}, job.needed()
    with WorkTree(job, a.work) as work:
        options = job.args(predict_stage="plot", simulate=plot.get("figure", job.spec["figure"]), predict_note=plot.get("note", ""), predict_edges=edges if edges == "all" else ":".join(edges),
                           predict_work=work)
        root = []

        def ready(tree):
            root.append(tree)
            for src, name in needed:
                dst = os.path.join(tree, "results", name)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(src, dst)
            before.update(_files(os.path.join(tree, "results")))          # what was put there for the figure to read is not a product
        P.run_predict(options, job.experiments, job.run_settings, on_tree=ready)
        results = os.path.join(root[0], "results")
        made = sorted(p for p, s in _files(results).items() if before.get(p) != s)
        own = job.run_settings["MODEL_NAME"] + os.sep
        target = os.path.join(job.folder, "figure")
        for p in made:
            dst = os.path.join(target, p[len(own):] if p.startswith(own) else p)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(os.path.join(results, p), dst)
    job.write_spec()
    print(f"{len(made)} file(s) of the figure -> {job.rel(target)}")


def status_row(job):
    """``(members, simulated, band, figure)`` as text."""
    if not os.path.exists(job.members_path):
        return "-", "-", job.band_state(), "-"
    data, files = PM.read(job.members_path), PE.member_files(job.files_dir)
    want = {m["id"]: PS.values_digest(m["values"]) for m in data["members"]}
    good = other = bare = 0
    code = PS.code_digest()
    for i, path in files.items():
        s = PS.read(path)
        if s is None:
            bare += 1
        elif s["member"] != want.get(i) or s["figure"] != job.spec["figure"] or s["model"] != job.model:
            other += 1
        else:
            good += 1
            code = code if s["code"] == code else None
    simulated = f"{good} of {len(want)}" + (f", {bare} with no record of what they were made from" if bare else "") + (f", {other} not of this set" if other else "") + ("" if code else ", some with another version of Modules than now")
    band, figures = job.band_state(), sorted(glob.glob(os.path.join(job.folder, "figure", "*.*")), key=os.path.getmtime)
    figure = "-"
    if figures:
        figure = "older than the band" if os.path.exists(job.band_path) and os.path.getmtime(figures[-1]) < os.path.getmtime(job.band_path) else f"{len(figures)} file(s)"
    return f"{len(want)} ({data['kind']})", simulated, band, figure


def do_status(job, a):
    for name, text in zip(("members", "simulated", "band", "figure"), status_row(job)):
        print(f"  {name:10s} {text}")
    print(f"  {'folder':10s} {job.rel(job.folder)}" + ("" if os.path.isdir(job.folder) else " (not made yet)") if job.generated else f"  {'folder':10s} (the model is not generated yet)")


DO = {"check": do_check, "members": do_members, "run": do_run, "band": do_band, "plot": do_plot, "status": do_status}


def parser():
    p = argparse.ArgumentParser(prog="Model_predict.py", description="Prediction bands of the definitions in Modules/Prediction_registry.py (docs/PREDICTION.md). Without arguments: the definitions.")
    p.add_argument("key", nargs="?", help="a key of PREDICTION_REGISTRY, or 'all' (check and status)")
    p.add_argument("stage", nargs="?", choices=STAGES, help="members, run, band, plot in this order; check and status write nothing")
    p.add_argument("--task", type=int, default=0, help="run: this task's index (members I, I+N, ...)")
    p.add_argument("--ntasks", type=int, default=1, help="run: the number of tasks")
    p.add_argument("--only", default="", help="run: only these member ids, ':' separated (a trial)")
    p.add_argument("--allow", default="", help="run, band, plot: accept what would be refused, ':' separated: partial, unstamped, mixed (see --predict-allow in docs/PREDICTION.md)")
    p.add_argument("--replace", action="store_true", help="members: when the source gives other members than the folder has, move the folder aside and start again")
    p.add_argument("--work", help="run, plot: where the work tree is made (default $TMPDIR); it is removed afterwards")
    return p


def main(registry, experiments, settings, argv=None):
    """Run ``KEY STAGE`` of *argv* (``sys.argv`` by default)."""
    p = parser()
    a = p.parse_args(argv)
    if a.key is None:
        for key, spec in registry.items():
            print(f"{key:28s} {spec.get('title') or spec.get('figure')}")
        if not registry:
            print("PREDICTION_REGISTRY is empty")
        return
    if a.stage is None:
        p.error("a stage is needed: " + ", ".join(STAGES))
    if a.ntasks < 1 or not 0 <= a.task < a.ntasks:
        p.error(f"--task {a.task} of --ntasks {a.ntasks}: tasks are numbered from 0")
    if a.key == "all" and a.stage not in ("check", "status"):
        p.error("'all' is for check and status")
    failed = []
    for key in (registry if a.key == "all" else [a.key]):
        try:
            PS.parse_allow(a.allow)
            job = Job(key, registry, experiments, settings, generate=a.stage in GENERATE)
            if a.key == "all" and a.stage == "status":
                print(key)
            DO[a.stage](job, a)
        except (SP.SpecError, PM.MembersError) as exc:
            if a.key != "all":
                raise SystemExit(f"*** STOPPED: {exc}") from None
            print(f"  *** {exc}")
            failed.append(key)
    if failed:
        raise SystemExit(f"{len(failed)} definition(s) with a problem: {', '.join(failed)}")
