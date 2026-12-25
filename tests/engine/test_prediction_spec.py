"""The definition of a prediction (``Prediction_spec``) and what ``Model_predict.py`` does with one that needs no model (``Prediction_command``)."""
import copy
import json
import os

import numpy as np
import pytest

from pyantigen.engine import Prediction_command as PC
from pyantigen.engine import Prediction_ensemble as PE
from pyantigen.engine import Prediction_members as PM
from pyantigen.engine import Prediction_spec as SP
from pyantigen.engine import Prediction_stamp as PS

FIGURES = {"Fig": {}, "Fig_pub": {}}
FULL = {"pyantigen_prediction": 1, "figure": "Fig", "source": {"kind": "file", "path": "data/m.json", "sha256": "a" * 64, "optimum": "hook"}, "title": "t", "description": "d",
        "reduce": {"method": "percentile", "q": [0.05, 0.95]}, "graft": [{"from": "other", "lines": {"S10.": "M6."}}],
        "needs": [{"from": "other", "files": ["figure/p.csv"]}], "plot": {"figure": "Fig_pub", "note": "none", "edges": ["M0"]}}


def test_a_full_and_a_minimal_definition_are_valid():
    SP.validate("a-1.b_c", FULL, FIGURES, {"other": {}})
    for source in ({"kind": "profile", "store": "results/x/amici", "level": 1.5}, {"kind": "hook", "options": {"n": 3}}, {"kind": "hook"}):
        SP.validate("k", {"pyantigen_prediction": 1, "figure": "Fig", "source": source}, FIGURES)


@pytest.mark.parametrize("path, value, message", [
    (["pyantigen_prediction"], 2, "format 2"), (["figure"], "Nope", "k.figure.*Nope"), (["figures"], "Fig", "unknown figures"), (["title"], 3, "k.title"),
    (["source", "kind"], "chains", "k.source.kind"), (["source", "store"], "x", "k.source.*unknown store"), (["source", "path"], "/abs/m.json", "inside the project"),
    (["source", "path"], "../m.json", "inside the project"), (["source", "path"], "", "a path is needed"), (["source", "sha256"], "abc", "64 hex"), (["source", "optimum"], "registry", "optimum"),
    (["reduce"], "minmax", "k.reduce.method"), (["reduce", "method"], "median", "k.reduce.method"), (["reduce", "q"], [0.9, 0.1], "k.reduce.q"), (["reduce", "q"], [0.5], "k.reduce.q"),
    (["reduce", "q"], "ab", "k.reduce.q"), (["reduce"], {"method": "minmax", "q": [0.1, 0.9]}, "unknown q"), (["graft"], {}, "k.graft"), (["graft", 0, "from"], "k", "another definition"),
    (["graft", 0, "from"], "gone", "another definition"), (["graft", 0, "lines"], {"S10": "M6"}, "lines"), (["needs"], {}, "k.needs"), (["needs", 0, "from"], "gone", "another definition"), (["needs", 0, "files"], [], "files"), (["needs", 0, "files"], ["../p.csv"], "inside the project"),
    (["plot", "colour"], "red", "unknown colour"), (["plot", "figure"], "Nope", "k.plot.figure"),
    (["plot", "edges"], "M0", "edges"), (["plot", "note"], None, "note"), (["source"], {"kind": "hook", "options": {"x": float("nan")}}, "JSON"),
    (["source"], {"kind": "profile"}, "store missing"), (["source"], {"kind": "profile", "store": "s", "level": 0}, "level"),
])
def test_a_mistake_is_named_with_its_key_and_field(path, value, message):
    spec = copy.deepcopy(FULL)
    d = spec
    for p in path[:-1]:
        d = d[p]
    d[path[-1]] = value
    with pytest.raises(SP.SpecError, match=message):
        SP.validate("k", spec, FIGURES, {"other": {}, "k": {}})


def test_a_key_is_a_folder_name():
    for key in ("a/b", "", "..", "a b"):
        with pytest.raises(SP.SpecError):
            SP.validate(key, FULL, FIGURES, {"other": {}})


def test_only_what_is_simulated_names_the_folder():
    name = SP.folder_name("k", FULL, "0123456789abcdef")
    assert name.startswith("k_01234567_") and len(name) == len("k_") + 17
    for change in ({"reduce": {"method": "minmax"}}, {"graft": []}, {"needs": []}, {"plot": {}}, {"title": "other"}):
        assert SP.folder_name("k", {**FULL, **change}, "0123456789abcdef") == name
    for change in ({"figure": "Fig_pub"}, {"source": {**FULL["source"], "optimum": "file"}}):
        assert SP.folder_name("k", {**FULL, **change}, "0123456789abcdef") != name
    assert SP.folder_name("k", FULL, "1" * 16) != name


def test_a_reducer_is_handed_on_without_rounding():
    q = [0.1 / 3, 1 - 0.1 / 3]
    assert PE.parse_reduce(SP.reduce_text({"method": "percentile", "q": q}))["q"] == q
    assert SP.reduce_text(None) == "" and PE.parse_reduce(SP.reduce_text({"method": "percentile"})) == PE.PERCENTILE


# ---------------------------------------------------------------------------------------------- the command, with member files written by hand
T = np.linspace(0.0, 10.0, 41)


class Project:
    """A project with one model file and a figure nothing simulates: ``simulate`` writes the member files a run would."""

    def __init__(self, root):
        self.root = root
        (root / "antimony_models" / "Mod").mkdir(parents=True)
        (root / "data").mkdir()
        self.model = root / "antimony_models" / "Mod" / "Mod_manual.txt"
        self.model.write_text("k = 1\n")
        (root / "antimony_models" / "Mod" / "Mod_reactions.txt").write_text("R: A -> B; k*A\n")
        self.registry = {"own": self.spec("own"), "lender": self.spec("lender")}
        for name in self.registry:
            self.draws(name, 5)

    def spec(self, name, **more):
        return {"pyantigen_prediction": 1, "figure": "Fig", "source": {"kind": "file", "path": f"data/{name}.json"}, **more}

    def draws(self, name, n, shift=0.0):
        members = [PM.member(i, {"k": 1.0 + i + (shift if i else 0.0)}) for i in range(n)]
        PM.write(str(self.root / "data" / f"{name}.json"), PM.make("chain", ["k"], ["lin"], members))

    def settings(self, figure, generate):
        return {"MODEL_NAME": "Mod", "REPO_ROOT": str(self.root)}

    def __call__(self, *argv):
        PC.main(self.registry, FIGURES, self.settings, list(argv))

    def job(self, key):
        return PC.Job(key, self.registry, FIGURES, self.settings)

    def simulate(self, key, only=None, line="M0.0"):
        job = self.job(key)
        os.makedirs(job.files_dir, exist_ok=True)
        data = PM.read(job.members_path)
        for m in data["members"]:
            if only is None or m["id"] in only:
                stamp = PS.make(m["values"], "Fig", job.model, PS.code_digest(), kind="chain", n_members=len(data["members"]))
                np.savez(os.path.join(job.files_dir, f"member_{m['id']}.npz"), **{f"{line}:t": T, f"{line}:y": m["values"]["k"] * T, f"{line}:label": np.array("x"), PS.KEY: PS.array(stamp)})


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(PS.time, "sleep", lambda s: None)
    return Project(tmp_path)


def test_check_and_status_write_nothing(project, capsys):
    before = sorted(project.root.rglob("*"))
    project("own", "check")
    said = capsys.readouterr().out
    assert "5 members of kind chain" in said and "percentile:0.025:0.975 (the default of kind chain)" in said and "not written yet" in said
    project("all", "status")
    project()
    assert "lender" in capsys.readouterr().out
    assert set(project.root.rglob("*")) == set(before)


def test_the_folder_is_not_named_before_the_model_is_generated(project, capsys):
    os.remove(project.root / "antimony_models" / "Mod" / "Mod_reactions.txt")
    project("own", "check")
    project("own", "status")
    said = capsys.readouterr().out
    assert said.count("not generated yet") == 2 and "results" not in said


def test_files_without_a_stamp_are_counted_as_such(project, capsys):
    project("own", "members")
    job = project.job("own")
    os.makedirs(job.files_dir)
    np.savez(os.path.join(job.files_dir, "member_0.npz"), **{"M0.0:t": T, "M0.0:y": T})
    project("own", "status")
    assert "0 of 5, 1 with no record" in capsys.readouterr().out


def test_members_are_written_kept_extended_and_only_replaced_when_told(project, capsys):
    with pytest.raises(SystemExit, match="run the stage 'members' first"):
        project("own", "band")
    project("own", "members")
    job = project.job("own")
    record = json.load(open(os.path.join(job.folder, "spec.json")))
    assert record["definition"] == project.registry["own"] and record["model"]["name"] == "Mod"
    assert PM.read(job.members_path)["source"]["path"] == "data/own.json" and len(PM.read(job.members_path)["source"]["sha256"]) == 64
    project("own", "members")
    project.draws("own", 7)
    project("own", "members")
    said = capsys.readouterr().out
    assert "up to date" in said and "extended" in said and len(PM.read(job.members_path)["members"]) == 7
    project.draws("own", 7, shift=0.5)
    with pytest.raises(SystemExit, match="--replace"):
        project("own", "members")
    assert len(os.listdir(project.root / "results" / "predict")) == 1
    project("own", "members", "--replace")
    folders = sorted(os.listdir(project.root / "results" / "predict"))
    assert len(folders) == 2 and ".replaced_" in folders[1] and PM.read(job.members_path)["members"][1]["values"]["k"] == 2.5


def test_the_band_follows_the_definition_and_says_when_it_does_not(project, capsys):
    project("own", "members")
    project.simulate("own", only=(0, 1, 2))
    with pytest.raises(SystemExit, match="2 of 5 members have no file"):
        project("own", "band")
    project("own", "band", "--allow", "partial")
    assert project.job("own").band_state() == "partial"
    with pytest.raises(SystemExit, match="the band is partial.*--allow partial"):
        project("own", "plot")
    project.simulate("own")
    project("own", "band")
    job = project.job("own")
    assert job.band_state() == "ok" and PE.read_band_meta(job.band_path)["n"] == 4
    project.registry["own"]["plot"] = {"note": "none"}                          # drawing is not part of the band
    assert project.job("own").folder == job.folder and project.job("own").band_state() == "ok"
    project.registry["own"]["reduce"] = {"method": "minmax"}                    # the same simulations, reduced again
    assert "another way" in project.job("own").band_state() and project.job("own").folder == job.folder
    with pytest.raises(SystemExit, match="stale"):
        project("own", "plot")
    project("own", "band")
    assert np.allclose(PE.read_band(job.band_path)["M0.0"]["hi"], 5.0 * T)
    capsys.readouterr()
    project("own", "status")
    assert "5 of 5" in capsys.readouterr().out
    project.model.write_text("k = 2\n")                                         # another model is another folder
    assert project.job("own").folder != job.folder
    with pytest.raises(SystemExit, match=f"another model or source: {os.path.basename(job.folder)}"):
        project("own", "band")


def test_lines_are_grafted_from_a_definition_whose_band_is_up_to_date(project):
    project.registry["own"]["graft"] = [{"from": "lender", "lines": {"S10.": "M6."}}]
    for key, line in (("own", "M0.0"), ("lender", "S10.0")):
        project(key, "members")
        project.simulate(key, line=line)
    with pytest.raises(SystemExit, match="band of lender is absent"):
        project("own", "band")
    project("lender", "band")
    project("own", "band")
    job = project.job("own")
    band, meta = PE.read_band(job.band_path), PE.read_band_meta(job.band_path)
    assert sorted(band) == ["M0.0", "M6.0"] and meta["graft"][0]["from"] == "lender" and meta["complete"] and job.band_state() == "ok"
    project.registry["lender"]["reduce"] = {"method": "minmax"}
    project("lender", "band")
    assert job.band_state() == "stale: the band of lender has changed since"


def test_files_another_figure_wrote_are_taken_only_when_they_are_up_to_date(project):
    project.registry["own"]["needs"] = [{"from": "lender", "files": ["figure/p.csv", "*_Band.csv"]}]
    project("lender", "members")
    project.simulate("lender")
    with pytest.raises(PC.SP.SpecError, match="band of lender is absent"):
        project.job("own").needed()
    project("lender", "band")
    folder = project.job("lender").folder
    with pytest.raises(PC.SP.SpecError, match="no figure/p.csv.*lender plot"):
        project.job("own").needed()
    os.makedirs(os.path.join(folder, "figure"))
    for name in ("figure/p.csv", "x_Band.csv"):
        open(os.path.join(folder, name), "w").close()
    assert project.job("own").needed() == [(os.path.join(folder, "figure/p.csv"), os.path.join("Mod", "p.csv")), (os.path.join(folder, "x_Band.csv"), os.path.join("Mod", "x_Band.csv"))]
    os.utime(os.path.join(folder, "figure", "p.csv"), (1, 1))
    with pytest.raises(PC.SP.SpecError, match="older than its band"):
        project.job("own").needed()


def test_the_plot_gets_the_needed_files_and_gives_back_only_its_own(project, monkeypatch):
    project.registry["own"]["needs"] = [{"from": "lender", "files": ["x_Band.csv"]}]
    for key in ("lender", "own"):
        project(key, "members")
        project.simulate(key)
        project(key, "band")
    with open(os.path.join(project.job("lender").folder, "x_Band.csv"), "w") as fh:
        fh.write("points")
    trees = []

    def drawing(options, experiments, run_settings, on_tree=None):
        root = PC.P.private_tree(run_settings["REPO_ROOT"], "own/plot", options.predict_work)
        on_tree(root)
        here = os.path.join(root, "results", "Mod")
        assert open(os.path.join(here, "x_Band.csv")).read() == "points"
        open(os.path.join(here, "Fig.png"), "w").close()
        trees.append(root)
    monkeypatch.setattr(PC.P, "run_predict", drawing)
    project("own", "plot")
    assert os.listdir(os.path.join(project.job("own").folder, "figure")) == ["Fig.png"] and not os.path.exists(trees[0])


def test_a_source_file_is_held_to_its_hash_and_can_get_this_fits_optimum(project, monkeypatch):
    path = str(project.root / "data" / "own.json")
    project.registry["own"]["source"]["sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="not the file the definition was written for"):
        project("own", "members")
    project.registry["own"]["source"].update(sha256=PM.file_sha256(path), optimum="hook")
    with pytest.raises(SystemExit, match="prediction_optimum"):
        project("own", "members")
    hooks = type("Hooks", (), {"prediction_optimum": staticmethod(lambda key, names: {n: 1.25 for n in names}),
                               "prediction_members": staticmethod(lambda key, options: PM.make("cut", ["k"], None, [PM.member(i, {"k": 1.0 + i}) for i in range(options["n"])]))})
    monkeypatch.setattr(PC.P, "project_hooks", lambda: hooks)
    project("own", "members")
    members = PM.read(project.job("own").members_path)["members"]
    assert members[0]["values"] == {"k": 1.25} and members[0]["origin"]["replaces"] == {"k": 1.0} and members[1]["values"] == {"k": 2.0}
    project.registry["own"]["source"] = {"kind": "hook", "options": {"n": 3}}
    project("own", "members")
    assert PM.read(project.job("own").members_path)["kind"] == "cut"


def test_a_missing_source_or_key_and_bad_options_stop_with_a_message(project, capsys):
    os.remove(project.root / "data" / "own.json")
    with pytest.raises(SystemExit, match="no file"):
        project("own", "check")
    with pytest.raises(SystemExit, match="1 definition.*own"):
        project("all", "check")
    assert "lender" in capsys.readouterr().out                                  # the others are still reported
    with pytest.raises(SystemExit, match="not in PREDICTION_REGISTRY"):
        project("typo", "status")
    for bad in (("own",), ("all", "run"), ("own", "run", "--task", "2", "--ntasks", "2"), ("own", "paint")):
        with pytest.raises(SystemExit) as e:
            project(*bad)
        assert e.value.code == 2
