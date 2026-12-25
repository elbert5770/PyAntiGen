"""What a member file was made from (``Prediction_stamp``), the reducers and the graft (``Prediction_ensemble``), and the band stage's refusals. No model is simulated here."""
import argparse
import os

import numpy as np
import pytest

from pyantigen.engine import Prediction as P
from pyantigen.engine import Prediction_ensemble as PE
from pyantigen.engine import Prediction_members as PM
from pyantigen.engine import Prediction_stamp as PS

T = np.linspace(0.0, 10.0, 41)


def data(n, kind="profile"):
    return PM.make(kind, ["k"], ["lin"], [PM.member(i, {"k": 1.0 + i}) for i in range(n)])


def save(folder, i, y=None, stamp=None, **change):
    """``member_<i>.npz`` with one line; *stamp* False leaves it out, *change* replaces fields of it."""
    arrays = {"M0.0:t": T, "M0.0:y": np.full(len(T), float(i)) if y is None else y, "M0.0:label": np.array("line")}
    if stamp is not False:
        arrays[PS.KEY] = PS.array({**PS.make({"k": 1.0 + i}, "Fig", "m1", "c1", kind="profile", n_members=4), **change})
    np.savez_compressed(os.path.join(folder, f"member_{i}.npz"), **arrays)


def folder(tmp_path, n=4, **kw):
    for i in range(n):
        save(tmp_path, i, **kw)
    return PE.member_files(str(tmp_path))


# ---------------------------------------------------------------------------------------------- digests
def test_a_comment_does_not_change_the_model_and_a_number_does():
    a = "k = 1 # per hour\n// note\nR: A -> B; k*A\n/* old\n k = 3 */"
    assert PS.model_digest(a) == PS.model_digest("k = 1 # per h, AB38 = AB40\n\nR: A -> B; k*A   \n")
    assert PS.model_digest(a) != PS.model_digest(a.replace("k = 1", "k = 2"))


def test_a_half_written_model_file_is_read_again():
    def reads(*values):
        it = iter(values)
        return lambda: next(it)
    assert PS.settled(reads("torn", "m", "m"), pause=0) == "m"
    assert PS.settled(reads("torn", "m"), "m", pause=0) == "m"
    assert PS.settled(reads("m"), "m", pause=0) == "m"                       # one read when nothing is amiss
    assert PS.settled(reads("new", "new"), "m", pause=0) == "new"            # changed for good


def test_the_code_digest_follows_the_packages_python_files(tmp_path, monkeypatch):
    pkg = tmp_path / "Modules_for_digest"
    (pkg / "utils").mkdir(parents=True)
    (pkg / "utils" / "a.py").write_text("x = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    one = PS.code_digest("Modules_for_digest")
    (pkg / "notes.txt").write_text("not code")
    assert PS.code_digest("Modules_for_digest") == one
    (pkg / "utils" / "a.py").write_text("x = 2\n")
    assert PS.code_digest("Modules_for_digest") != one
    assert PS.code_digest("Modules_not_there") == "none"
    two = PS.code_digest("Modules_for_digest")
    (tmp_path / "Modules_for_digest" / "Prediction_registry.py").write_text("PREDICTION_REGISTRY = {}\n")       # another footnote is not another simulation
    assert PS.code_digest("Modules_for_digest") == two


# ---------------------------------------------------------------------------------------------- run: which files are reused
def test_a_file_is_reused_only_when_it_is_what_the_run_would_write(tmp_path):
    save(tmp_path, 1)
    f = str(tmp_path / "member_1.npz")
    want = PS.make({"k": 2.0}, "Fig", "m1", "c1")
    assert PS.reusable(f, want)
    for change, word, allow in ((dict(member="x"), "parameter vector", ()), (dict(figure="Other"), "figure", ()), (dict(figure="Other"), "figure", ("mixed", "unstamped")),
                                (dict(model="m2"), "model", ()), (dict(code="c2"), "Modules", ())):
        with pytest.raises(PM.MembersError, match=word):
            PS.reusable(f, {**want, **change}, allow)
    assert PS.reusable(f, {**want, "model": "m2", "code": "c2"}, ("mixed",))
    save(tmp_path, 2, stamp=False)
    with pytest.raises(PM.MembersError, match="no stamp"):
        PS.reusable(str(tmp_path / "member_2.npz"), want)
    assert PS.reusable(str(tmp_path / "member_2.npz"), want, ("unstamped",))


# ---------------------------------------------------------------------------------------------- band: is the folder one set
def test_a_complete_set_passes_and_says_what_it_is(tmp_path):
    said = PS.check(folder(tmp_path), data(4))
    assert said == {"figure": "Fig", "model": "m1", "code": "c1", "complete": True, "kind": "profile"}


def test_a_missing_optimum_is_never_accepted(tmp_path):
    files = folder(tmp_path)
    del files[0]
    for d in (None, data(4)):
        with pytest.raises(PM.MembersError, match="member 0"):
            PS.check(files, d, PS.ALLOW)
    with pytest.raises(ValueError, match="member 0"):
        PE.build_band(list(files.values()))


def test_a_missing_member_is_an_error_with_the_members_file_and_a_warning_without(tmp_path):
    files, said = folder(tmp_path, 3), []
    with pytest.raises(PM.MembersError, match="1 of 4 members have no file: 3"):
        PS.check(files, data(4))
    assert PS.check(files, data(4), {"partial"})["complete"] is False
    assert PS.check(files, log=said.append)["complete"] is False and "3 of 4" in said[0]


def test_files_of_other_members_values_figures_models_or_code_are_refused(tmp_path):
    files = folder(tmp_path)
    with pytest.raises(PM.MembersError, match="not in the members file: 3"):
        PS.check(files, data(3), PS.ALLOW)
    save(tmp_path, 2, member="other")
    with pytest.raises(PM.MembersError, match="other parameter values.*2"):
        PS.check(files, data(4), PS.ALLOW)
    save(tmp_path, 2, figure="Other")
    with pytest.raises(PM.MembersError, match="figure"):
        PS.check(files, data(4), PS.ALLOW)
    for field in ("model", "code"):                                        # the project was edited while the array ran
        save(tmp_path, 2, **{field: "edited"})
        with pytest.raises(PM.MembersError, match="more than one.*members 2"):
            PS.check(files, data(4))
        assert PS.check(files, data(4), {"mixed"})[field] == sorted(["edited", "m1" if field == "model" else "c1"])


def test_files_from_before_the_stamp(tmp_path):
    files, said = folder(tmp_path, stamp=False), []
    assert PS.check(files, log=said.append)["kind"] is None and "no stamp" in said[0]            # as before, with a warning
    with pytest.raises(PM.MembersError, match="unstamped"):
        PS.check(files, data(4))
    assert PS.check(files, data(4), {"unstamped"}, log=said.append)["complete"] is True
    save(tmp_path, 3)
    with pytest.raises(PM.MembersError, match="not from one run"):
        PS.check(files)


def test_the_allow_option_takes_only_its_words():
    assert PS.parse_allow("partial:mixed") == {"partial", "mixed"} and PS.parse_allow("") == set()
    with pytest.raises(PM.MembersError, match="everything"):
        PS.parse_allow("everything")


# ---------------------------------------------------------------------------------------------- reducers
def test_reducers_are_parsed_and_bad_ones_refused():
    assert PE.parse_reduce("minmax") == {"method": "minmax"}
    assert PE.parse_reduce("percentile") == {"method": "percentile", "q": [0.025, 0.975]}
    assert PE.parse_reduce("percentile:0.05:0.95")["q"] == [0.05, 0.95]
    for bad in ("", "median", "percentile:0.9", "percentile:0.9:0.1", "percentile:0:1", "percentile:a:b", "minmax:1"):
        with pytest.raises(ValueError):
            PE.parse_reduce(bad)
    assert PE.default_reduce("cut")["method"] == PE.default_reduce("chain")["method"] == "percentile"
    assert PE.default_reduce("profile") == PE.default_reduce(None) == {"method": "minmax"}


def test_a_percentile_band_is_numpys_quantile_of_the_draws_without_the_optimum(tmp_path):
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(60, len(T))).cumsum(axis=1)
    Y[0] = 1e3                                                              # far outside: it would show if it were used
    for i, y in enumerate(Y):
        save(tmp_path, i, y, stamp=False)
    files = list(PE.member_files(str(tmp_path)).values())
    b = PE.build_band(files, reduce=PE.parse_reduce("percentile"))["M0.0"]
    lo, hi = np.quantile(Y[1:], [0.025, 0.975], axis=0)
    assert np.array_equal(b["lo"], lo) and np.array_equal(b["hi"], hi) and np.array_equal(b["opt"], Y[0])
    assert b["n"] == 59 and b["outside"] == 1.0 and b["growth"][-1] == (59, pytest.approx(np.mean(hi - lo)))
    m = PE.build_band(files)["M0.0"]
    assert m["n"] == 60 and m["outside"] == 0.0 and np.array_equal(m["hi"], Y.max(axis=0))
    with pytest.raises(ValueError, match="two draws"):
        PE.build_band(files[:2] if PE.member_id(files[0]) == 0 else sorted(files, key=PE.member_id)[:2], reduce=PE.parse_reduce("percentile"))


def test_many_lines_are_reduced_in_passes_with_the_same_result(tmp_path, monkeypatch):
    for i in range(3):
        np.savez(tmp_path / f"member_{i}.npz", **{f"M0.{k}:{n}": v for k in range(7) for n, v in (("t", T), ("y", T * (k + i)))})
    files = list(PE.member_files(str(tmp_path)).values())
    one = PE.build_band(files)
    monkeypatch.setattr(PE, "KEYS_AT_ONCE", 2)
    many = PE.build_band(files)
    assert list(one) == list(many) == [f"M0.{k}" for k in range(7)]
    assert all(np.array_equal(one[k]["hi"], many[k]["hi"]) and one[k]["growth"] == many[k]["growth"] for k in one)


def test_annotations_are_reduced_the_same_way(tmp_path):
    xs = np.concatenate([[100.0], np.arange(40.0)])
    for i, x in enumerate(xs):
        np.savez(tmp_path / f"member_{i}.npz", **{"M0.a0:x": np.array([x]), "M0.a0:label": np.array("n")})
    files = list(PE.member_files(str(tmp_path)).values())
    p = PE.annotation_ranges(files, PE.parse_reduce("percentile"))["M0.a0"]
    assert p["x0"] == 100.0 and p["n"] == 40 and [p["lo"], p["hi"]] == list(np.quantile(xs[1:], [0.025, 0.975]))
    assert PE.annotation_ranges(files)["M0.a0"]["hi"] == 100.0


# ---------------------------------------------------------------------------------------------- the band file, the footnote, the stage
def test_the_band_file_says_how_it_was_made_and_still_reads_as_lines(tmp_path):
    band = {"M0.0": {"t": T, "lo": T, "hi": T + 1, "opt": T}}
    f = str(tmp_path / "b.npz")
    PE.write_band(band, f, {"reduce": {"method": "minmax"}, "n": 4})
    assert list(PE.read_band(f)) == ["M0.0"] and PE.read_band_meta(f) == {"pyantigen_band": 1, "reduce": {"method": "minmax"}, "n": 4}
    PE.write_band(band, f)
    assert PE.read_band_meta(f) == {}


def test_the_default_footnote_does_not_call_a_percentile_band_a_profiles():
    meta = {"reduce": {"method": "percentile", "q": [0.025, 0.975]}, "kind": "cut", "n": 192}
    assert "2.5 to 97.5% range over 192 posterior draws" in P.plot_note("", meta) and "profile" not in P.plot_note("", meta)
    assert P.plot_note("", {"reduce": {"method": "minmax"}, "kind": "profile", "n": 9}) == P.DEFAULT_PLOT_NOTE == P.plot_note("", {})
    assert P.plot_note("none", meta) is None and P.plot_note("mine", meta) == "mine"


def stage(tmp_path, *argv):
    parser = P.add_arguments(argparse.ArgumentParser())
    parser.add_argument("--optimize")
    args = parser.parse_args(["--predict", "ensemble", "--predict-stage", "band", "--predict-out", str(tmp_path / "m"), "--predict-band", str(tmp_path / "b.npz"), *argv])
    P.check_arguments(args, parser)
    P.run_predict(args, {}, {})


def test_the_band_stage_reduces_draws_by_percentile_unless_told_and_reports_an_optimum_outside(tmp_path, capsys):
    (tmp_path / "m").mkdir()
    for i in range(4):
        save(tmp_path / "m", i, y=np.sin(T) + (5.0 if i == 0 else 0.1 * i), kind="chain")
    PM.write(str(tmp_path / "members.json"), data(4, "chain"))
    stage(tmp_path, "--predict-members", str(tmp_path / "members.json"))
    said = capsys.readouterr().out
    assert "2.5 to 97.5 % of 3 draws" in said and "leaves its band on 1 of 1" in said and "too few" in said
    meta = PE.read_band_meta(str(tmp_path / "b.npz"))
    assert meta["kind"] == "chain" and meta["n"] == 3 and meta["reduce"]["q"] == [0.025, 0.975] and meta["figure"] == "Fig" and meta["complete"] is True and len(meta["members"]) == 64
    stage(tmp_path, "--predict-reduce", "minmax")
    assert "grow with the number of draws" in capsys.readouterr().out
    os.remove(tmp_path / "m" / "member_2.npz")
    with pytest.raises(SystemExit, match="1 of 4 members have no file"):
        stage(tmp_path, "--predict-members", str(tmp_path / "members.json"))
    for bad in (("--predict-reduce", "median"), ("--predict-allow", "all")):
        with pytest.raises(SystemExit) as e:
            stage(tmp_path, *bad)
        assert e.value.code == 2


# ---------------------------------------------------------------------------------------------- graft
def test_lines_are_grafted_under_their_new_keys_and_a_mismatch_is_refused(tmp_path):
    line = lambda c: {"t": T, "lo": c * T, "hi": c * T + 1, "opt": c * T}
    target, source = {"M0.0": line(1)}, {"S10.0": line(2), "S10.1": line(3), "S1.0": line(9), "S10.f0": line(4), "S10.a0": line(9)}
    out = PE.graft(target, source, {"S10.": "M6."})
    # a stacked area's upper boundary (f<k>) is grafted with the lines; an annotation (a<k>) has no band and a line of another axes is not touched
    assert sorted(out) == ["M0.0", "M6.0", "M6.1", "M6.f0"] and np.array_equal(out["M6.1"]["hi"], source["S10.1"]["hi"]) and sorted(target) == ["M0.0"]
    assert np.array_equal(out["M6.f0"]["hi"], source["S10.f0"]["hi"])
    with pytest.raises(ValueError, match="no lines"):
        PE.graft(target, source, {"S11.": "M6."})
    with pytest.raises(ValueError, match="already has"):
        PE.graft(target, source, {"S10.": "M0."})
    np.savez(tmp_path / "member_0.npz", **{"M6.0:t": T, "M6.0:y": 2 * T})
    assert "M6.0" in PE.graft(target, source, {"S10.": "M6."}, member0=str(tmp_path / "member_0.npz"))
    np.savez(tmp_path / "member_0.npz", **{"M6.0:t": T, "M6.0:y": 2.1 * T})
    with pytest.raises(ValueError, match="S10.0"):
        PE.graft(target, source, {"S10.": "M6."}, member0=str(tmp_path / "member_0.npz"))
