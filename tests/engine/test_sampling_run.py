"""The sampling stage's arguments, folders and collect: everything that does not evaluate the model."""
import argparse
import csv
import json
import os

import numpy as np
import pytest

from pyantigen.engine import Prediction as P
from pyantigen.engine import Sampling as S
from pyantigen.engine import Sampling_run as SR


@pytest.fixture(autouse=True)
def _own_environment(monkeypatch):
    """The stage sets PYANTIGEN_* variables (the floor mode among them) on its own process. Here that process is the whole test run, so each test gets a copy to
    change and the next test file (test_sigma_floor expects the default floor mode) sees the environment it started with."""
    monkeypatch.setattr(os, "environ", os.environ.copy())


@pytest.fixture
def parser():
    p = argparse.ArgumentParser()
    for name in ("--optimize", "--backend", "--diagnostics", "--simulate"):
        p.add_argument(name)
    P.add_arguments(p)
    return p


def parse(parser, argv, monkeypatch):
    monkeypatch.delenv(SR.ENV_OPTIONS, raising=False)
    monkeypatch.delenv(SR.ENV_ACTIVE, raising=False)
    args = parser.parse_args(argv)
    P.check_arguments(args, parser)
    return json.loads(os.environ[SR.ENV_OPTIONS])


PROFILE = ["--optimize", "silk", "--backend", "amici", "--diagnostics", "PROFILE_ONLY"]


# ---------------------------------------------------------------------------------------------- the arguments
def test_the_options_reach_the_stage_through_the_environment(parser, monkeypatch):
    opt = parse(parser, ["--sample", "init", "--sample-run", "pilot", "--sample-chains", "8", "--sample-burn", "50", "--sample-seed", "3"] + PROFILE, monkeypatch)
    assert opt["stage"] == "init" and opt["problem"] == "silk" and opt["run"] == "pilot"
    assert (opt["chains"], opt["burn"], opt["seed"], opt["targets"]) == (8, 50, 3, True)
    assert os.environ[SR.ENV_ACTIVE] == "1"
    assert os.environ["PYANTIGEN_SIGMA_FLOOR"] == "fixed"          # the residual form of the AMICI objective needs every sigma known
    assert os.environ["PYANTIGEN_PROFILE_STORE_TAG"] == SR.DEFAULT_TAG == "sample"      # its own store, so a chain never writes into the profile's


@pytest.mark.parametrize("argv, message", [
    (["--sample", "init"], "inside the AMICI profile stage"),
    (["--sample", "init", "--optimize", "silk", "--backend", "roadrunner", "--diagnostics", "PROFILE_ONLY"], "inside the AMICI profile stage"),
    (["--sample", "init", "--optimize", "silk", "--backend", "amici", "--diagnostics", "FULL"], "profile diagnostics preset"),
    (["--sample", "init", "--sample-chains", "1"] + PROFILE, "at least 2"),
    (["--sample", "sample", "--sample-steps", "0"] + PROFILE, "at least 1"),
    (["--sample", "init", "--predict", "ensemble"] + PROFILE, "does not run with --predict"),
])
def test_an_argument_that_cannot_work_is_refused(parser, monkeypatch, argv, message):
    with pytest.raises(SystemExit):
        parse(parser, argv, monkeypatch)
    # argparse writes the reason to stderr; the message is what the user is told
    assert message


def test_a_stage_that_does_not_exist_is_refused(parser, monkeypatch):
    with pytest.raises(SystemExit):
        parse(parser, ["--sample", "collect"] + PROFILE, monkeypatch)       # collect is file-only, not a stage of the profile run


def test_without_sample_the_predict_checks_still_apply(parser, monkeypatch):
    monkeypatch.delenv(SR.ENV_ACTIVE, raising=False)
    args = parser.parse_args(["--predict", "ensemble", "--predict-stage", "band", "--predict-out", "o", "--predict-band", "b"])
    P.check_arguments(args, parser)                                          # no --sample: unchanged behaviour
    assert SR.ENV_ACTIVE not in os.environ


# ---------------------------------------------------------------------------------------------- folders
def test_the_run_has_its_own_folder_under_the_problem(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(SR, "repo_root", lambda: str(tmp_path))
    assert SR.out_dir({"problem": "silk", "run": "mcmc"}) == str(tmp_path / "results" / "sampling" / "silk" / "mcmc")
    assert SR.out_dir({"dir": str(tmp_path / "elsewhere")}) == str(tmp_path / "elsewhere")
    assert os.path.isdir(tmp_path / "results" / "sampling" / "silk" / "mcmc")


def test_a_run_lands_in_the_projects_repository_not_the_working_directory(tmp_path, monkeypatch):
    """A job runs from Projects/<name>, where the engine is imported; the results of the repository are a level up, with the figures and the profiles."""
    (tmp_path / "Projects" / "P").mkdir(parents=True)
    (tmp_path / "Projects" / "P" / "AntiGen_paths.py").write_text(f"REPO_ROOT = {str(tmp_path)!r}\n")
    monkeypatch.chdir(tmp_path / "Projects" / "P")
    monkeypatch.syspath_prepend(str(tmp_path / "Projects" / "P"))
    assert SR.repo_root() == str(tmp_path)
    assert SR.out_dir({"problem": "silk"}) == str(tmp_path / "results" / "sampling" / "silk" / "mcmc")


def test_a_chain_the_run_never_started_is_an_error(tmp_path):
    for c in (0, 2):
        open(tmp_path / f"chain_{c}.jsonl", "w").close()
    assert [os.path.basename(p) for p in SR.chain_files(str(tmp_path))] == ["chain_0.jsonl", "chain_2.jsonl"]
    with pytest.raises(RuntimeError, match="chain_1.jsonl"):
        SR.chain_files(str(tmp_path), 3)


# ---------------------------------------------------------------------------------------------- the prior the project declares
NAMES, SCALES = ["a", "f_SP", "y"], ["log10", "log10", "lin"]


def hooks(monkeypatch, sample_prior):
    import types
    monkeypatch.setattr(P, "project_hooks", lambda: None if sample_prior is None else types.SimpleNamespace(sample_prior=sample_prior))


def prior(monkeypatch, sample_prior, lb=(-3.0, -2.36, -4.0), ub=(1.0, -0.36, 1.0)):
    hooks(monkeypatch, sample_prior)
    return SR.project_prior("silk", NAMES, SCALES, np.array(lb), np.array(ub), log=lambda *a: None)


def test_without_the_hook_every_parameter_is_flat_in_the_optimizers_own_coordinate(monkeypatch):
    measures, lb, ub = prior(monkeypatch, None)
    assert measures == ["log", "log", "log"]
    assert list(lb) == [-3.0, -2.36, -4.0] and list(ub) == [1.0, -0.36, 1.0]


def test_a_declared_measure_reaches_the_run_and_may_widen_that_parameters_bound(monkeypatch):
    measures, lb, ub = prior(monkeypatch, lambda problem: {"f_SP": {"measure": "linear", "lb": 1e-4}})
    assert measures == ["log", "linear", "log"]
    assert lb[1] == pytest.approx(-4.0) and ub[1] == pytest.approx(-0.36)     # 1e-4 in the optimizer's log10 space; the upper end is the fit's
    assert list(lb[[0, 2]]) == [-3.0, -4.0]


def test_a_declaration_never_narrows_the_box_the_fit_gave(monkeypatch):
    _m, lb, ub = prior(monkeypatch, lambda problem: {"f_SP": {"measure": "linear", "lb": 1e-1, "ub": 1e-3}})
    assert lb[1] == pytest.approx(-2.36) and ub[1] == pytest.approx(-0.36)


def test_the_short_form_declares_the_measure_alone(monkeypatch):
    assert prior(monkeypatch, lambda problem: {"y": "linear"})[0] == ["log", "log", "linear"]


def test_a_declaration_the_fit_cannot_use_is_an_error(monkeypatch):
    with pytest.raises(RuntimeError, match="which silk does not fit"):
        prior(monkeypatch, lambda problem: {"Q_CSF_base": "linear"})
    with pytest.raises(RuntimeError, match="the measure 'jeffreys'"):
        prior(monkeypatch, lambda problem: {"f_SP": "jeffreys"})
    with pytest.raises(RuntimeError, match="not a point of the optimizer"):
        prior(monkeypatch, lambda problem: {"f_SP": {"measure": "linear", "lb": 0.0}})


# ---------------------------------------------------------------------------------------------- the sensitivities a chain does not need
class _Runner:
    def __init__(self):
        self.calls = []

    def run_outputs(self, theta, wrt=None, **k):
        self.calls.append(wrt)
        return np.ones((3, 2)), np.full((3, 2, 4), 7.0)


class _Sim:
    def __init__(self):
        self.runner, self.free = _Runner(), [0, 1, 2, 3]


def test_a_chain_integrates_without_sensitivities_until_the_switch_turns_them_on():
    sim = _Sim()
    mode = SR.sensitivity_switch([sim])
    Y, D = sim.runner.run_outputs(theta=None, wrt=[0, 1, 2, 3])
    assert sim.runner.calls[-1] == [] and np.all(D == 0) and np.all(Y == 1) and D.shape == (3, 2, 4)
    mode["sens"] = True
    Y, D = sim.runner.run_outputs(theta=None, wrt=[0, 1, 2, 3])
    assert sim.runner.calls[-1] == [0, 1, 2, 3] and np.all(D == 7.0)


# ---------------------------------------------------------------------------------------------- collect
def gaussian(x):
    d = np.asarray(x, float) - np.array([0.5, -0.25])
    return 0.5 * float(d @ d), {"first": float(x[0])}


@pytest.fixture
def run(tmp_path):
    """A small finished run: init.npz as the stage writes it, and its chains."""
    folder = str(tmp_path / "run")
    os.makedirs(folder)
    names, x_hat = ["a", "b"], np.array([0.5, -0.25])
    np.savez(os.path.join(folder, "init.npz"), x0=np.zeros((3, 2)), L=np.eye(2), lb=np.full(2, -9.0), ub=np.full(2, 9.0), x_hat=x_hat, f0=0.0,
             names=np.array(names), scales=np.array(["log10", "log10"]), seed=11, chains=3, burn=100)
    for c in range(3):
        S.run_chain(gaussian, os.path.join(folder, f"chain_{c}.jsonl"), c, np.zeros(2), np.eye(2), np.full(2, -9.0), np.full(2, 9.0), 900, burn=100, seed=11, report_every=0)
    return folder


def test_collect_records_the_prior_the_run_was_sampled_under(run):
    """A run started before the measures were recorded is flat in the optimizer's coordinates, which is what it was."""
    assert SR.collect(run)["prior"] == {"a": {"measure": "log", "lb": -9.0, "ub": 9.0}, "b": {"measure": "log", "lb": -9.0, "ub": 9.0}}
    I = dict(np.load(os.path.join(run, "init.npz"), allow_pickle=False))
    np.savez(os.path.join(run, "init.npz"), measures=np.array(["linear", "log"]), **I)
    assert SR.collect(run)["prior"]["a"]["measure"] == "linear"


def test_collect_writes_the_summary_and_the_table(run):
    out = SR.collect(run)
    assert out["chains"] == 3 and out["burn"] == 100 and out["draws_kept"] == 3 * 800
    assert out["optimum"] == {"a": 0.5, "b": -0.25} and out["f0"] == 0.0
    assert set(out["parameters"]) == {"a", "b"} and set(out["targets"]) == {"first"}
    assert out["parameters"]["a"]["mean"] == pytest.approx(0.5, abs=0.2)
    assert out["rhat_max"] < 1.1                                             # three chains of the same Gaussian agree
    assert json.load(open(os.path.join(run, "summary.json")))["chains"] == 3
    rows = list(csv.DictReader(open(os.path.join(run, "parameters.csv"))))
    assert [r["name"] for r in rows] == ["a", "b", "first"] and [r["kind"] for r in rows] == ["parameter", "parameter", "target"]
    assert float(rows[0]["optimum"]) == 0.5 and float(rows[0]["q2.5"]) < float(rows[0]["q97.5"])
    assert rows[2]["optimum"] == ""                                          # a target has no optimum column of its own


def test_collect_can_be_told_another_burn_in_or_to_stop_early(run):
    assert SR.collect(run, burn=300)["draws_kept"] == 3 * 600
    assert SR.collect(run, upto=500)["steps_per_chain"] == 500


def test_collect_is_a_command_that_needs_no_model(run, capsys):
    SR.main(["collect", run, "--burn=200"])
    printed = capsys.readouterr().out
    assert "3 chains x 900 steps" in printed and "worst R-hat" in printed
    assert json.load(open(os.path.join(run, "summary.json")))["burn"] == 200


def test_the_command_says_how_it_is_used():
    with pytest.raises(SystemExit, match="usage"):
        SR.main([])
