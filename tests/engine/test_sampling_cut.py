"""A cut: the draws of an upstream run, the parameters a draw holds, and a draw's refit and chain against a model whose answer is known."""
import json
import os
import types

import numpy as np
import pytest

from pyantigen.engine import Prediction as P
from pyantigen.engine import Sampling as S
from pyantigen.engine import Sampling_cut as C
from pyantigen.engine import Sampling_run as SR


def gaussian(x):
    return 0.5 * float(np.sum((np.asarray(x, float) - 0.5) ** 2)), {}


def upstream(folder, names=("u1", "u2"), scales=("log10", "lin"), chains=3, steps=400, burn=100, seed=5):
    """A small finished run, as ``init`` and the chains leave it."""
    os.makedirs(folder, exist_ok=True)
    d = len(names)
    np.savez(os.path.join(folder, "init.npz"), x0=np.zeros((chains, d)), L=np.eye(d), lb=np.full(d, -9.0), ub=np.full(d, 9.0), x_hat=np.full(d, 0.5), f0=0.0,
             names=np.array(names), scales=np.array(scales), seed=seed, chains=chains, burn=burn)
    for c in range(chains):
        S.run_chain(gaussian, os.path.join(folder, f"chain_{c}.jsonl"), c, np.zeros(d), np.eye(d), np.full(d, -9.0), np.full(d, 9.0), steps, burn=burn, seed=seed, report_every=0)
    return folder


# ---------------------------------------------------------------------------------------------- the draws
def test_draw_k_comes_from_chain_k_mod_c_after_the_burn_in(tmp_path):
    run = upstream(str(tmp_path / "silk"))
    D = C.make_draws([{"name": "silk", "run": run}], 7, seed=11)
    assert len(D["draws"]) == 8 and [d["control"] for d in D["draws"]] == [False] * 7 + [True]
    for d in D["draws"][:-1]:
        rec = d["blocks"]["silk"]
        assert rec["chain"] == d["task"] % 3 and 100 <= rec["step"] < 400
        c, i, f, x = C.pick_state(run, d["task"], 11)
        assert (c, i) == (rec["chain"], rec["step"]) and rec["values"]["u1"] == pytest.approx(10.0 ** x[0]) and rec["values"]["u2"] == pytest.approx(x[1])


def test_a_draw_depends_on_its_index_and_the_seed_alone(tmp_path):
    run = upstream(str(tmp_path / "silk"))
    a = C.make_draws([{"name": "silk", "run": run}], 5, seed=11)
    b = C.make_draws([{"name": "silk", "run": run}], 9, seed=11)
    assert a["draws"][:5] == b["draws"][:5]                                                    # more draws leave the first ones as they were
    assert C.make_draws([{"name": "silk", "run": run}], 5, seed=12)["draws"][:5] != a["draws"][:5]
    assert len({d["blocks"]["silk"]["step"] for d in a["draws"][:5]}) > 1                      # uniformly random states, not the last one


def test_the_control_holds_every_block_at_the_optimum_of_its_run(tmp_path):
    run = upstream(str(tmp_path / "silk"))
    ctl = C.make_draws([{"name": "silk", "run": run}], 3, seed=1)["draws"][-1]
    assert ctl["task"] == 3 and ctl["blocks"]["silk"]["values"] == {"u1": pytest.approx(10.0 ** 0.5), "u2": pytest.approx(0.5)}


def test_a_later_cut_takes_the_values_an_earlier_one_drew(tmp_path):
    run = upstream(str(tmp_path / "silk"))
    first = tmp_path / "first.json"
    first.write_text(json.dumps(C.make_draws([{"name": "silk", "run": run}], 4, seed=2)))
    agg = upstream(str(tmp_path / "agg"), names=("g1",), scales=("log10",), chains=5, burn=50)       # the first cut's run: draw k is chain k, the control chain 4
    D = C.make_draws([{"name": "silk", "like": str(first)}, {"name": "agg", "run": agg}], 4, seed=2)
    ref = json.loads(first.read_text())["draws"]
    for k, d in enumerate(D["draws"]):
        assert d["blocks"]["silk"] == ref[k]["blocks"]["silk"] and set(d["blocks"]) == {"silk", "agg"}
    assert [d["blocks"]["agg"]["chain"] for d in D["draws"][:-1]] == [0, 1, 2, 3]
    assert D["draws"][-1]["blocks"]["silk"]["chain"] is None


def test_asking_for_more_draws_than_the_earlier_file_has_is_an_error(tmp_path):
    run = upstream(str(tmp_path / "silk"))
    first = tmp_path / "first.json"
    first.write_text(json.dumps(C.make_draws([{"name": "silk", "run": run}], 2, seed=2)))
    with pytest.raises(RuntimeError, match="fewer than the 4 asked for"):
        C.make_draws([{"name": "silk", "like": str(first)}], 4, seed=2)


def test_a_name_held_by_two_blocks_is_an_error():
    d = {"blocks": {"x": {"values": {"a": 1.0}}, "y": {"values": {"a": 2.0}}}}
    with pytest.raises(RuntimeError, match="a is held by two blocks"):
        C.held_values(d)


def test_the_draws_command_will_not_write_over_a_record(tmp_path, capsys):
    run = upstream(str(tmp_path / "silk"))
    out = str(tmp_path / "d" / "draws.json")
    SR.main(["draws", out, "--n=3", "--seed=9", f"--block=silk={run}"])
    assert "3 draws and the control" in capsys.readouterr().out and len(json.load(open(out))["draws"]) == 4
    with pytest.raises(SystemExit, match="exists"):
        SR.main(["draws", out, "--n=3", f"--block=silk={run}"])


def test_the_members_command_writes_the_draws_a_cut_would_take_and_the_optimum_first(tmp_path):
    from pyantigen.engine import Prediction_members as PM
    run = upstream(str(tmp_path / "silk"))
    out = str(tmp_path / "m" / "members.json")
    SR.main(["members", out, f"--run={run}", "--n=6", "--seed=11"])
    M = PM.read(out)
    assert M["kind"] == "chain" and M["scales"] == ["log10", "lin"] and [m["id"] for m in M["members"]] == list(range(7))
    assert M["members"][0]["values"] == {"u1": pytest.approx(10.0 ** 0.5), "u2": pytest.approx(0.5)}
    D = C.make_draws([{"name": "silk", "run": run}], 6, seed=11)["draws"]
    for m, d in zip(M["members"][1:], D):                                                       # the same draws as a cut with this seed holds
        assert m["values"] == pytest.approx(d["blocks"]["silk"]["values"]) and m["origin"]["step"] == d["blocks"]["silk"]["step"]
    with pytest.raises(SystemExit, match="exists"):
        SR.main(["members", out, f"--run={run}", "--n=6"])


# ---------------------------------------------------------------------------------------------- the split
def test_the_sampled_parameters_are_the_rest_after_held_and_fixed():
    assert C.own_index(["a", "b", "u", "k0"], {"u"}, ["k0"]) == [0, 1]
    with pytest.raises(RuntimeError, match="no parameter v"):
        C.own_index(["a", "u"], {"v"})


def test_a_held_value_goes_in_as_the_optimizers_coordinate():
    x = C.held_vector(["a", "u", "w"], ["log10", "log10", "lin"], [1.0, 2.0, 3.0], {"u": 100.0, "w": 7.0})
    assert list(x) == [1.0, 2.0, 7.0]
    assert C.held_vector(["a", "u"], ["lin", "log10"], [1.0, 2.0], {})[1] == 2.0


# ---------------------------------------------------------------------------------------------- sensitivities for the free parameters only
class _Runner:
    def __init__(self):
        self.calls = []

    def run_outputs(self, theta, wrt=None, **k):
        self.calls.append(list(wrt))
        return np.ones((3, 2)), np.stack([np.full((3, 2), float(p) + 1) for p in wrt], axis=2) if wrt else np.zeros((3, 2, 0))


class _Sim:
    def __init__(self):
        self.runner, self.free = _Runner(), [0, 1, 2, 3]


def test_the_integration_can_be_limited_to_the_parameters_a_refit_moves():
    sim = _Sim()
    mode = SR.sensitivity_switch([sim])
    mode["sens"], mode["only"] = True, {id(sim): {1, 3}}
    Y, D = sim.runner.run_outputs(theta=None, wrt=[0, 1, 2, 3])
    assert sim.runner.calls[-1] == [1, 3] and D.shape == (3, 2, 4)
    assert np.all(D[:, :, [0, 2]] == 0) and np.all(D[:, :, 1] == 2.0) and np.all(D[:, :, 3] == 4.0)
    mode["only"] = None
    _Y, D = sim.runner.run_outputs(theta=None, wrt=[0, 1, 2, 3])
    assert sim.runner.calls[-1] == [0, 1, 2, 3] and np.all(D[:, :, 0] == 1.0)


# ---------------------------------------------------------------------------------------------- a cut against a model whose answer is known
NAMES, SCALES = ["a", "b", "h"], ["lin", "lin", "lin"]       # r = (a - h, b - 0.5): given the draw h, the downstream optimum is a = h, b = 0.5, and the fit has unit sd


class _Ev:
    def __init__(self):
        self.sens = []

    def full(self, x, names=None):
        x = np.asarray(x, float)
        r = np.array([x[0] - x[2], x[1] - 0.5])
        return 0.5 * float(r @ r), r, np.array([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]]), {}


def model(monkeypatch):
    ev = _Ev()
    mode = {"sens": False, "only": None, "sims": []}

    def build(opt, provider, scales, log=print):
        def evaluate(x):
            f, _r, _J, g = ev.full(x)
            return f, g
        return evaluate, ev, mode
    monkeypatch.setattr(SR, "build_evaluator", build)
    monkeypatch.setattr(P, "project_hooks", lambda: None)
    monkeypatch.setattr(SR, "repo_root", lambda: str(os.getcwd()))
    return ev, mode


def draws_file(path, h_values):
    held = lambda h: {"up": {"chain": 0, "step": 0, "values": {"h": h}}}
    D = {"seed": 1, "blocks": [{"name": "up", "source": "x"}], "draws": [{"task": k, "control": False, "blocks": held(h)} for k, h in enumerate(h_values)]
         + [{"task": len(h_values), "control": True, "blocks": held(0.2)}]}
    json.dump(D, open(path, "w"))
    return str(path)


def opt(tmp_path, stage, draws, **extra):
    return {"stage": stage, "problem": "joint", "run": "cut", "dir": str(tmp_path / "cut"), "draws": draws, "burn": 100, "seed": 3, "steps": 600, "targets": False, **extra}


LB, UB = np.array([-5.0, -5.0, -5.0]), np.array([5.0, 5.0, 5.0])


def init(tmp_path, monkeypatch, h_values=(0.0, 1.0, -1.0)):
    model(monkeypatch)
    d = draws_file(tmp_path / "draws.json", h_values)
    SR.stage_init_cut(opt(tmp_path, "init", d), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None)
    return d


def test_init_samples_what_the_draws_do_not_hold(tmp_path, monkeypatch):
    init(tmp_path, monkeypatch)
    I = C.load_init(str(tmp_path / "cut"))
    assert I["names"] == ["a", "b"] and int(I["chains"]) == 4 and int(I["cut"]) == 1 and I["L"].shape == (2, 2)
    assert list(map(str, I["joint_names"])) == NAMES and I["lb"].shape == (2,)
    assert float(I["f0"]) == pytest.approx(0.0)                       # the control holds h = 0.2, where a = 0.2, b = 0.5 is the optimum
    assert np.allclose(I["L"] @ I["L"].T, np.eye(2), atol=1e-6)        # J'J of this model, restricted to the two sampled parameters


def test_a_run_that_exists_is_not_started_again(tmp_path, monkeypatch):
    d = init(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="exists"):
        SR.stage_init_cut(opt(tmp_path, "init", d), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None)


def test_each_draw_is_refitted_and_then_sampled_around_its_own_optimum(tmp_path, monkeypatch):
    d = init(tmp_path, monkeypatch, h_values=(0.0, 1.0, -1.0))
    I = dict(np.load(tmp_path / "cut" / "init.npz", allow_pickle=False))
    for task, h in enumerate((0.0, 1.0, -1.0)):
        SR.stage_sample_cut(opt(tmp_path, "sample", d, chain=task), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None, I)
        rec = json.load(open(tmp_path / "cut" / f"refit_{task}.json"))
        assert rec["x"] == pytest.approx([h, 0.5], abs=1e-3) and rec["f"] < 1e-5 and rec["f_start"] == pytest.approx(0.5 * (0.2 - h) ** 2)
    X, _G, _n = S.draws([str(tmp_path / "cut" / f"chain_{c}.jsonl") for c in range(3)], burn=100)
    assert np.allclose(X.mean(axis=1)[:, 0], [0.0, 1.0, -1.0], atol=0.3)         # the chain of draw k is centred on that draw's own optimum
    assert np.allclose(X.mean(axis=1)[:, 1], 0.5, atol=0.3)


def test_a_chain_can_start_away_from_its_refit_and_starts_there_again_when_requeued(tmp_path, monkeypatch):
    d = init(tmp_path, monkeypatch)
    I = dict(np.load(tmp_path / "cut" / "init.npz", allow_pickle=False))
    SR.stage_sample_cut(opt(tmp_path, "sample", d, chain=0, steps=20), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None, I)
    SR.stage_sample_cut(opt(tmp_path, "sample", d, chain=1, steps=20, start_spread=3.0), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None, I)
    first = lambda c: S.read_chain(str(tmp_path / "cut" / f"chain_{c}.jsonl"))[0]
    x0, x1 = np.array(first(0)["x"]), np.array(first(1)["x"])
    refit1 = np.array(json.load(open(tmp_path / "cut" / "refit_1.json"))["x"])
    assert np.allclose(x0, json.load(open(tmp_path / "cut" / "refit_0.json"))["x"])             # no spread: it starts at the refit
    assert not np.allclose(x1, refit1) and np.all(x1 > LB[:2]) and np.all(x1 < UB[:2])           # a spread: away from it, inside the bounds
    xs = [S.starts_from_proposal(refit1, I["L"], 1, np.asarray(I["lb"]), np.asarray(I["ub"]), seed=[int(I["seed"]), 1, 7], spread=3.0)[0] for _ in range(2)]
    assert np.allclose(xs[0], xs[1]) and np.allclose(xs[0], x1)                                  # the same start every time


def test_a_requeued_task_reads_its_refit_instead_of_making_it_again(tmp_path, monkeypatch):
    d = init(tmp_path, monkeypatch)
    I = dict(np.load(tmp_path / "cut" / "init.npz", allow_pickle=False))
    args = (None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None, I)
    SR.stage_sample_cut(opt(tmp_path, "sample", d, chain=1, steps=200), *args)
    path = tmp_path / "cut" / "refit_1.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "evals": 12345}))
    SR.stage_sample_cut(opt(tmp_path, "sample", d, chain=1, steps=300), *args)
    assert json.loads(path.read_text())["evals"] == 12345
    assert len(S.states(S.read_chain(str(tmp_path / "cut" / "chain_1.jsonl")))) == 300


def test_the_task_must_be_a_draw_of_the_run(tmp_path, monkeypatch):
    d = init(tmp_path, monkeypatch)
    I = dict(np.load(tmp_path / "cut" / "init.npz", allow_pickle=False))
    with pytest.raises(RuntimeError, match="the run has 4 draws"):
        SR.stage_sample_cut(opt(tmp_path, "sample", d, chain=9), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None, I)


def test_a_held_name_the_problem_does_not_have_is_an_error(tmp_path, monkeypatch):
    model(monkeypatch)
    D = json.load(open(draws_file(tmp_path / "draws.json", (0.0, 1.0))))
    for d in D["draws"]:
        d["blocks"]["up"]["values"] = {"zz": 1.0}
    json.dump(D, open(tmp_path / "draws.json", "w"))
    with pytest.raises(RuntimeError, match="no parameter zz"):
        SR.stage_init_cut(opt(tmp_path, "init", str(tmp_path / "draws.json")), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None)


def test_the_project_can_fix_parameters_no_draw_moves(tmp_path, monkeypatch):
    model(monkeypatch)
    monkeypatch.setattr(P, "project_hooks", lambda: types.SimpleNamespace(sample_cut=lambda problem: {"fixed": ["b"]}))
    d = draws_file(tmp_path / "draws.json", (0.0, 1.0))
    SR.stage_init_cut(opt(tmp_path, "init", d), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None)
    assert C.load_init(str(tmp_path / "cut"))["names"] == ["a"] and list(np.load(tmp_path / "cut" / "init.npz")["fixed"]) == ["b"]


def test_the_proposal_can_come_from_a_run_of_the_downstream_problem_alone(tmp_path, monkeypatch):
    model(monkeypatch)
    pilot = upstream(str(tmp_path / "pilot"), names=("a", "b"), scales=("lin", "lin"))
    d = draws_file(tmp_path / "draws.json", (0.0, 1.0))
    SR.stage_init_cut(opt(tmp_path, "init", d, **{"from": pilot}), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None)
    assert C.load_init(str(tmp_path / "cut"))["L"].shape == (2, 2)
    other = upstream(str(tmp_path / "other"), names=("a", "c"), scales=("lin", "lin"))
    with pytest.raises(RuntimeError, match="sampled a, c"):
        SR.stage_init_cut(opt(tmp_path, "init", d, **{"from": other, "dir": str(tmp_path / "cut2")}), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None)


# ---------------------------------------------------------------------------------------------- what is collected
def test_collect_pools_the_draws_and_diagnoses_each_chain_alone(tmp_path, monkeypatch):
    d = init(tmp_path, monkeypatch)
    I = dict(np.load(tmp_path / "cut" / "init.npz", allow_pickle=False))
    for task in range(4):
        SR.stage_sample_cut(opt(tmp_path, "sample", d, chain=task), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None, I)
    out = SR.collect(str(tmp_path / "cut"))
    assert out["cut"] and out["draws"] == 3 and out["refits"]["done"] == 4 and out["refits"]["verdicts"]
    p = out["parameters"]["a"]
    assert p["q2.5"] < p["mean"] < p["q97.5"] and "rhat" not in p                      # no R-hat across chains that sample different things
    assert 0.99 < p["rhat_worst"] < 2.0 and 0 < p["ess_bulk_min"] <= p["ess_bulk_median"] <= 500     # per chain: 500 post-burn draws each, so an ESS of a few to a few hundred
    assert out["refits"]["f_drop_median"] > 0
    assert out["control"] == [3] and out["draws_kept"] == 3 * (out["steps_per_chain"] - out["burn"])            # the control is a check, not a draw: it is not in the pool
    assert out["refits"]["cost_max"] >= out["refits"]["cost_median"] >= -1e-6
    assert os.path.exists(tmp_path / "cut" / "parameters.csv")


# ---------------------------------------------------------------------------------------------- findings of the review of this branch
def plain_opt(tmp_path, **extra):
    return {"stage": "init", "problem": "joint", "run": "cont", "dir": str(tmp_path / "cont"), "chains": 3, "burn": 100, "targets": False, **extra}


def run_init(tmp_path, monkeypatch, src, **extra):
    model(monkeypatch)
    SR.stage_init(plain_opt(tmp_path, **{"from": src, **extra}), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None)
    return dict(np.load(tmp_path / "cont" / "init.npz", allow_pickle=False))


def test_a_continuation_takes_the_seed_it_is_given_else_the_sources_plus_one(tmp_path, monkeypatch):
    src = upstream(str(tmp_path / "src"), names=NAMES, scales=SCALES, seed=5)
    assert int(run_init(tmp_path, monkeypatch, src)["seed"]) == 6                           # none given: another seed than the source's
    (tmp_path / "cont" / "init.npz").unlink()
    given = run_init(tmp_path, monkeypatch, src, seed=77, chains=5)
    assert int(given["seed"]) == 77                                                         # the one given is used, not overwritten: it is the seed of every chain's random numbers
    (tmp_path / "cont" / "init.npz").unlink()
    other = run_init(tmp_path, monkeypatch, src, seed=78, chains=5)
    assert int(other["seed"]) == 78 and not np.array_equal(given["x0"][3:], other["x0"][3:])     # two continuations of one source with two seeds: other chains, other extra starts
    (tmp_path / "cont" / "init.npz").unlink()
    with pytest.raises(RuntimeError, match="would replay"):
        run_init(tmp_path, monkeypatch, src, seed=5)


def test_the_source_of_a_continuation_is_not_looked_for_in_the_new_runs_folder(tmp_path, monkeypatch):
    model(monkeypatch)
    monkeypatch.chdir(tmp_path)
    upstream(str(tmp_path / "results" / "sampling" / "joint" / "old"), names=NAMES, scales=SCALES)
    new = str(tmp_path / "elsewhere" / "new")
    assert SR.source_run({"problem": "joint", "dir": new}, "old").endswith(os.path.join("sampling", "joint", "old"))      # --sample-dir names the new run, not the source
    assert not os.path.exists(new)                                                                                         # and looking for a source creates nothing
    with pytest.raises(RuntimeError, match="no finished run"):
        SR.source_run({"problem": "joint", "dir": new}, "missing")
    assert not os.path.exists(tmp_path / "results" / "sampling" / "joint" / "missing")
    SR.stage_init(plain_opt(tmp_path, dir=new, **{"from": "old"}), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None)    # the whole init, with both given
    assert os.path.exists(os.path.join(new, "init.npz"))


def test_a_chain_without_sensitivities_returns_the_width_the_caller_asked_for():
    class Runner:
        def run_outputs(self, *a, wrt=None, **k):
            return np.ones((2, 3)), np.ones((2, 3, len(wrt) if wrt is not None else 5))
    sim = types.SimpleNamespace(runner=Runner(), free=list("abcde"))
    mode = SR.sensitivity_switch([sim])
    assert sim.runner.run_outputs(0, 0, 0, wrt=["a", "c"])[1].shape == (2, 3, 2)           # a pruned simulation asks for fewer parameters than it has free
    assert sim.runner.run_outputs(0, 0, 0, wrt=[])[1].shape == (2, 3, 0)
    assert sim.runner.run_outputs(0, 0, 0)[1].shape == (2, 3, 5)                             # none named: all of them
    assert not sim.runner.run_outputs(0, 0, 0, wrt=["a", "c"])[1].any() and mode["sens"] is False


def cut_run(tmp_path, monkeypatch, chains=4):
    d = init(tmp_path, monkeypatch)
    I = dict(np.load(tmp_path / "cut" / "init.npz", allow_pickle=False))
    for task in range(chains):
        SR.stage_sample_cut(opt(tmp_path, "sample", d, chain=task), None, NAMES, LB, UB, SCALES, np.array([0.2, 0.5, 0.2]), "store", {}, lambda *a: None, I)
    return str(tmp_path / "cut")


def test_upto_applies_to_the_diagnostics_of_a_cut_as_well_as_its_intervals(tmp_path, monkeypatch):
    folder = cut_run(tmp_path, monkeypatch)
    full, short = SR.collect(folder), SR.collect(folder, upto=250)
    files = [os.path.join(folder, f"chain_{t}.jsonl") for t in range(3)]
    X, _G, _n = S.draws(files, burn=100, upto=250)
    expected = min(S.ess_bulk(X[c:c + 1, :, 0]) for c in range(X.shape[0]))
    assert short["parameters"]["a"]["ess_bulk_min"] == pytest.approx(expected)               # the diagnostics are of the 150 draws kept, not of all 500
    assert short["parameters"]["a"]["ess_bulk_min"] != full["parameters"]["a"]["ess_bulk_min"]
    assert short["draws_kept"] == 3 * 150 and full["draws_kept"] == 3 * 500


def test_collect_reads_its_options_in_either_form_and_refuses_the_rest():
    assert SR.collect_options(["--burn", "2000"]) == {"burn": 2000} == SR.collect_options(["--burn=2000"])
    assert SR.collect_options(["--burn", "5", "--upto=90"]) == {"burn": 5, "upto": 90}
    assert SR.collect_options([]) == {}
    for bad in (["--bunr", "5"], ["--burn"], ["--burn", "x"], ["2000"], ["--burn", "--upto", "3"]):
        with pytest.raises(SystemExit):
            SR.collect_options(bad)


def test_a_refit_that_could_not_be_evaluated_is_counted_and_does_not_stop_collect(tmp_path, monkeypatch):
    folder = cut_run(tmp_path, monkeypatch)
    rp = os.path.join(folder, "refit_0.json")
    rec = json.load(open(rp))
    json.dump({**rec, "f": None, "f_start": None}, open(rp, "w"))
    out = SR.collect(folder)
    assert out["refits"]["without_f"] == 1 and out["refits"]["done"] == 4
    assert np.isfinite(out["refits"]["f_drop_median"]) and np.isfinite(out["refits"]["cost_median"])      # the others still give their figures
    assert SR._num(None) == "None" and SR._num(1.5) == "1.500000"
