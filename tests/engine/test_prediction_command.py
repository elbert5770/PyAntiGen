"""``Model_predict.py`` end to end on a scaffolded project: the template's own definition, from the draws to the figure, on RoadRunner."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("tellurium")
pytest.importorskip("matplotlib")

import pyantigen  # noqa: E402
from pyantigen.engine import Prediction_ensemble as PE  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(pyantigen.__file__)))
if os.name == "nt":
    pytest.skip("the private trees are made of symlinks", allow_module_level=True)

HOOKS = '''import os
import numpy as np

def prepare_tree(root, stage):
    os.makedirs(os.path.join(root, "results", "Example"), exist_ok=True)
    open(os.path.join(root, "results", "Example", "borrowed.csv"), "w").close()

def after_member(member, root):
    return {"side:v": np.array([float(member["id"]), float(os.path.isdir(os.path.join(root, "results")))])}
'''


def test_the_templates_definition_goes_from_draws_to_a_figure(tmp_path):
    env = {**os.environ, "PYTHONPATH": ROOT, "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, "-c", "import sys; sys.argv = ['new', 'proj']; from pyantigen.cli import create_project; create_project()"], cwd=tmp_path, capture_output=True,
                         text=True, env=env)
    assert out.returncode == 0, out.stderr
    repo, work = tmp_path / "proj", tmp_path / "work"
    here = repo / "Projects" / "Example"
    assert (repo / "Projects" / "proj" / "Model_predict.py").exists() and (repo / "Projects" / "proj" / "Modules" / "Prediction_registry.py").exists()
    (here / "Modules" / "Predict_hooks.py").write_text(HOOKS)
    draws = json.load(open(repo / "data" / "Flipflop_draws.json"))                  # fewer members, so that the test is short
    draws["members"] = draws["members"][:5]
    json.dump(draws, open(repo / "data" / "Flipflop_draws.json", "w"))

    def predict(*argv, check=True):
        out = subprocess.run([sys.executable, "Model_predict.py", "flipflop_draws", *argv], cwd=here, capture_output=True, text=True, env=env)
        assert not check or out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
        return out
    predict("members")
    folder, = (repo / "results" / "predict").iterdir()
    tasks = [subprocess.Popen([sys.executable, "Model_predict.py", "flipflop_draws", "run", "--task", str(i), "--ntasks", "2", "--work", str(work)], cwd=here, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, env=env) for i in (0, 1)]
    for t in tasks:
        _, err = t.communicate()
        assert t.returncode == 0, err[-2000:]
    files = PE.member_files(str(folder / "members"))
    assert sorted(files) == [0, 1, 2, 3, 4] and not list(work.iterdir())                # the work trees are gone
    with np.load(files[4]) as z:
        assert z["side:v"].tolist() == [4.0, 1.0]
    predict("band")
    out = predict("plot", "--work", str(work))
    assert "WARNING" not in out.stdout                                                  # the draws' optimum is the figure's own parameters
    names = sorted(p.name for p in (folder / "figure").rglob("*") if p.is_file())
    assert any(n.endswith(".png") for n in names) and "borrowed.csv" not in names and not list(work.iterdir())
    assert sorted(p.name for p in folder.iterdir()) == ["band.npz", "figure", "members", "members.json", "spec.json"]
    assert [p.name for p in (repo / "results" / "predict").iterdir()] == [folder.name]   # nothing else was left in the project
    out = predict("status").stdout
    assert "5 of 5" in out and "ok" in out and "another version" not in out
