"""An objective at or above the failure value (1e10) is scored as a failed evaluation with a zero gradient, which makes a gradient method stop at once and call it
converged. A declared sigma on counts (PEtab's Oliveira: sigma 1 on cases in the thousands) has genuine values that large at a poor start. The engine says so."""
import numpy as np

from pyantigen.engine.Multistart import AnalyticObjective


class Gradient:
    def __call__(self, x):
        return np.ones_like(x)


def test_a_huge_but_finite_objective_is_reported_as_scored_failed(capsys):
    ao = AnalyticObjective(lambda x: 5.9e10, Gradient(), None, ["log10", "log10"])
    f, g = ao(np.array([0.0, 1.0]))
    assert f == 5.9e10 and not g.any()
    out = capsys.readouterr().out
    assert "failure value" in out and "5.9e+10" in out
    ao(np.array([0.1, 1.0]))
    assert capsys.readouterr().out == ""                      # said once


def test_a_value_below_the_wall_is_silent_and_has_its_gradient(capsys):
    ao = AnalyticObjective(lambda x: 5.9e6, Gradient(), None, ["log10", "log10"])
    f, g = ao(np.array([0.0, 1.0]))
    assert f == 5.9e6 and g.any()
    assert capsys.readouterr().out == ""
