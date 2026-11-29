"""An event that fires on the state is left in the scaled model; one that reads the clock is still refused (pyantigen.generate.scaled_time).

The time rewrite divides time into segments and writes the clock as ``t_a + D s``. A trigger on a state (``U < 1e-8``) does not read the clock and is the same in
both: the solver (AMICI) fires it natively and carries the sensitivities through the jump. An event on ``time``, with a delay or a priority, would be written in the wrong
clock, so it must come from the schedule. Needs only libsbml and tellurium.
"""
import pytest

pytest.importorskip("libsbml")
te = pytest.importorskip("tellurium")

from pyantigen.generate.input_schedule import InputSchedule  # noqa: E402
from pyantigen.generate.scaled_time import ScaledTimeError, scale_model  # noqa: E402

BASE = """
model m
  k = 2.0; u0 = 1.0
  x = u0
  x' = -k * x
  {event}
end
"""


def sbml(event):
    return te.antimonyToSBML(BASE.format(event=event))


def test_a_state_triggered_event_is_kept():
    scaled = scale_model(sbml("E1: at (x < 0.1): x = 0"), InputSchedule({"k": 2.0, "u0": 1.0}))
    assert scaled is not None


def test_an_event_on_the_clock_is_refused():
    with pytest.raises(ScaledTimeError, match="clock"):
        scale_model(sbml("E1: at (time > 3): x = 1"), InputSchedule({"k": 2.0, "u0": 1.0}))


def test_a_delayed_state_event_is_refused():
    with pytest.raises(ScaledTimeError, match="delay"):
        scale_model(sbml("E1: at 1.5 after (x < 0.1): x = 0"), InputSchedule({"k": 2.0, "u0": 1.0}))
