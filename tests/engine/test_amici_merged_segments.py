"""A run of schedule segments that nothing separates is one AMICI run (pyantigen.engine.Scaled_amici.AmiciSegmentRunner._merge_plain).

The schedule cuts the window at every observation time. When nothing is clock-driven (no input, no moving boundary, no curve, no step or bolus in any segment)
the constants are the same in every segment but the start and end, and time is a rescaling, so the segments are one run whose output times are the observations'
fractions of the window. Needs no AMICI: the merge is a function of the plan.
"""
from types import SimpleNamespace

import pytest

from pyantigen.engine.Scaled_amici import AmiciSegmentRunner
from pyantigen.generate.input_schedule import Breakpoint, PlanSegment


def segment(i, t0, t1, observed=True, observed_start=False, step=None, jumps=None, dt0=(0.0,), dt1=(0.0,)):
    s = PlanSegment()
    s.index, s.start, s.end, s.t0, s.t1 = i, Breakpoint(t0), Breakpoint(t1), float(t0), float(t1)
    s.dt0, s.dt1, s.observed, s.observed_start, s.step, s.jumps = dt0, dt1, observed, observed_start, step, jumps or {}
    s.values, s.grads, s.curves, s.pre_values, s.pre_grads, s.params, s.wrt = {}, {}, {}, {}, {}, {}, ["p"]
    return s


def runner(inputs=(), moving=(), curves=()):
    r = AmiciSegmentRunner.__new__(AmiciSegmentRunner)           # no AMICI: only the merge is under test
    r.scaled = SimpleNamespace(inputs=list(inputs), moving=dict.fromkeys(moving, ""), curves=list(curves))
    return r


def plain_plan():
    return [segment(0, 0, 1, observed_start=True), segment(1, 1, 2), segment(2, 2, 4), segment(3, 4, 8)]


def test_plain_segments_are_one_run_with_the_observations_as_fractions_of_the_window():
    (merged,) = runner()._merge_plain(plain_plan())
    assert merged.merged_times == pytest.approx([1 / 8, 2 / 8, 4 / 8, 1.0])
    assert merged.merged_times[-1] == 1.0                      # the end of the window exactly
    assert merged.t0 == 0.0 and merged.t1 == 8.0 and merged.observed_start and merged.observed
    assert merged.start.anchor == 0 and merged.end.anchor == 8   # the segment's constants are the window's


def test_an_unobserved_last_boundary_is_not_an_output():
    plan = plain_plan()
    plan[-1].observed = False
    (merged,) = runner()._merge_plain(plan)
    assert merged.merged_times == pytest.approx([1 / 8, 2 / 8, 4 / 8]) and not merged.observed


@pytest.mark.parametrize("what", ["step", "jump", "moving_boundary", "input", "moving", "curve"])
def test_anything_clock_driven_keeps_the_segments(what):
    plan = plain_plan()
    if what == "step":
        plan[2].step = ["A"]
    elif what == "jump":
        plan[2].jumps = {"A": "A + 1"}
    elif what == "moving_boundary":
        plan[2].dt1 = (0.5,)
    r = runner(inputs=["u"] if what == "input" else (), moving=["m"] if what == "moving" else (), curves=["c"] if what == "curve" else ())
    assert r._merge_plain(plan) is plan


def test_one_segment_is_left_alone():
    plan = plain_plan()[:1]
    assert runner()._merge_plain(plan) is plan
