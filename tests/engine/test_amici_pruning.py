"""Which free parameters AMICI differentiates a simulation with respect to (Analytic_gradient.structural_symbols, _loss_variables).

``analytic_gradient["prune_sensitivities"]`` asks AMICI for the sensitivities of only the parameters that can reach the observables the loss reads. A
parameter outside that set has derivative zero of every one of them, so leaving it out changes nothing but the cost (forward sensitivities cost in
proportion to the number of parameters). Needs only libsbml and tellurium, not AMICI.
"""
import pytest

pytest.importorskip("libsbml")
te = pytest.importorskip("tellurium")

from pyantigen.engine.Analytic_gradient import _loss_variables, structural_symbols  # noqa: E402

MODEL = """
model m
  compartment C = 1
  species A in C, B in C, D in C, E in C, F in C
  A = 1; B = 0; D = 1; E = 0; F = 1
  k1 = 1; k2 = 2; k3 = 3; kdecay = 4; flag = 1; delta = 0.5; base = 2; s_B = 5; s_E = 6; unused = 7
  kk := base * exp(flag * delta)
  J1: A -> B; k1 * A
  J2: B -> ; kk * B
  J3: D -> E; k3 * D
  J4: F -> ; kdecay * F
  obs_B := s_B * B
  obs_E := s_E * E
end
"""


@pytest.fixture(scope="module")
def sbml():
    return te.antimonyToSBML(MODEL)


def test_a_parameter_reaches_an_observable_through_reactions_and_rules(sbml):
    seen = structural_symbols(sbml, {"obs_B"})
    assert {"s_B", "B", "A", "k1", "kk", "base", "flag", "delta"} <= seen          # the scale, B's reactions, and the rule behind kk
    assert not {"k3", "kdecay", "s_E", "unused", "D", "E", "F"} & seen             # another chain, another observable, a parameter nothing reads


def test_each_observable_has_its_own_parameters(sbml):
    assert {"k3", "s_E", "D", "E"} <= structural_symbols(sbml, {"obs_E"})
    assert not {"k1", "k2", "kk", "s_B", "A", "B"} & structural_symbols(sbml, {"obs_E"})
    both = structural_symbols(sbml, {"obs_B", "obs_E"})
    assert {"k1", "k3", "s_B", "s_E"} <= both and "kdecay" not in both


def test_a_species_is_reached_through_every_reaction_it_is_in(sbml):
    """B is made by J1 and removed by J2: both rate laws matter to it, and so do the species in them."""
    seen = structural_symbols(sbml, {"B"})
    assert {"k1", "kk", "A"} <= seen and "k3" not in seen


def test_an_initial_assignment_is_followed():
    sbml = te.antimonyToSBML("""
    model m
      compartment C = 1
      species X in C, Y in C
      a = 2; b = 3
      X = a * b
      Y = 0
      J: X -> Y; X
      obs := Y
    end""")
    assert {"a", "b", "X"} <= structural_symbols(sbml, {"obs"})


def test_an_unknown_target_means_do_not_prune(sbml):
    assert structural_symbols(sbml, {"obs_B", "nonexistent"}) is None


def _groups(observables, sim="s1"):
    return {"g": {"loss_elements": [{"simulation": sim, "loss_config": lambda rep: {"observables": observables}}]}}


def test_the_columns_the_loss_reads_are_found_from_its_config():
    obs = [{"observed_variable": "obs_B"}, {"observed_variable": "obs_E"}]
    assert _loss_variables(_groups(obs), {"s1": {}}, {}, "s1") == {"obs_B", "obs_E"}
    assert _loss_variables(_groups(obs), {"s1": {}}, {}, "other") is None          # a simulation the loss does not read


def test_an_observable_that_is_not_a_plain_column_name_means_do_not_prune():
    for bad in ("2 * obs_B", "np.log10(obs_B)", None):
        assert _loss_variables(_groups([{"observed_variable": bad}]), {"s1": {}}, {}, "s1") is None
