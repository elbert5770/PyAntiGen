"""The priors of the AMICI residual provider (Analytic_gradient.AmiciGradient priors): one-sided and two-sided log10 penalties, and normal and Laplace
priors on a linear parameter."""
import numpy as np
import pytest

from pyantigen.engine.Analytic_gradient import AmiciGradient, AnalyticGradientError

NAMES = ["a", "dwell", "c"]


def provider(priors):
    g = AmiciGradient.__new__(AmiciGradient)          # the prior terms need only the names and the parsed priors
    g.param_names = NAMES
    g.priors = AmiciGradient._parse_priors(priors, NAMES)
    return g


def test_below_penalizes_under_the_reference_only():
    g = provider([{"param": "dwell", "ref": 168.0, "sigma": 0.5, "side": "below"}])
    r, J = g.prior_terms([1.0, 1680.0, 1.0])
    assert r[0] == 0.0 and not J.any() and g.last_prior_nll == 0.0
    r, J = g.prior_terms([1.0, 16.8, 1.0])                                      # a decade under: (1 / 0.5)^2 / 2 = 2 nats
    assert np.isclose(r[0], 2.0) and np.isclose(g.last_prior_nll, 2.0)
    assert J[0, 1] < 0 and not J[0, [0, 2]].any()                               # a larger p lowers the penalty


def test_the_jacobian_is_the_derivative_of_the_residual():
    for side in ("below", "above", "both"):
        g = provider([{"param": "dwell", "ref": 100.0, "sigma": 0.3, "side": side}])
        for p in (30.0, 400.0) + ((100.0,) if side == "both" else ()):          # the one-sided residual has a corner at the reference (its loss does not)
            r, J = g.prior_terms([1.0, p, 1.0])
            h = 1e-6 * p
            rp, _ = g.prior_terms([1.0, p + h, 1.0])
            rm, _ = g.prior_terms([1.0, p - h, 1.0])
            assert np.isclose(J[0, 1], (rp[0] - rm[0]) / (2 * h), rtol=1e-4, atol=1e-9), (side, p)


def test_the_loss_is_continuous_at_the_reference():
    g = provider([{"param": "dwell", "ref": 168.0, "sigma": 0.5, "side": "below"}])
    g.prior_terms([1.0, 168.0 * (1 - 1e-9), 1.0])
    assert g.last_prior_nll < 1e-15


def test_a_prior_on_a_parameter_that_is_not_fitted_is_refused():
    with pytest.raises(AnalyticGradientError):
        provider([{"param": "zzz", "ref": 1.0, "sigma": 1.0}])
    with pytest.raises(AnalyticGradientError):
        provider([{"param": "a", "ref": 1.0, "sigma": 1.0, "side": "sideways"}])


def _loss_and_gradient(g, p):
    """The prior's loss 0.5 r.r and its gradient Jp.T @ rp, as ``linear_gradient`` adds them."""
    rp, Jp = g.prior_terms(p)
    return 0.5 * float(rp @ rp), Jp.T @ rp


def test_a_normal_prior_on_a_linear_parameter():
    g = provider([{"param": "c", "ref": 0.5, "sigma": 2.0, "kind": "normal"}])
    loss, grad = _loss_and_gradient(g, [1.0, 1.0, 2.5])                        # (2.5 - 0.5) / 2 = 1: 0.5 nats
    assert np.isclose(loss, 0.5) and np.isclose(g.last_prior_nll, 0.5)
    assert np.isclose(grad[2], 0.5) and not grad[:2].any()                      # (p - ref) / sigma^2
    loss, grad = _loss_and_gradient(g, [1.0, 1.0, -1.5])                        # a negative parameter is fine on a linear scale
    assert np.isclose(loss, 0.5) and np.isclose(grad[2], -0.5)


def test_a_laplace_prior_is_the_absolute_deviation_over_its_scale():
    g = provider([{"param": "a", "ref": 0.0, "sigma": 3.0, "kind": "laplace"}])
    for p in (-2.0, 0.7, 2.9):
        loss, grad = _loss_and_gradient(g, [p, 1.0, 1.0])
        assert np.isclose(loss, abs(p) / 3.0)                                   # |p - ref| / b
        assert np.isclose(grad[0], np.sign(p) / 3.0) and not grad[1:].any()
    loss, grad = _loss_and_gradient(g, [0.0, 1.0, 1.0])                         # the corner: loss 0, subgradient 0, no division by zero
    assert loss == 0.0 and np.isfinite(grad).all()


def test_the_laplace_gradient_matches_finite_differences_of_its_loss():
    g = provider([{"param": "c", "ref": 1.5, "sigma": 0.8, "kind": "laplace"}, {"param": "a", "ref": -1.0, "sigma": 2.0, "kind": "normal"}])
    p = np.array([0.3, 1.0, 2.2])
    _loss, grad = _loss_and_gradient(g, p)
    for k in (0, 2):
        h = 1e-6
        up, dn = p.copy(), p.copy()
        up[k] += h
        dn[k] -= h
        assert np.isclose(grad[k], (_loss_and_gradient(g, up)[0] - _loss_and_gradient(g, dn)[0]) / (2 * h), rtol=1e-6)


def test_a_laplace_prior_has_no_residual_form():
    g = provider([{"param": "a", "ref": 0.0, "sigma": 3.0, "kind": "laplace"}])
    with pytest.raises(AnalyticGradientError, match="Laplace"):
        g.prior_terms([0.5, 1.0, 1.0], residual_form=True)
    provider([{"param": "a", "ref": 0.0, "sigma": 3.0, "kind": "normal"}]).prior_terms([0.5, 1.0, 1.0], residual_form=True)     # a normal one has


def test_the_kinds_are_checked():
    with pytest.raises(AnalyticGradientError, match="kind"):
        provider([{"param": "a", "ref": 1.0, "sigma": 1.0, "kind": "cauchy"}])
    with pytest.raises(AnalyticGradientError, match="sides"):
        provider([{"param": "a", "ref": 1.0, "sigma": 1.0, "kind": "laplace", "side": "below"}])
    provider([{"param": "a", "ref": -2.0, "sigma": 1.0, "kind": "laplace"}])              # a negative mean is fine on a linear scale
    with pytest.raises(AnalyticGradientError):
        provider([{"param": "a", "ref": -2.0, "sigma": 1.0}])                               # but not a log-normal's



def test_the_objective_scipy_minimizes_carries_the_priors_its_gradient_has():
    """AnalyticObjective hands scipy (f, g): g includes the priors' derivative, so f must include their value, or the line search sees a function
    that does not go with its gradient."""
    from pyantigen.engine.Multistart import AnalyticObjective

    g = provider([{"param": "dwell", "ref": 100.0, "sigma": 0.3, "side": "both"}, {"param": "c", "ref": 0.0, "sigma": 3.0, "kind": "laplace"}])
    g.scales = ["lin", "log10", "lin"]
    x = np.array([1.0, 2.5, -1.0])                         # optimizer space: dwell = 10**2.5 = 316, c = -1
    ao = AnalyticObjective(lambda x: 7.0, g, None, g.scales)
    f, _ = ao(x)
    u = np.log10(10 ** 2.5 / 100.0) / 0.3
    assert np.isclose(f, 7.0 + 0.5 * u ** 2 + 1.0 / 3.0)
    assert g.prior_value(x) == pytest.approx(f - 7.0)
    del g.priors
    g.priors = []
    assert g.prior_value(x) == 0.0                         # no priors: the objective is unchanged
