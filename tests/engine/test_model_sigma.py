"""A sigma that is a column of the simulation (``noise_variable``): PEtab's ``sigma = sd_abs + sd_rel * y`` with both estimated.

Run from the repository root: python -m pytest tests/engine/test_model_sigma.py

The sigma column is an assignment rule of the model (``sigma_y := sd_abs + sd_rel * y``), so ``sd_abs`` and ``sd_rel`` are ordinary model parameters and
AMICI differentiates the column like any other. The block is ``0.5 sum w (r / sigma_i)^2 + sum w ln sigma_i`` with the sigma of the current evaluation, and its
gradient has a second chain, ``w (1 / sigma - r^2 / sigma^3) d sigma / d theta``. Such a loss is not a sum of squares: the residual form refuses it.
"""
import numpy as np
import pandas as pd
import pytest

import pyantigen.engine.Optimize as O
from pyantigen.engine.Analytic_gradient import AnalyticGradientError, LossGradient, SimTable, _loss_variables

T = np.linspace(0.1, 8.0, 40)
NAMES = ["a", "k", "b", "sd_abs", "sd_rel"]
TRUE = np.array([2.0, 0.7, 0.3, 0.05, 0.1])
COLUMNS = ["time", "pred", "sigma_pred"]
RNG = np.random.default_rng(7)


def table(theta, t):
    """pred = a exp(-k t) + b and sigma_pred = sd_abs + sd_rel pred, with d/d theta of both."""
    a, k, b, s0, s1 = theta
    e = np.exp(-k * t)
    pred = a * e + b
    dpred = np.stack([e, -a * t * e, np.ones_like(t), np.zeros_like(t), np.zeros_like(t)], axis=-1)
    D = np.zeros((len(t), 3, 5))
    D[:, 1, :] = dpred
    D[:, 2, :] = s1 * dpred + np.stack([np.zeros_like(t)] * 3 + [np.ones_like(t), pred], axis=-1)
    return SimTable(COLUMNS, np.stack([t, pred, s0 + s1 * pred], axis=1)), D


Y = table(TRUE, T)[0].data[:, 1] * (1 + 0.1 * RNG.normal(size=len(T))) + 0.05 * RNG.normal(size=len(T))
THETA = np.array([2.2, 0.6, 0.35, 0.08, 0.12])


def make(extra=None, columns=None):
    obs = {"observed_variable": "pred", "time_column": "time", "data_column": "y", "noise_variable": "sigma_pred"}
    obs.update(extra or {})
    replicate = {"Label": "s"}
    groups = {"g": {"loss_elements": [{"simulation": "s", "loss_config": {"observables": [obs]}}]}}
    loss = LossGradient(groups, {"s": replicate}, NAMES)
    df = {"s": pd.DataFrame({"time": T, "y": Y})}

    def items(theta):
        tab, D = table(theta, T)
        if columns is not None:                                       # a table without some of the columns
            keep = [tab.colnames.index(c) for c in columns]
            tab, D = SimTable(columns, tab.data[:, keep]), D[:, keep, :]
        return {"s": {"results": tab, "data": df, "replicate": replicate}}, {"s": D}
    return loss, items


def gaussian_nll(theta):
    """The per-point Gaussian NLL with sigma_i = sd_abs + sd_rel * y_i, less the n/2 ln 2 pi constant."""
    tab = table(theta, T)[0].data
    sigma = tab[:, 2]
    return float(np.sum(np.log(sigma) + 0.5 * ((Y - tab[:, 1]) / sigma) ** 2))


def test_the_block_is_the_gaussian_nll_with_the_sigma_of_this_evaluation():
    loss, items = make()
    it, _ = items(THETA)
    assert loss.value(it, THETA) == pytest.approx(gaussian_nll(THETA), rel=1e-12)
    other = THETA * np.array([1, 1, 1, 2.0, 0.5])                      # a different noise: the loss moves although the prediction does not
    assert loss.value(items(other)[0], other) == pytest.approx(gaussian_nll(other), rel=1e-12)
    assert abs(gaussian_nll(THETA) - gaussian_nll(other)) > 1.0


def test_the_block_counts_every_point_and_costs_no_sigma():
    loss, items = make()
    it, _ = items(THETA)
    blocks = O.collect_loss_blocks(it, loss.groups, loss.replicates, NAMES, THETA, dict(zip(NAMES, THETA)))
    (v,) = blocks.values()
    assert v[1] == pytest.approx(len(T))
    assert O.effective_k(NAMES, blocks) == len(NAMES)                  # sd_abs and sd_rel are among the fitted parameters; no profiled sigma on top


def test_the_gradient_has_the_chain_through_sigma():
    """Including the derivatives with respect to the two noise parameters, which only reach the loss through the sigma column."""
    loss, items = make()
    it, dirs = items(THETA)
    f, g = loss.gradient(it, dirs, THETA)
    assert f == pytest.approx(gaussian_nll(THETA), rel=1e-12)
    fd = np.zeros(len(THETA))
    for k in range(len(THETA)):
        h = 1e-6 * THETA[k]
        up, dn = THETA.copy(), THETA.copy()
        up[k] += h
        dn[k] -= h
        fd[k] = (gaussian_nll(up) - gaussian_nll(dn)) / (2 * h)
    np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-7 * np.abs(fd).max())
    assert abs(g[3]) > 1e-3 and abs(g[4]) > 1e-3                      # the noise parameters are not left out


def test_data_weights_multiply_both_terms():
    w = np.linspace(0.5, 2.0, len(T))
    loss, items = make(extra={"weight_column": "w"})
    loss_w = LossGradient(loss.groups, loss.replicates, NAMES)
    it, dirs = items(THETA)
    it["s"]["data"]["s"]["w"] = w
    tab = table(THETA, T)[0].data
    expected = float(np.sum(w * (np.log(tab[:, 2]) + 0.5 * ((Y - tab[:, 1]) / tab[:, 2]) ** 2)))
    f, g = loss_w.gradient(it, dirs, THETA)
    assert f == pytest.approx(expected, rel=1e-12)
    fd = np.zeros(len(THETA))
    for k in range(len(THETA)):
        h = 1e-6 * THETA[k]
        up, dn = THETA.copy(), THETA.copy()
        up[k] += h
        dn[k] -= h
        fd[k] = (loss_w.value(items(up)[0] | {"s": {**items(up)[0]["s"], "data": it["s"]["data"]}}, up)
                 - loss_w.value(items(dn)[0] | {"s": {**items(dn)[0]["s"], "data": it["s"]["data"]}}, dn)) / (2 * h)
    np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-7 * np.abs(fd).max())


def test_a_loss_whose_sigma_moves_has_no_residual_form():
    loss, items = make()
    it, dirs = items(THETA)
    with pytest.raises(AnalyticGradientError, match="noise_variable"):
        loss.residual_jacobian(it, dirs, THETA)


def test_a_column_that_is_not_in_the_simulation_is_named():
    loss, items = make(columns=["time", "pred"])
    it, _ = items(THETA)
    with pytest.raises(ValueError, match="sigma_pred"):
        loss.value(it, THETA)


def test_a_sigma_that_is_not_positive_makes_the_loss_not_finite():
    loss, items = make()
    bad = THETA.copy()
    bad[3], bad[4] = -1.0, 0.0                                         # sigma = -1 everywhere
    with pytest.raises(AnalyticGradientError, match="not finite"):
        loss.value(items(bad)[0], bad)


def test_the_sigma_column_is_one_the_loss_reads():
    """AMICI is asked for it (and pruning keeps the parameters behind it)."""
    obs = [{"observed_variable": "pred", "noise_variable": "sigma_pred"}]
    groups = {"g": {"loss_elements": [{"simulation": "s", "loss_config": lambda rep: {"observables": obs}}]}}
    assert _loss_variables(groups, {"s": {}}, {}, "s") == {"pred", "sigma_pred"}

