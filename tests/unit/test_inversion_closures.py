"""Derivative tests of the pointwise moist closures (numpy only)."""

import numpy as np
import pytest

from dimswe.inversion.backends.closures import (MLP, MoistClosure, MoistConstants, Normalisation, analytic_rates)

K = MoistConstants(g=9.80616, q0=0.002, H0=750.0, L=10.0, gamma_r=0.001, qprecip=1e-4, dt=100.0)


def _features(rng, nq=200):
    """Physically plausible nodes: h ≈ 750, s ≈ g (q_sat ≈ q0), vapour around saturation, some cloud."""
    h = 700 + 100 * rng.random(nq)
    S = h * K.g * (1 + 0.01 * rng.standard_normal(nq))
    qsat = K.q0 * K.H0 / h * np.exp(20 * (1 - S / h / K.g))
    Qv = h * qsat * (1 + 0.1 * rng.standard_normal(nq))
    Qc = h * np.abs(3e-4 * rng.standard_normal(nq))
    B = 10 * rng.random(nq)
    return np.stack([h, S, Qv, Qc, B], axis=1)


def _fd(f, x, d, eps):
    return (f(x + eps * d) - f(x - eps * d)) / (2 * eps)


def test_analytic_rate_gradients():
    rng = np.random.default_rng(1)
    F = _features(rng)
    dF = F * 1e-3 * rng.standard_normal(F.shape)
    A, R, dA, dR = analytic_rates(F, K, want_jac=True)
    eps = 1e-4
    fdA = _fd(lambda x: analytic_rates(x, K)[0], F, dF, eps)
    fdR = _fd(lambda x: analytic_rates(x, K)[1], F, dF, eps)
    # random nodes are a.s. away from the kinks at this step size
    np.testing.assert_allclose(np.einsum("qi,qi->q", dA, dF), fdA, rtol=1e-5, atol=1e-14)
    np.testing.assert_allclose(np.einsum("qi,qi->q", dR, dF), fdR, rtol=1e-5, atol=1e-14)


def test_mlp_derivatives():
    rng = np.random.default_rng(2)
    net = MLP((5, 8, 7, 3), "silu")
    th = net.init(rng)
    X = rng.standard_normal((20, 5))
    dX, dth, Yb = rng.standard_normal(X.shape), rng.standard_normal(th.size), rng.standard_normal((20, 3))
    y, cache = net.forward(th, X)
    eps = 1e-6
    np.testing.assert_allclose(net.jvp(th, cache, dX=dX), _fd(lambda x: net.forward(th, x)[0], X, dX, eps), rtol=1e-6)
    np.testing.assert_allclose(net.jvp(th, cache, dtheta=dth), _fd(lambda t: net.forward(t, X)[0], th, dth, eps),
                               rtol=1e-6)
    gx, gth = net.vjp(th, cache, Yb)
    assert np.sum(Yb * net.jvp(th, cache, dX=dX)) == pytest.approx(np.sum(gx * dX))
    assert np.sum(Yb * net.jvp(th, cache, dtheta=dth)) == pytest.approx(gth @ dth)


@pytest.mark.parametrize("setup", ["A", "B", "C", "analytic"])
def test_closure_products(setup):
    """jvp/jvp_theta against differences; vjp/vjp_theta are their transposes."""
    rng = np.random.default_rng(3)
    F = _features(rng)
    norm = Normalisation.fit(F, out_rms=[1e-7] * (4 if setup == "C" else 2 if setup == "B" else 1))
    cl = MoistClosure(setup, K, normalisation=norm)
    th = cl.init_params(rng)
    lin = cl.linearise(th, F)
    dF = F * 1e-3 * rng.standard_normal(F.shape)
    dF[:, 4] = 0.0
    Gb = rng.standard_normal(lin.G.shape)
    eps = 1e-4
    fd = _fd(lambda x: cl.sources(th, x), F, dF, eps)
    jv = lin.jvp(dF)
    scale = np.abs(fd).max()
    assert np.abs(jv - fd).max() <= 1e-5 * scale + 1e-20
    assert np.sum(Gb * jv) == pytest.approx(np.sum(lin.vjp(Gb) * dF), rel=1e-10)
    if setup != "analytic":
        dth = rng.standard_normal(th.size)
        fdt = _fd(lambda t: cl.sources(t, F), th, dth, 1e-6)
        jt = lin.jvp_theta(dth)
        assert np.abs(jt - fdt).max() <= 1e-6 * np.abs(fdt).max()
        assert np.sum(Gb * jt) == pytest.approx(lin.vjp_theta(Gb) @ dth, rel=1e-10)


def test_setup_a_and_b_conserve_water():
    rng = np.random.default_rng(4)
    F = _features(rng)
    for setup in ("A", "B", "analytic"):
        cl = MoistClosure(setup, K)
        G = cl.sources(cl.init_params(rng), F)
        np.testing.assert_allclose(G[:, 1] + G[:, 2] + G[:, 3], 0.0, atol=1e-12 * np.abs(G).max())
        np.testing.assert_allclose(G[:, 0] - K.beta2 * G[:, 1], 0.0, atol=1e-12 * np.abs(G).max())
