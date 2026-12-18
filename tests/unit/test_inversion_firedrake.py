"""Tests of the DIMSWE backend of dimswe.inversion: the learned moist step reproduces main's
Euler(threewayphysics) child, and every product of the stepper is exact (finite differences,
transpose identities). A 6×6 order-3 mesh (tests/mtswe-h1-moist.cfg)."""

import numpy as np
import pytest

from dimswe.parameters import get_parameters, overall_solver_parameters

fb = pytest.importorskip("dimswe.inversion.backends.firedrake")
from dimswe.inversion.backends.closures import MoistClosure, Normalisation  # noqa: E402
from dimswe.timestepping import get_time_integrator, get_timestepper  # noqa: E402


def moist_parameters():
    """tests/mtswe-h1.cfg with the moist Euler child appended, dt = 100."""
    return get_parameters("tests/mtswe-h1-moist.cfg")


@pytest.fixture(scope="module")
def case():
    return fb.build_case(moist_parameters())


@pytest.fixture(scope="module")
def stepper(case):
    k = fb.moist_constants(case)
    return fb.SplitStepper(case, MoistClosure("analytic", k))


def _main_step(case, integrator, x):
    """One step of a main integrator on a flat array."""
    xn = case.model.get_full_var("t_xn", split_x_and_aux=True)
    xnp1 = case.model.get_full_var("t_xnp1", split_x_and_aux=True)
    fb._set(xn[0][0], x)
    integrator.reset_internal_vars()
    integrator.take_forward_step(xnp1[0], xnp1[1], xn[0], case.t0, case.dt)
    return fb._flat(xnp1[0][0])


def _perturbation(stepper, x, rng, rel=1e-3):
    """A perturbation scaled per field to the field's magnitude."""
    d = np.zeros_like(x)
    for s in stepper.space.slices.values():
        d[s] = rel * max(np.abs(x[s]).max(), 1e-12) * rng.standard_normal(s.stop - s.start)
    return d


def test_analytic_moist_step_matches_main(case, stepper):
    """The carrier form of the moist child with the analytical closure is main's Euler child."""
    y = stepper.prefix.step(case.x0, 0)
    euler = get_time_integrator("Euler", None, overall_solver_parameters)(
        case.model, case.logger, overall_solver_parameters, terms=["threewayphysics"])
    ref = _main_step(case, euler, y)
    mine = stepper.moist.step(y, stepper.theta)
    for f, s in stepper.space.slices.items():
        scale = max(np.abs(ref[s] - y[s]).max(), 1e-300)
        assert np.abs(mine[s] - ref[s]).max() <= 1e-10 * scale + 1e-13 * np.abs(ref[s]).max(), f


def test_split_step_matches_main_lie_split(case, stepper):
    ref = _main_step(case, get_timestepper(case.parameters, case.model, case.logger, overall_solver_parameters),
                     case.x0)
    np.testing.assert_allclose(stepper.step(case.x0, 0), ref, rtol=1e-11, atol=1e-11 * np.abs(ref).max())


def test_prefix_products(case, stepper):
    """P's tangent against central differences, its adjoint by the transpose identity."""
    rng = np.random.default_rng(0)
    x = case.x0
    dx, lam = _perturbation(stepper, x, rng), rng.standard_normal(x.size)
    _, lin = stepper.prefix.linearise(x, 0)
    jv = lin.jvp(dx)
    eps = 1e-2
    fd = (stepper.prefix.step(x + eps * dx, 0) - stepper.prefix.step(x - eps * dx, 0)) / (2 * eps)
    assert np.linalg.norm(jv - fd) <= 1e-6 * np.linalg.norm(fd)
    assert lam @ jv == pytest.approx(lin.vjp(lam) @ dx, rel=1e-10)


@pytest.mark.parametrize("setup", ["A", "B", "C"])
def test_learned_step_products(case, setup):
    """Φ_θ = M_θ ∘ P: state and parameter tangents against differences, adjoints by transposition."""
    rng = np.random.default_rng(1)
    k = fb.moist_constants(case)
    probe = fb.SplitStepper(case, MoistClosure("analytic", k))
    F = probe.moist.maps.features(case.x0)
    n_out = {"A": 1, "B": 2, "C": 4}[setup]
    cl = MoistClosure(setup, k, normalisation=Normalisation.fit(F, [1e-7] * n_out))
    st = fb.SplitStepper(case, cl)
    st.theta = cl.init_params(rng)
    x = case.x0
    dx, lam = _perturbation(st, x, rng), rng.standard_normal(x.size)
    dth = rng.standard_normal(st.theta.size)
    _, lin = st.linearise(x, 0)
    eps = 1e-2
    jv = lin.jvp(dx)
    fd = (st.step(x + eps * dx, 0) - st.step(x - eps * dx, 0)) / (2 * eps)
    assert np.linalg.norm(jv - fd) <= 1e-6 * np.linalg.norm(fd)
    assert lam @ jv == pytest.approx(lin.vjp(lam) @ dx, rel=1e-10)
    th = st.theta.copy()
    et = 1e-3          # the θ-increment is small against the states: a larger step limits cancellation
    st.theta = th + et * dth
    fp = st.step(x, 0)
    st.theta = th - et * dth
    fm = st.step(x, 0)
    st.theta = th
    jt = lin.jvp_theta(dth)
    fdt = (fp - fm) / (2 * et)
    assert np.linalg.norm(jt - fdt) <= 1e-4 * np.linalg.norm(fdt)
    assert lam @ jt == pytest.approx(lin.vjp_theta(lam) @ dth, rel=1e-10)


def test_hyperviscosity_rate_is_a_damping_with_exact_transpose(case, stepper):
    """hΛ = C' − I of the hyperviscosity child: transpose identity, and it damps (qᵀ M hΛ q ≤ 0)."""
    rng = np.random.default_rng(2)
    rate = fb.ChildRate(case, stepper.space, case.x0)
    q, g = _perturbation(stepper, case.x0, rng), rng.standard_normal(case.x0.size)
    Lq = rate.apply(q)
    assert g @ Lq == pytest.approx(rate.adjoint(g) @ q, rel=1e-10)
    assert q @ stepper.space.mass(Lq) <= 1e-12 * abs(q @ stepper.space.mass(q))
