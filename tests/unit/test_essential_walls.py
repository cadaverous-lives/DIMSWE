"""Model-level tests of the essential CF walls and the CF q variant (TODO-diff-forms step 8).

tests/tswe-cf-walls.cfg is thermal shallow water (CF) in a unit box, periodic in y, with essential
walls on the x faces and the density wave as initial condition (no normal velocity on the walls).
The walls are v . n = 0 and F . n = 0, homogeneous DirichletBCs in the stage solves (v) and in the
aux solves (F). tests/tswe-cf-q-walls.cfg is the same model with the q variant (upwind_v: false),
whose aux equation (qhat, h q) = (d v, qhat) + (qhat, f) has a state-dependent left-hand side.

The tests check, for both cfgs:

- the model has the walls and the initial state satisfies v . n = 0 exactly;
- a forward step keeps v . n = 0 and F . n = 0 on the walls, conserves mass exactly and energy to
  the time-integration error;
- the discrete adjoint and the second-order adjoint: gradient and Hessian-vector-product Taylor
  tests with respect to the full initial state, and per-step tangent-linear and second-order
  adjoint Taylor tests (the first Taylor tests of an aux variable with a state-dependent
  left-hand side, which the general aux-adjoint fix of timestepping.py differentiates).

For the q variant, the q of the aux solve also equals the PV diagnostic, and its state-dependent
aux operator is reassembled on every solve instead of being factored once.
"""
import numpy as np
import pytest
from firedrake import FacetNormal, assemble, dx, inner

from dimswe.dg_forms import normal_component
from dimswe.optimize_common import taylor_test
from dimswe.timestepping import RK4
from tests.gradient_helpers import (SOLVER_PARAMETERS, assert_repeatable, assert_taylor_convergence, build_model,
                                    convergence_rates, flat, random_direction, reduced_hessian_taylor_test,
                                    setup_problem)

WALLS_CFG = 'tests/tswe-cf-walls.cfg'
Q_WALLS_CFG = 'tests/tswe-cf-q-walls.cfg'
CFGS = [WALLS_CFG, Q_WALLS_CFG]
EPS_LIST = list(1e-2 * 0.5 ** np.arange(0, 6))


def cfg_id(cfg):
    """Readable pytest id of a cfg."""
    return 'q-walls' if cfg == Q_WALLS_CFG else 'walls'


def wall_flux(model, field):
    """int_walls (field . n)^2 ds over the essential faces."""
    n = FacetNormal(model.mesh)
    return assemble(normal_component(field, n) ** 2 * model.boundary.essential_measure)


def x_parts(model, x):
    """Dict name -> sub-function of the x part of a full variable x."""
    return {name: x[0].subfunctions[i] for i, name in enumerate(model.dynamics.xvarlist)}


def aux_parts(model, x):
    """Dict name -> sub-function of the aux part of a full variable x."""
    # the aux space is ordered as dynamics.auxvarlist (forcing terms first), which can differ from
    # the order of get_aux_var_list
    return {name: x[1].subfunctions[i] for i, name in enumerate(model.dynamics.auxvarlist)}


@pytest.mark.parametrize('cfg', CFGS, ids=cfg_id)
def test_walls_model_setup(cfg):
    """The cfg gives a CF model with essential walls, wall BCs for v and F, and v . n = 0 initially."""
    setup = build_model(cfg)
    model = setup.model
    assert model.boundary is not None and model.boundary.has_essential and not model.boundary.has_natural
    assert [face.name for face in model.boundary.essential_faces] == ['left', 'right']
    assert len(model.get_essential_bcs()) == 2 and len(model.get_essential_aux_bcs()) == 2
    assert ('q' in model.get_aux_var_list()) == (cfg == Q_WALLS_CFG)
    assert wall_flux(model, x_parts(model, setup.x0)['v']) < 1e-28


@pytest.mark.parametrize('cfg', CFGS, ids=cfg_id)
def test_forward_step_keeps_walls_and_conserves_mass_and_energy(cfg):
    """One LU forward step: v . n = 0 and F . n = 0 on the walls, exact mass, energy to RK4 accuracy.

    The semi-discrete energy is conserved exactly with walls; RK4 adds a relative error of about
    (omega dt)^6 per step (about 1e-7 here), hence the 1e-6 tolerance.
    """
    setup = build_model(cfg)
    model = setup.model
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, setup.x0, setup.t0, setup.dt)
    x0_sub = x_parts(model, setup.x0)
    assert wall_flux(model, x1_sub['v']) < 1e-28
    # the aux F of the last stage (the aux part written by the step) has no normal flux
    assert wall_flux(model, x1_sub['F']) < 1e-28
    for name in ('h', 'S'):
        before, after = assemble(x0_sub[name] * dx), assemble(x1_sub[name] * dx)
        assert abs(after - before) < 1e-12 * abs(before), name
    hamiltonian = model.dynamics.hamiltonian
    energy_before = assemble(hamiltonian.compute_total_energy(x0_sub) * dx)
    energy_after = assemble(hamiltonian.compute_total_energy(x1_sub) * dx)
    assert abs(energy_after - energy_before) < 1e-6 * abs(energy_before), (energy_before, energy_after)
    assert np.max(np.abs(x1_sub['v'].dat.data_ro - x0_sub['v'].dat.data_ro)) > 0.0   # the flow evolves


def test_q_variant_matches_the_pv_diagnostic():
    """The q of the q-variant aux solve equals the PV diagnostic (zeta + f) / h, with its wall term.

    Both solve (qhat, h q) = (v, delta qhat) + int_walls B_1(v, qhat) + (qhat, f) (2D, CG q), but
    in separate code (the bracket's compute_q_expressions and the diagnostics). The weak d v is
    not the cellwise curl2D of the H(div) velocity, whose tangential part jumps across facets.
    """
    from dimswe.diagnostics import AdvDensDiagnostics_CF
    setup = build_model(Q_WALLS_CFG)
    model = setup.model
    integrator = setup.timestepper
    integrator.reset_internal_vars()
    integrator.t.assign(setup.t0)
    integrator.dt.assign(setup.dt)
    integrator.xk[0].assign(setup.x0[0])
    integrator.auxsolvers[0].solve()       # stage 0: the state is x0 itself
    q = aux_parts(model, integrator.Fi[0][0])['q']
    dynamics = model.dynamics
    diagnostics = AdvDensDiagnostics_CF(model.spaces, dynamics.hamiltonian, dynamics.vars, model.initcond, 2,
                                        boundary=model.boundary)
    diagnostics.initialize(model.initcond.get_value(model.mesh, setup.t0))
    diagnostics.create_diagnostics(x_parts(model, setup.x0), setup.t0, None)
    diagnostics.compute_diagnostics()
    reference = diagnostics.vars['q']
    size = assemble(inner(reference, reference) * dx)
    assert size > 1e-6
    # the diagnostics solve iteratively (CG), hence the tolerance
    error = assemble(inner(q - reference, q - reference) * dx)
    assert error < 1e-10 * size, (error, size)


@pytest.mark.parametrize('cfg', CFGS, ids=cfg_id)
def test_ic_gradient_taylor_with_walls(cfg):
    """The adjoint gradient with respect to the full initial state is exact with walls (2 steps)."""
    setup = setup_problem(2, cfg=cfg)
    x0 = flat(setup.x0[0])
    direction = np.random.default_rng(40).standard_normal(x0.size)
    make_problem = lambda: setup.optimizer.reduced_problem(x0 * 1.01, opt_type='ics', coeffs0=None,
                                                           scaling_factors=np.abs(x0) + 1.0)
    _, remainders, rates = assert_repeatable(lambda: taylor_test(make_problem(), direction))
    print(cfg, remainders, rates)
    assert_taylor_convergence(rates)


@pytest.mark.parametrize('cfg', CFGS, ids=cfg_id)
def test_ic_hessp_taylor_with_walls(cfg):
    """The forward-over-adjoint Hessian-vector product is exact with walls (2 steps)."""
    setup = setup_problem(2, cfg=cfg)
    x0 = flat(setup.x0[0])
    direction = np.random.default_rng(41).standard_normal(x0.size)
    make_problem = lambda: setup.optimizer.reduced_problem(x0 * 1.01, opt_type='ics', coeffs0=None,
                                                           scaling_factors=np.abs(x0) + 1.0)
    _, remainders, rates, change = assert_repeatable(lambda: reduced_hessian_taylor_test(make_problem, direction))
    print(cfg, remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


def remainders_for(evaluate, base, derivative):
    """Return (remainders, rates, change) for |evaluate(eps) - base - eps*derivative| over EPS_LIST."""
    remainders = []
    change = 0.0
    for eps in EPS_LIST:
        value = evaluate(eps)
        remainders.append(float(np.linalg.norm(value - base - eps * derivative)))
        change = max(change, float(np.linalg.norm(value - base)))
    return np.array(remainders), convergence_rates(EPS_LIST, remainders), change


@pytest.mark.parametrize('cfg', CFGS, ids=cfg_id)
def test_tangent_step_taylor_with_walls(cfg):
    """take_tangent_step is the derivative of take_forward_step with walls (and the q aux variable)."""
    setup = build_model(cfg)
    model = setup.model
    integrator = setup.timestepper
    w, _, _ = model.get_full_var('w_direction', split_x_and_aux=True)
    random_direction(w[0], base=setup.x0[0], seed=1)
    x_pert, _, _ = model.get_full_var('x_pert', split_x_and_aux=True)
    xnp1, xnp1_sub, _ = model.get_full_var('xnp1', split_x_and_aux=True)
    wnp1, _, _ = model.get_full_var('wnp1', split_x_and_aux=True)

    def forward(eps):
        """x-part of N(x0 + eps*w)."""
        x_pert[0].assign(setup.x0[0] + float(eps) * w[0])
        x_pert[1].assign(setup.x0[1])
        integrator.reset_internal_vars()
        integrator.take_forward_step(xnp1, xnp1_sub, x_pert, setup.t0, setup.dt)
        return flat(xnp1[0])

    x1 = forward(0.0)
    integrator.reset_internal_vars()
    integrator.take_tangent_step(wnp1, w, x_pert, setup.t0, setup.dt)
    tangent = flat(wnp1[0])
    assert np.any(tangent != 0)
    remainders, rates, change = remainders_for(forward, x1, tangent)
    print(cfg, remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


@pytest.mark.parametrize('cfg', CFGS, ids=cfg_id)
def test_second_order_adjoint_step_taylor_with_walls(cfg):
    """The second-order adjoint step is the derivative of the adjoint step with walls (and the q aux variable)."""
    setup = build_model(cfg)
    model = setup.model
    integrator = RK4(model, setup.logger, SOLVER_PARAMETERS)
    w, _, _ = model.get_full_var('w_direction', split_x_and_aux=True)
    lam, _, _ = model.get_x_var('lam_base')
    lam_dot, _, _ = model.get_x_var('lam_direction')
    random_direction(lam, base=setup.x0[0], seed=3)
    random_direction(w[0], base=setup.x0[0], seed=1)
    random_direction(lam_dot, base=lam, seed=4)
    t1 = model.get_t_var()
    t1.assign(setup.t0 + setup.dt)
    x_pert, _, _ = model.get_full_var('x_pert', split_x_and_aux=True)
    lam_pert, _, _ = model.get_x_var('lam_pert')
    delta_lambda, _, _ = model.get_x_var('delta_lambda_out')
    delta_lambda_dot, _, _ = model.get_x_var('delta_lambda_dot_out')

    def first_order(eps):
        """take_adjoint_step's dual increment at (x0 + eps*w, lam + eps*lam_dot)."""
        x_pert[0].assign(setup.x0[0] + float(eps) * w[0])
        lam_pert.assign(lam + float(eps) * lam_dot)
        integrator.reset_internal_vars()
        delta_lambda_rhs, _ = integrator.take_adjoint_step(None, delta_lambda, lam_pert, x_pert, t1, setup.dt)
        return np.asarray(delta_lambda_rhs).copy()

    base = first_order(0.0)
    integrator.reset_internal_vars()
    outputs = integrator.take_second_order_adjoint_step(delta_lambda, delta_lambda_dot, lam_pert, lam_dot, x_pert, w,
                                                        t1, setup.dt)
    delta_lambda_rhs, _, delta_lambda_dot_rhs, _ = outputs
    assert np.allclose(delta_lambda_rhs, base, rtol=1e-10, atol=1e-10 * np.max(np.abs(base)))
    assert np.any(delta_lambda_dot_rhs != 0)
    remainders, rates, change = remainders_for(first_order, base, delta_lambda_dot_rhs)
    print(cfg, remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)


def test_state_dependent_aux_operator_is_reassembled():
    """The q-variant aux operator depends on the state: its solves are not factored once (no shared MassSolver).

    The F aux operator of the plain wall cfg is a constant mass matrix and keeps the mass path.
    """
    q_setup = build_model(Q_WALLS_CFG)
    q_setup.timestepper.take_forward_step(*q_setup.model.get_full_var('x1', split_x_and_aux=True)[:2], q_setup.x0,
                                          q_setup.t0, q_setup.dt)
    for name in ('aux0', 'muaux0'):
        solver = q_setup.timestepper._stage_solvers[name]
        assert solver.strategy == 'reference' and solver.mass_solver is None, name
        assert 'state-dependent' in solver.fallback_reason
    plain = build_model(WALLS_CFG)
    plain.timestepper.take_forward_step(*plain.model.get_full_var('x1', split_x_and_aux=True)[:2], plain.x0,
                                        plain.t0, plain.dt)
    assert plain.timestepper._stage_solvers['aux0'].strategy == 'mass'
