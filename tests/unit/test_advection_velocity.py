"""Tests of the advection model's velocity modes (TODO-advection-model step 3).

In the aux mode the velocity is an auxiliary variable with the data-only equation
(uhat, u) = (uhat, u_ic(t)); the explicit RK stage substitution then gives every stage the
velocity at its own time. The tests check:

- velocity_mode: auto picks 'fixed' for steady velocities and 'aux' for time-dependent ones, and
  'fixed' with a time-dependent velocity is an error;
- the aux velocity of every RK4 stage equals the projected u_ic(t_n + c_i dt);
- the aux and fixed modes give the same step for a steady velocity (both are the same L2
  projection);
- a time-dependent velocity keeps the density totals exactly, and the diagnostics write the
  velocity at the output time;
- the discrete adjoint and the second-order adjoint through the aux velocity: gradient and
  Hessian-vector-product Taylor tests with respect to the initial state (direct solves, smooth
  upwind switch);
- get_max_wavespeed samples a time-dependent velocity over its period.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from firedrake import Constant, Function, assemble, dx, inner

from dimswe.logger import EmptyLogger
from dimswe.models import get_model
from dimswe.optimize_common import taylor_test
from dimswe.timestepping import get_timestepper
from tests.conftest import make_advection_parameters
from tests.gradient_helpers import (SOLVER_PARAMETERS, assert_repeatable, assert_taylor_convergence, flat,
                                    reduced_hessian_taylor_test, setup_problem)

QUANTITIES = [{'name': 'rho'}, {'name': 'phi', 'degree': 0},
              {'name': 'w', 'degree': 1, 'complex': 'grad-curl', 'index_set': ['y']}]


def parameters_for(ic='advection-deformation', n=4, order=1, ics=None, **model):
    """Advection parameters on the periodic unit square (deformation: a time-dependent velocity)."""
    ics = dict(ics or {})
    ics.setdefault('width', 0.3)
    ics.setdefault('period', 0.5)
    return make_advection_parameters(2, QUANTITIES, ic=ic, n=n, order=order, ics=ics, **model)


def initialized(parameters):
    """(model, timestepper, x0, x0_sub, t0) with direct solves and the initial state."""
    model = get_model(parameters, EmptyLogger())
    timestepper = get_timestepper(parameters, model, EmptyLogger(), SOLVER_PARAMETERS)
    x0, x0_sub, _ = model.get_full_var('x0', split_x_and_aux=True)
    t0 = model.get_t_var()
    model.initialize(x0_sub, t0)
    return SimpleNamespace(parameters=parameters, model=model, timestepper=timestepper, x0=x0, x0_sub=x0_sub, t0=t0)


@pytest.mark.parametrize("ic, mode", [('advection-translation', 'fixed'), ('advection-compression', 'fixed'),
                                      ('advection-deformation', 'aux')])
def test_auto_velocity_mode(ic, mode):
    """auto is 'fixed' for steady velocities and 'aux' for time-dependent ones (with the aux variable 'u')."""
    model = get_model(parameters_for(ic), EmptyLogger())
    assert model.velocity_mode == mode
    assert model.get_aux_var_list() == (['u'] if mode == 'aux' else [])
    assert model.has_aux() == (mode == 'aux')
    # the aux velocity belongs to the model terms only
    assert model.get_aux_var_list(terms=['hyperviscosity']) == []


def test_fixed_mode_with_time_dependent_velocity_is_an_error():
    """velocity_mode: fixed would freeze a time-dependent velocity at t0."""
    with pytest.raises(ValueError):
        get_model(parameters_for('advection-deformation', velocity_mode='fixed'), EmptyLogger())


def test_stage_velocities_are_the_projected_velocity_at_the_stage_times():
    """In the aux mode the stage-i aux value is the L2 projection of u_ic(t_n + c_i dt) (RK4)."""
    setup = initialized(parameters_for('advection-deformation'))
    model, timestepper = setup.model, setup.timestepper
    tn, dt = 0.13, 0.05
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    timestepper.take_forward_step(x1, x1_sub, setup.x0, tn, dt)
    expected = Function(model.dynamics.velocity_space)
    for i in range(timestepper.nstages):
        stage = timestepper.Fi[i][0][1].subfunctions[0]
        model.dynamics.project_velocity(tn + float(timestepper.c[i]) * dt, expected)
        size = assemble(inner(expected, expected) * dx)
        error = assemble(inner(stage - expected, stage - expected) * dx)
        assert size > 1e-4 and error < 1e-24 * size, (i, error, size)
    # the stage velocities differ: the velocity is time-dependent
    first, last = timestepper.Fi[0][0][1].subfunctions[0], timestepper.Fi[-1][0][1].subfunctions[0]
    assert assemble(inner(first - last, first - last) * dx) > 1e-8


def test_aux_and_fixed_modes_agree_for_a_steady_velocity():
    """For a steady velocity the aux and fixed modes give the same steps to round-off."""
    results = {}
    for mode in ('aux', 'fixed'):
        setup = initialized(parameters_for('advection-translation', velocity_mode=mode, ics={'direction': [1.0, 0.4]}))
        model = setup.model
        assert model.velocity_mode == mode
        x, x_sub, _ = model.get_full_var('x', split_x_and_aux=True)
        current = setup.x0
        for step in range(2):
            setup.timestepper.take_forward_step(x, x_sub, current, step * 0.02, 0.02)
            current[0].assign(x[0])
        results[mode] = flat(current[0])
    scale = np.max(np.abs(results['fixed']))
    assert np.max(np.abs(results['aux'] - results['fixed'])) < 1e-11 * scale


def test_time_dependent_velocity_conserves_density_and_writes_the_velocity(tmp_path):
    """run_model with the deformation flow: exact density total (LU), and the 'velocity' diagnostic at the output time."""
    setup = initialized(parameters_for('advection-deformation'))
    model = setup.model
    total = assemble(setup.x0_sub['rho'] * dx)
    x, x_sub, _ = model.get_full_var('x', split_x_and_aux=True)
    current = setup.x0
    t = Constant(0.0)
    for step in range(3):
        setup.timestepper.take_forward_step(x, x_sub, current, float(t), 0.03)
        current[0].assign(x[0])
        t.assign(float(t) + 0.03)
    after = current[0].subfunctions[model.get_x_var_list().index('rho')]
    assert abs(assemble(after * dx) - total) < 1e-12 * abs(total)
    # the diagnostics project the velocity at the current time
    model.create_diagnostics(x_sub, t, None)
    model.compute_diagnostics()
    expected = model.dynamics.project_velocity(t, Function(model.dynamics.velocity_space))
    velocity = model.get_diagnostics()['velocity']
    assert assemble(inner(velocity - expected, velocity - expected) * dx) < 1e-24


def test_run_model_with_aux_velocity(tmp_path):
    """run_model writes the aux velocity (output_aux_vars) and finite statistics for a time-dependent velocity."""
    import h5py
    from run_model import run_model
    parameters = parameters_for('advection-deformation')
    parameters['output'].update({'outfile_name': str(tmp_path / 'deformation'), 'output_aux_vars': True})
    model = run_model(parameters)
    with h5py.File(tmp_path / 'deformation.h5', 'r') as handle:
        for name in model.get_statistics_list():
            values = np.array(handle[name])
            if name.startswith('l2error_'):
                # the deformation's exact solution is only known at t0 (and t0 + T, not reached here)
                assert np.isfinite(values[0]) and np.all(np.isnan(values[1:])), name
            else:
                assert np.all(np.isfinite(values)), name


def test_max_wavespeed_samples_the_period():
    """A ramp amplitude has zero velocity at t0; get_max_wavespeed samples the period and finds it nonzero."""
    setup = initialized(parameters_for('advection-deformation'))
    speed = setup.model.get_max_wavespeed()
    # the deformation velocity has |u| up to about u0 = 1 at t0 and t0 + T
    assert 0.5 < speed < 2.0


# ---------------------------------------------------------------------------------------------
# Adjoint and second-order adjoint through the aux velocity
# ---------------------------------------------------------------------------------------------

def gradient_problem(nsteps):
    """A final-state L2 problem on the deformation flow (aux velocity), with the truth from the model itself."""
    parameters = parameters_for('advection-deformation', n=3, order=1)
    parameters['timestepping']['dt'] = 0.05
    return setup_problem(nsteps, parameters=parameters)


def test_ic_gradient_taylor_with_aux_velocity():
    """The adjoint gradient with respect to the initial state is exact through the aux velocity (2 steps).

    The advection is linear in the state, so the L2 misfit is quadratic and the Taylor remainder
    converges at rate 2 exactly.
    """
    setup = gradient_problem(2)
    assert setup.model.velocity_mode == 'aux'
    x0 = flat(setup.x0[0])
    direction = np.random.default_rng(50).standard_normal(x0.size)
    make_problem = lambda: setup.optimizer.reduced_problem(x0 * 1.01, opt_type='ics', coeffs0=None,
                                                           scaling_factors=np.abs(x0) + 1.0)
    _, remainders, rates = assert_repeatable(lambda: taylor_test(make_problem(), direction))
    print(remainders, rates)
    assert_taylor_convergence(rates)


def test_ic_hessp_taylor_with_aux_velocity():
    """The Hessian-vector product is exact through the aux velocity.

    The advection is linear in the state and the velocity does not depend on it, so the misfit is
    quadratic and the gradient linear: every Hessian Taylor remainder is at round-off relative to
    the gradient change (assert_taylor_convergence and assert_repeatable treat that as exact).
    """
    setup = gradient_problem(2)
    x0 = flat(setup.x0[0])
    direction = np.random.default_rng(51).standard_normal(x0.size)
    make_problem = lambda: setup.optimizer.reduced_problem(x0 * 1.01, opt_type='ics', coeffs0=None,
                                                           scaling_factors=np.abs(x0) + 1.0)
    _, remainders, rates, change = assert_repeatable(lambda: reduced_hessian_taylor_test(make_problem, direction))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
