"""Tests of the advection model's workflow integration (TODO-advection-model step 7).

- workflows.common: the model-aware vector rule and the fixed/reference fields (the advection
  velocity, *_exact, *_error) excluded from error tables and default plots;
- workflows/advection_convergence.py: the built-in cases, the CFL time step, the refinement
  parameters and the final-error reader; a two-level sweep of the 2D translation writes a summary
  in the elliptic layout with observed rates at least the spatial order, which plot_convergence
  plots;
- plot_convergence on an advection summary (generated series styles, expected-rate lines);
- IC-parameter optimization: the gradient with respect to the profile centre offsets (cx, cy) is
  exact (Taylor test through ParametricInitialCondition), as the optimize_advection_ic example
  needs.
"""
import math
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import make_advection_parameters


def test_common_vector_and_fixed_field_rules():
    """The model's vector names drive is_vector_quantity; the advection data/reference fields are fixed fields."""
    from types import SimpleNamespace
    from workflows.common import VECTOR_VARIABLES, is_fixed_field, is_vector_quantity, vector_names_for
    advection = SimpleNamespace(get_vector_variable_names=lambda: ['wc', 'velocity'])
    names = vector_names_for(advection)
    assert names == {'wc', 'velocity'}
    assert is_vector_quantity('wc', names) and not is_vector_quantity('v', names)
    assert vector_names_for(SimpleNamespace()) == set(VECTOR_VARIABLES)
    assert is_vector_quantity('v') and not is_vector_quantity('wc')       # the shallow-water default
    for name in ('coriolis', 'bottom_topography', 'velocity', 'div_velocity', 'rho_exact', 'rho_error'):
        assert is_fixed_field(name), name
    for name in ('rho', 'v', 'h', 'q', 'rho_cellmean'):
        assert not is_fixed_field(name), name


def test_time_steps_and_cases():
    """The CFL time step reaches the final time; every built-in case builds a valid advection cfg."""
    from workflows.advection_convergence import CASES, apply_case, time_steps
    nsteps, dt = time_steps(16, 0.2, 1.0, 0.2)
    assert nsteps == 16 and math.isclose(nsteps * dt, 0.2) and dt * 1.0 * 16 <= 0.2 + 1e-12
    nsteps32, _ = time_steps(32, 0.2, 1.0, 0.2)
    assert nsteps32 == 2 * nsteps
    with pytest.raises(ValueError):
        time_steps(8, 0.0, 1.0, 0.2)
    template = make_advection_parameters(2)
    from dimswe.advection_config import AdvectionConfig
    for case in CASES:
        parameters = apply_case(template, case)
        dim = CASES[case]['dim']
        assert parameters['model']['type'] == 'advection'
        assert parameters['mesh']['type'].endswith('-periodic') == CASES[case]['periodic']
        AdvectionConfig.from_parameters(parameters, dim)       # valid quantities
    assert template['initial-conditions']['name'] == 'advection-translation'      # not modified


def test_refinement_parameters_and_expected_rates(tmp_path):
    """Every run gets the CFL time step, statistics at the first and last step, and its output path."""
    from workflows.advection_convergence import advection_refinement_parameters, apply_case, expected_rates
    template = apply_case(make_advection_parameters(2), 'rotation-2d')
    parameters = advection_refinement_parameters(template, 16, {'spatial-discretization.order': 1},
                                                 tmp_path / 'nx16', final_time=0.1, speed=4.0, cfl=0.2)
    timestepping = parameters['timestepping']
    assert math.isclose(timestepping['num_steps'] * timestepping['dt'], 0.1)
    assert 4.0 * timestepping['dt'] * 16 <= 0.2 + 1e-12
    assert parameters['output']['stat_freq'] == parameters['output']['output_freq'] == timestepping['num_steps']
    assert parameters['output']['outfile_name'] == str(tmp_path / 'nx16' / 'sim')
    assert parameters['mesh']['nx'] == parameters['mesh']['ny'] == 16
    assert expected_rates(parameters) == {name: 1 for name in ('rho', 'phi', 'wc', 'wd', 'm')}


def test_read_final_errors(tmp_path):
    """The last finite sample of every l2error_* dataset (NaN samples skipped); other datasets ignored."""
    import h5py
    from workflows.advection_convergence import read_final_errors
    path = tmp_path / 'sim.h5'
    with h5py.File(path, 'w') as handle:
        handle['l2error_rho'] = np.array([0.0, 0.2, 0.1])
        handle['l2error_phi'] = np.array([0.0, np.nan, 0.3, np.nan])
        handle['energy_rho'] = np.array([1.0, 1.0])
    assert read_final_errors(path) == {'l2error_rho': 0.1, 'l2error_phi': 0.3}


def test_plot_convergence_of_an_advection_summary(tmp_path):
    """plot_convergence plots l2error_* series (generated styles) with the summary's expected rates."""
    import matplotlib
    matplotlib.use('Agg')
    from dimswe.plotting.plot_elliptic import convergence_series, plot_convergence, summary_expected_rates
    rows = [{'nx': n, 'l2error_rho': n ** -2.0, 'l2error_wc': 2 * n ** -2.0, 'energy_rho': 1.0} for n in (8, 16, 32)]
    summary = {'advection': {'case': 'rotation-2d', 'expected_rates': {'rho': 2, 'wc': 2}},
               'spatial-discretization': {'order': 2}, 'rows': rows}
    assert list(convergence_series(rows)) == ['l2error_rho', 'l2error_wc']
    assert summary_expected_rates(summary, {'l2error_rho', 'l2error_wc'}) == {'l2error_rho': 2, 'l2error_wc': 2}
    path = plot_convergence(summary, tmp_path / 'convergence.png')
    assert path.exists() and path.stat().st_size > 0


@pytest.mark.slow
def test_translation_convergence_sweep(tmp_path):
    """A two-level sweep of the periodic 2D translation reaches rates of at least the order (minus a margin).

    The summary has the elliptic layout (rows with nx, l2error_* and rate_l2error_*), and
    plot_convergence plots it.
    """
    import matplotlib
    matplotlib.use('Agg')
    from workflows.advection_convergence import apply_case, case_settings, run_sweep
    template = apply_case(make_advection_parameters(2), 'translation-2d')
    template['spatial-discretization'].update({'order': 1, 'upwind_switch': 'tanh', 'alpha_s': 1.0})
    final_time, speed = case_settings(template, 'translation-2d', 0.1)
    rows = run_sweep(template, [8, 16], {}, tmp_path / 'sweep', final_time, speed, cfl=0.2, case='translation-2d')
    assert [row['nx'] for row in rows] == [8, 16]
    fine = rows[-1]
    for name in ('rho', 'phi', 'wc', 'wd', 'm'):
        rate = fine['rate_l2error_' + name]
        assert rate is not None and rate > 1.0 - 0.3, (name, rate)
    assert (tmp_path / 'sweep' / 'summary.yaml').exists() and (tmp_path / 'sweep' / 'convergence.png').exists()


def test_ic_parameter_gradient_of_the_profile_centre():
    """The reduced gradient with respect to the centre offsets (cx, cy) is exact (Taylor rate 2).

    This is the gradient the optimize_advection_ic example needs: the profile parameters stay
    symbolic in the initial condition, so ParametricInitialCondition differentiates them.
    """
    from dimswe.optimize_common import ParametricInitialCondition, taylor_test
    from tests.gradient_helpers import assert_taylor_convergence, setup_problem
    parameters = make_advection_parameters(2, [{'name': 'rho'}, {'name': 'phi', 'degree': 0}], n=6, order=1,
                                           ics={'width': 0.3, 'cx': 0.0, 'cy': 0.0, 'direction': [1.0, 0.4]})
    parameters['timestepping']['dt'] = 0.02
    setup = setup_problem(2, parameters=parameters)
    ic_map = ParametricInitialCondition(setup.model, setup.parameters, ['cx', 'cy'])
    params = ic_map.get_initial_values(setup.parameters) + np.array([0.02, -0.01])
    make_problem = lambda: setup.optimizer.reduced_problem(params, opt_type='ic-params', coeffs0=None,
                                                           ic_map=ic_map, scaling_factors=np.array([0.05, 0.05]))
    _, remainders, rates = taylor_test(make_problem(), np.array([1.0, -0.5]))
    print(remainders, rates)
    assert_taylor_convergence(rates)
