"""Tests for the learned thermal shallow-water Hamiltonians (plans/jax-nn-plan.md section 4).

- Configuration, name handling and model wiring (any Firedrake).
- An analytic metriplectic baseline: the initial-state gradient of the metriplectic CF and LP
  models, which the learned Hamiltonians are built on (any Firedrake).
- The learned Hamiltonians (Firedrake main; skipped elsewhere with the reason):
  - the residual architecture starts exactly at the analytic model;
  - the projected B_h, B_S and the flux are the discrete variational derivatives of the discrete
    energy (the learned parts on the point-space measure), which is what keeps energy conserved
    by the brackets;
  - the flux (F or u) never contains a network: the kinetic energy is not learned;
  - the energy statistics (total energy and the modelled energy part);
  - weights files;
  - Taylor tests of the gradient in [residual_scale, weights], and of the Hessian-vector product
    (with symmetry), weights alone and without coefficients included;
  - a "JAX-analytic" energy (hS/2, or hS/2 + S b, written in JAX and evaluated by the learned
    Hamiltonian's operators) gives the analytic Hamiltonian's functional derivatives, energy and
    trajectory to round-off, for both brackets and both energy parts;
  - the energy drift of a short RK4 run with a learned energy shrinks when dt is halved, with
    production upwinding (the semi-discrete system conserves it, so the drift is time error).
- ICNN densities are convex in (h, S) (JAX only).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

pytest.importorskip("firedrake")

from firedrake import Function, SpatialCoordinate, TestFunction, assemble, cos, derivative, inner, pi, sin  # noqa: E402
from ufl.algorithms.analysis import extract_type  # noqa: E402
from ufl.core.external_operator import ExternalOperator  # noqa: E402

from dimswe.hamiltonians import ThermalShallowWater_Hamiltonian_CF, ThermalShallowWater_Hamiltonian_LP  # noqa: E402
from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from dimswe.models import AdvDensH1Model, split_hamiltonian_name  # noqa: E402
from dimswe.neural_hamiltonians import parse_neural_hamiltonian_config  # noqa: E402
from dimswe.numpy_helpers import copy_function_values  # noqa: E402
from dimswe.optimize_common import create_states, compute_states, taylor_test  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402
from dimswe.statistics import AdvDensStatistics  # noqa: E402
from tests.gradient_helpers import (  # noqa: E402
    assert_repeatable,
    assert_taylor_convergence,
    build_model,
    flat,
    hessian_taylor_test,
    reduced_taylor_test,
    setup_problem,
)

_PROBLEMS = learned_components_problems()
needs_learned_components = pytest.mark.skipif(
    bool(_PROBLEMS), reason="learned components unsupported here: "
    + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))

BASE_CFGS = {'cf': 'tests/mtswe-cf.cfg', 'lp': 'tests/mtswe-lp.cfg'}
H0, G = 750.0, 9.80616  # DoubleVortex


def write_cfg(tmp_path, bracket='cf', hamiltonian='tswe-nn', block=None, num_steps=3, name=None, dt=None,
              alpha_s=None):
    """Write a metriplectic double-vortex cfg (from tests/mtswe-{cf,lp}.cfg) and return its path.

    Args:
        bracket: 'cf' or 'lp'.
        hamiltonian: model.hamiltonian ('tswe', 'tswe-nn', 'mtswe-nn', ...).
        block: the neural_hamiltonian block (omitted when None).
        num_steps: timestepping.num_steps.
        name: file name (default from the other arguments).
        dt: timestepping.dt (default: the base cfg's).
        alpha_s: spatial-discretization.alpha_s, the facet upwinding weight (default: the base
            cfg's 1, full upwinding; 0 is centered).
    """
    with open(BASE_CFGS[bracket]) as handle:
        parameters = yaml.safe_load(handle)
    parameters['model']['hamiltonian'] = hamiltonian
    parameters['timestepping']['num_steps'] = num_steps
    if dt is not None:
        parameters['timestepping']['dt'] = dt
    if alpha_s is not None:
        parameters['spatial-discretization']['alpha_s'] = alpha_s
    if block is not None:
        parameters['neural_hamiltonian'] = dict(block)
    path = tmp_path / (name or f"{hamiltonian}-{bracket}.cfg")
    path.write_text(yaml.safe_dump(parameters), encoding="utf-8")
    return str(path)


def block(**changes):
    """A small neural_hamiltonian block (hidden [8]) with changes."""
    values = {'energy_part': 'internal', 'architecture': 'residual', 'hidden': [8], 'seed': 3,
              'residual_scale': 0.05, 'treat_as_coeffs': True}
    values.update(changes)
    return values


# ---------------------------------------------------------------------------------------------
# Configuration and wiring (any Firedrake)
# ---------------------------------------------------------------------------------------------

def test_hamiltonian_names():
    """'-nn' selects a learned energy for the same variables."""
    assert split_hamiltonian_name('tswe-nn') == ('tswe', True)
    assert split_hamiltonian_name('mtswe-nn') == ('mtswe', True)
    assert split_hamiltonian_name('tswe') == ('tswe', False)


def test_config_defaults_and_reference_scales():
    """Defaults, and H0 and g taken from the initial condition when not given."""
    config = parse_neural_hamiltonian_config({'neural_hamiltonian': {}}, SimpleNamespace(H0=H0, g=G))
    assert (config.energy_part, config.architecture) == ('internal', 'residual')
    assert config.has_coeff and config.is_residual and not config.learns_topography
    assert (config.reference_depth, config.reference_buoyancy) == (H0, G)
    config = parse_neural_hamiltonian_config({'neural_hamiltonian': {
        'energy_part': 'potential', 'architecture': 'icnn', 'reference_depth': 10, 'reference_buoyancy': 1,
        'hidden': [4, 4]}})
    assert config.learns_topography and not config.has_coeff and config.hidden == (4, 4)


@pytest.mark.parametrize("parameters, initcond, match", [
    ({}, None, "needs a 'neural_hamiltonian' block"),
    ({'neural_hamiltonian': {'features': ['h', 'v']}}, SimpleNamespace(H0=H0, g=G), "kinetic energy is never learned"),
    ({'neural_hamiltonian': {'energy_part': 'kinetic'}}, SimpleNamespace(H0=H0, g=G), "energy_part"),
    ({'neural_hamiltonian': {'architecture': 'cnn'}}, SimpleNamespace(H0=H0, g=G), "architecture"),
    ({'neural_hamiltonian': {}}, SimpleNamespace(), "reference_depth is needed"),
    ({'neural_hamiltonian': {'reference_depth': -1.0}}, SimpleNamespace(H0=H0, g=G), "must be positive"),
])
def test_config_errors(parameters, initcond, match):
    """Invalid blocks are rejected before anything is built (no velocity features exist)."""
    with pytest.raises(ValueError, match=match):
        parse_neural_hamiltonian_config(parameters, initcond)


def test_h1_model_rejects_learned_hamiltonian(tmp_path):
    """The H1 model differentiates raw B expressions, which a learned energy cannot provide."""
    with open('tests/tswe_small.cfg') as handle:
        parameters = yaml.safe_load(handle)
    parameters['model']['hamiltonian'] = 'tswe-nn'
    path = tmp_path / 'h1.cfg'
    path.write_text(yaml.safe_dump(parameters), encoding="utf-8")
    with pytest.raises(ValueError, match="metriplectic"):
        AdvDensH1Model(get_parameters(str(path)), EmptyLogger(), has_dynamics_statistics=False)


@pytest.mark.parametrize("bracket", ["cf", "lp"])
def test_metriplectic_initial_state_gradient(tmp_path, bracket):
    """Baseline for the learned Hamiltonians: the analytic metriplectic TSWE initial-state gradient."""
    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(tmp_path, bracket, hamiltonian='tswe'))
    x0 = flat(setup.x0[0])
    direction = np.random.default_rng(40).standard_normal(x0.size)
    make_problem = lambda: setup.optimizer.reduced_problem(x0 * 1.01, opt_type="ics", coeffs0=None,
                                                           scaling_factors=np.abs(x0) + 1.0)
    _, remainders, rates = assert_repeatable(lambda: taylor_test(make_problem(), direction))
    print(remainders, rates)
    assert_taylor_convergence(rates)


# ---------------------------------------------------------------------------------------------
# Learned Hamiltonians (Firedrake main)
# ---------------------------------------------------------------------------------------------

def randomize_weights(hamiltonian, seed=0, scale=0.3):
    """Give every weight a random value (a residual network then no longer starts at zero)."""
    from dimswe.ml.weights import set_weights
    values = scale * np.random.default_rng(seed).standard_normal(hamiltonian.network.n_params)
    set_weights(hamiltonian.weights, values)
    return values


def standalone_state(setup):
    """Copies of the initial state in separate Functions, and test functions of the aux spaces.

    Returns (state, xhats) dicts for the Hamiltonian's variables and functional derivatives.
    """
    dynamics = setup.model.dynamics
    hamiltonian = dynamics.hamiltonian
    spaces = dict(zip(dynamics.vars.get_varlist(), dynamics.vars.get_spacelist()))
    spaces.update(zip(hamiltonian.get_aux_vars_list(), hamiltonian.get_spacelist()))
    state, xhats = {}, {}
    for name, space in spaces.items():
        state[name] = Function(space, name=name)
        if name in setup.x0_sub:
            copy_function_values(setup.x0_sub[name], state[name])
        xhats[name] = TestFunction(space)
    return state, xhats


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket", ["cf", "lp"])
def test_raw_derivatives_give_the_analytic_flux_only(tmp_path, bracket):
    """Raw functional derivatives give the analytic F (CF) or u (LP), used by the boundary data, and no B."""
    setup = build_model(write_cfg(tmp_path, bracket, block=block()))
    hamiltonian = setup.model.dynamics.hamiltonian
    randomize_weights(hamiltonian)
    state, _ = standalone_state(setup)
    raw = {}
    hamiltonian.compute_raw_dfdx_expressions(state, None, None, raw)
    analytic = {}
    analytic_class = ThermalShallowWater_Hamiltonian_CF if bracket == 'cf' else ThermalShallowWater_Hamiltonian_LP
    analytic_class.compute_raw_dfdx_expressions(hamiltonian, state, None, None, analytic)
    flux_name = 'F' if bracket == 'cf' else 'u'
    assert set(raw) == {flux_name}
    difference = raw[flux_name] - analytic[flux_name]
    scale = assemble(inner(analytic[flux_name], analytic[flux_name]) * setup.model.spaces.dx)
    assert assemble(inner(difference, difference) * setup.model.spaces.dx) <= 1e-24 * scale


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, energy_part", [("cf", "internal"), ("lp", "potential")])
def test_residual_starts_at_analytic_model(tmp_path, bracket, energy_part):
    """With the zero last layer, the learned model's trajectory equals the analytic one."""
    nsteps = 2
    finals = []
    for hamiltonian, extra in (('tswe', None), ('tswe-nn', block(energy_part=energy_part))):
        setup = build_model(write_cfg(tmp_path, bracket, hamiltonian=hamiltonian, block=extra))
        xns, xn_subs, tns = create_states(setup.model, nsteps)
        compute_states(xns, xn_subs, tns, setup.model, setup.timestepper, nsteps, setup.dt, setup.x0, setup.t0)
        finals.append(flat(xns[nsteps][0]))
    assert np.allclose(finals[1], finals[0], rtol=1e-12, atol=1e-12 * np.max(np.abs(finals[0])))


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, energy_part, architecture", [
    ("cf", "internal", "residual"), ("cf", "potential", "mlp"),
    ("lp", "internal", "icnn"), ("lp", "potential", "residual"),
])
def test_projections_are_discrete_variational_derivatives(tmp_path, bracket, energy_part, architecture):
    """The projection right-hand sides equal the derivatives of the discrete total energy.

    For a test function q, rhs_B_h[q] = dH/dh[q] and rhs_B_S[q] = dH/dS[q] (learned parts on the
    point-space measure in both), and the flux rhs is dH/dv (CF) or dH/dm (LP) with no network in
    it: the kinetic energy is analytic.
    """
    extra = block(energy_part=energy_part, architecture=architecture)
    setup = build_model(write_cfg(tmp_path, bracket, block=extra, name="projection.cfg"))
    hamiltonian = setup.model.dynamics.hamiltonian
    randomize_weights(hamiltonian, seed=1, scale=0.1)
    state, xhats = standalone_state(setup)
    coeff = setup.coeff_sub if hamiltonian.has_coeff() else None
    expressions = {}
    hamiltonian.compute_dfdx_expressions(state, None, coeff, xhats, expressions)
    energy = hamiltonian.total_energy_form(state, coeff, setup.model.spaces.dx)

    flux, momentum = ('F', 'v') if bracket == 'cf' else ('u', 'm')
    assert not extract_type(expressions[flux][1], ExternalOperator), "the flux must not depend on the network"
    for aux, variable in ((flux, momentum), ('B_h', 'h'), ('B_S', 'S')):
        projected = assemble(expressions[aux][1]).dat.data_ro
        variational = assemble(derivative(energy, state[variable], xhats[aux])).dat.data_ro
        scale = np.max(np.abs(variational))
        assert scale > 0
        assert np.allclose(projected, variational, rtol=0, atol=1e-11 * scale), aux


@needs_learned_components
@pytest.mark.jax
def test_energy_statistics(tmp_path):
    """Total energy = kinetic + modelled part + S b, and the statistics class records the part."""
    setup = build_model(write_cfg(tmp_path, 'cf', block=block()))
    hamiltonian = setup.model.dynamics.hamiltonian
    randomize_weights(hamiltonian, seed=2, scale=0.1)
    state, coeff, dx = setup.x0_sub, setup.coeff_sub, setup.model.spaces.dx
    assert hamiltonian.energy_statistic_names() == ['internal_energy']
    internal = hamiltonian.energy_statistic_forms(state, coeff, dx)['internal_energy']
    total = assemble(hamiltonian.total_energy_form(state, coeff, dx))
    kinetic = assemble(state['h'] * (state['v'][0] ** 2 + state['v'][1] ** 2) / 2. * dx)
    topographic = assemble(state['S'] * hamiltonian.bottom_topography * dx)
    assert np.isclose(total, kinetic + assemble(internal) + topographic, rtol=1e-12)

    statistics = AdvDensStatistics(setup.model.spaces, hamiltonian, setup.model.dynamics.vars, setup.model.initcond, 2)
    assert 'internal_energy' in statistics.get_statistics_list()
    statistics.create_statistics(state, setup.t0, coeff)
    statistics.compute_statistics(0, 0)
    assert np.isclose(statistics.get_statistics()['total_energy'][0], total, rtol=1e-12)
    assert np.isclose(statistics.get_statistics()['internal_energy'][0], assemble(internal), rtol=1e-12)


@needs_learned_components
@pytest.mark.jax
def test_moist_learned_hamiltonian_builds(tmp_path):
    """mtswe-nn reuses the moist variables with the learned Hamiltonian, and takes a step."""
    setup = build_model(write_cfg(tmp_path, 'lp', hamiltonian='mtswe-nn', block=block()))
    model = setup.model
    assert type(model.dynamics.hamiltonian).__name__ == 'NeuralThermalShallowWater_Hamiltonian_LP'
    assert model.get_network_weight_names() == ['neural_hamiltonian.weights']
    assert model.get_coeff_list()[0] == 'residual_scale'
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, setup.x0, setup.t0, setup.dt)
    assert np.all(np.isfinite(flat(x1[0])))


@needs_learned_components
@pytest.mark.jax
def test_weights_file(tmp_path):
    """weights_file loads saved weights instead of the seeded initialization."""
    from dimswe.ml.weights import get_weights
    setup = build_model(write_cfg(tmp_path, 'cf', block=block(), name="save.cfg"))
    values = randomize_weights(setup.model.dynamics.hamiltonian, seed=4)
    path = str(tmp_path / 'energy_weights.npz')
    setup.model.dynamics.hamiltonian.save_weights(path)
    loaded = build_model(write_cfg(tmp_path, 'cf', block=block(weights_file=path), name="load.cfg"))
    assert np.array_equal(get_weights(loaded.model.dynamics.hamiltonian.weights), values)
    with pytest.raises(ValueError):
        build_model(write_cfg(tmp_path, 'cf', block=block(weights_file=path, hidden=[5]), name="wrong.cfg"))


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, energy_part, which", [
    ("cf", "internal", "all"), ("lp", "potential", "all"), ("cf", "internal", "weights"),
])
def test_gradient_in_residual_scale_and_weights(tmp_path, bracket, energy_part, which):
    """Taylor test of the gradient in [residual_scale, energy-network weights] (or the weights alone)."""
    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(tmp_path, bracket, block=block(energy_part=energy_part)))
    model = setup.model
    rng = np.random.default_rng(5)
    # move off the truth: residual_scale up by 5 %, and nonzero last-layer weights
    weights = model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())
    x = np.concatenate([flat(setup.coeff) * 1.05, weights])
    free = np.ones(x.size, dtype=bool)
    if which == "weights":
        free[:model.get_coeff_size()] = False
    scale = np.abs(x) + 1.0e-2
    direction = rng.standard_normal(int(np.count_nonzero(free)))

    # the energy is more nonlinear in the weights than the analytic coefficients are in theirs
    # (LP potential reached rate 2 only from eps ~ 5e-3: 1.64, 1.85, 1.93, ...), so the Taylor
    # sequence starts below the default 1e-2
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale,
                                                               free_mask=free)
        return reduced_taylor_test(make_problem, direction, eps_list=eps_list)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


@needs_learned_components
@pytest.mark.jax
def test_gradient_in_weights_without_coefficients(tmp_path):
    """Network weights as the only parameters (treat_as_coeffs false), as the workflow allows."""
    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(tmp_path, 'cf', block=block(treat_as_coeffs=False)))
    model = setup.model
    assert not model.has_coeff() and model.get_coeff_size() == 0 and setup.coeff is None
    rng = np.random.default_rng(9)
    x = model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())
    assert model.get_parameter_size() == x.size
    scale = np.abs(x) + 1.0e-2
    direction = rng.standard_normal(x.size)
    eps_list = list(2.5e-3 * 0.5 ** np.arange(6))

    def run_test():
        make_problem = lambda: setup.optimizer.reduced_problem(x, opt_type='coeffs', scaling_factors=scale)
        return reduced_taylor_test(make_problem, direction, eps_list=eps_list)

    _, remainders, rates = assert_repeatable(run_test)
    print(remainders, rates)
    assert_taylor_convergence(rates)


HVP_EPS = list(2.5e-3 * 0.5 ** np.arange(6))


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, energy_part, which", [
    ("cf", "internal", "all"), ("lp", "potential", "all"), ("cf", "internal", "weights"),
    ("lp", "internal", "no-coefficients"),
])
def test_hessp_in_residual_scale_and_weights(tmp_path, bracket, energy_part, which):
    """Taylor test of the HVP against gradient differences, with symmetry, for the learned energy.

    which: "all" ([residual_scale, weights]), "weights" (a weight-only direction) or
    "no-coefficients" (treat_as_coeffs false: the weights are the whole parameter vector). The
    HVP of a learned energy uses the networks' third derivatives.
    """
    extra = block(energy_part=energy_part, treat_as_coeffs=(which != "no-coefficients"))
    setup = setup_problem(3, obs_steps=[1, 3], cfg=write_cfg(tmp_path, bracket, block=extra))
    model = setup.model
    rng = np.random.default_rng(12)
    weights = model.get_numpy_weights() + 0.05 * rng.standard_normal(model.get_weights_size())
    coeffs = flat(setup.coeff) * 1.05 if model.has_coeff() else np.zeros(0)
    x = np.concatenate([coeffs, weights])
    full_jac = setup.optimizer.reduced_problem(x, opt_type='coeffs').full_jac
    full_hessp = setup.optimizer.full_hessp('coeffs')

    def direction(seed):
        """A seeded direction scaled like the parameters."""
        d = 0.1 * (np.abs(x) + 1.0e-2) * np.random.default_rng(seed).standard_normal(x.size)
        if which == "weights":
            d[:coeffs.size] = 0.0
        return d

    _, remainders, rates, change = assert_repeatable(
        lambda: hessian_taylor_test(full_jac, full_hessp, x, direction(13), eps_list=HVP_EPS))
    print(remainders, rates)
    assert_taylor_convergence(rates, remainders=remainders, change=change)
    u, v = direction(14), direction(15)
    u_hv, v_hu = float(np.dot(u, full_hessp(x, v))), float(np.dot(v, full_hessp(x, u)))
    assert u_hv != 0 and np.isclose(u_hv, v_hu, rtol=1e-6, atol=0.0), (u_hv, v_hu)


def jax_analytic_energy(monkeypatch):
    """Make every learned energy density the analytic one, written in JAX (call before building).

    hS/2 for (h, S) features (energy_part internal) and hS/2 + S b for (h, S, b) (potential); the
    network and its weights are ignored. Everything downstream (the operators and their feature
    derivatives B_h, B_S, the forms, the timestepper) runs unchanged on this density, so it must
    reproduce the analytic Hamiltonian. Built with architecture mlp, so the whole modelled energy
    is the operator's.
    """
    from dimswe.ml.energies import LearnedEnergyDensity

    def analytic(self, z, theta):
        """hS/2 (+ S b) at one point."""
        density = z[0] * z[1] / 2.
        return density + z[1] * z[2] if self.n_features == 3 else density

    monkeypatch.setattr(LearnedEnergyDensity, '__call__', analytic)


ANALYTIC_HAMILTONIANS = {'cf': ThermalShallowWater_Hamiltonian_CF, 'lp': ThermalShallowWater_Hamiltonian_LP}


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket", ["cf", "lp"])
@pytest.mark.parametrize("energy_part", ["internal", "potential"])
def test_jax_analytic_energy_reproduces_analytic_hamiltonian(tmp_path, monkeypatch, bracket, energy_part):
    """Functional derivatives (F or u, B_h, B_S) and the total energy match the analytic Hamiltonian.

    The topography is nonzero, so the S b term (analytic for internal, learned for potential) is
    tested. The learned terms are integrated on the point-space measure, the analytic ones on
    spaces.dx; both are exact for these polynomial integrands, so the match is to round-off.

    The energies use one fixed rule for their dx parts: the LP kinetic energy |m|^2/(2h) is not a
    polynomial, and with UFL's degree estimation its rule would depend on the other terms of the
    integrand, which differ between the two Hamiltonians (2e-11 relative difference otherwise).
    """
    jax_analytic_energy(monkeypatch)
    setup = build_model(write_cfg(tmp_path, bracket, block=block(energy_part=energy_part, architecture='mlp',
                                                                 treat_as_coeffs=False)))
    learned = setup.model.dynamics.hamiltonian
    analytic = ANALYTIC_HAMILTONIANS[bracket](setup.model.dynamics.vars, setup.model.spaces)
    X, Y = SpatialCoordinate(setup.model.mesh)
    L = setup.model.initcond.Lx
    topography = 30.0 * sin(2 * pi * X / L) * cos(2 * pi * Y / L)
    for hamiltonian in (learned, analytic):
        hamiltonian.bottom_topography.interpolate(topography)

    state, xhats = standalone_state(setup)
    dx = setup.model.spaces.dx
    learned_expressions, analytic_expressions = {}, {}
    learned.compute_dfdx_expressions(state, None, None, xhats, learned_expressions)
    analytic.compute_dfdx_expressions(state, None, None, xhats, analytic_expressions)
    for name, (_, rhs) in analytic_expressions.items():
        expected = assemble(rhs).dat.data_ro
        got = assemble(learned_expressions[name][1]).dat.data_ro
        assert np.allclose(got, expected, rtol=0, atol=1e-12 * np.max(np.abs(expected))), name
    energy_dx = dx(degree=12)
    expected_energy = assemble(analytic.compute_total_energy(state) * energy_dx)
    assert np.isclose(assemble(learned.total_energy_form(state, None, energy_dx)), expected_energy, rtol=1e-12)


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket, energy_part", [("cf", "internal"), ("lp", "potential")])
def test_jax_analytic_energy_reproduces_analytic_trajectory(tmp_path, monkeypatch, bracket, energy_part):
    """The JAX-analytic learned model integrates like the analytic model (RK4, two steps)."""
    jax_analytic_energy(monkeypatch)
    nsteps = 2
    finals = []
    for hamiltonian, extra in (('tswe', None), ('tswe-nn', block(energy_part=energy_part, architecture='mlp',
                                                                treat_as_coeffs=False))):
        setup = build_model(write_cfg(tmp_path, bracket, hamiltonian=hamiltonian, block=extra))
        xns, xn_subs, tns = create_states(setup.model, nsteps)
        compute_states(xns, xn_subs, tns, setup.model, setup.timestepper, nsteps, setup.dt, setup.x0, setup.t0)
        finals.append(flat(xns[nsteps][0]))
    assert np.allclose(finals[1], finals[0], rtol=0, atol=1e-11 * np.max(np.abs(finals[0])))


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket", ["cf", "lp"])
def test_jax_analytic_energy_reproduces_analytic_hvp(tmp_path, monkeypatch, bracket):
    """Initial-state HVPs of the JAX-analytic learned model equal the analytic model's.

    They involve the operators' second and third feature derivatives (through the tangent and
    second-order adjoint forms), which must reproduce those of hS/2 exactly.
    """
    jax_analytic_energy(monkeypatch)
    results = []
    for hamiltonian, extra in (('tswe', None), ('tswe-nn', block(architecture='mlp', treat_as_coeffs=False))):
        setup = setup_problem(2, obs_steps=[1, 2], cfg=write_cfg(tmp_path, bracket, hamiltonian=hamiltonian,
                                                                 block=extra, name=f"{hamiltonian}-hvp.cfg"))
        x0 = flat(setup.x0[0])
        rng = np.random.default_rng(16)
        direction = 0.01 * (np.abs(x0) + 1e-3 * np.max(np.abs(x0))) * rng.standard_normal(x0.size)
        hessp = setup.optimizer.full_hessp('ics', coeffs0=setup.coeff)
        results.append(np.asarray(hessp(x0 * 1.01, direction)))
    scale = np.max(np.abs(results[0]))
    assert scale > 0
    assert np.allclose(results[1], results[0], rtol=0, atol=1e-9 * scale)


def energy_drift(cfg, steps, teacher=None):
    """Relative change of the total energy over a run of the given number of steps.

    teacher: (seed, scale) of a random last layer for the learned energy (None: as built).
    """
    from dimswe.ml.weights import get_weights, set_weights

    setup = build_model(cfg)
    hamiltonian = setup.model.dynamics.hamiltonian
    if teacher is not None:
        theta = hamiltonian.network.with_random_output_layer(get_weights(hamiltonian.weights), *teacher)
        set_weights(hamiltonian.weights, theta)
    xns, xn_subs, tns = create_states(setup.model, steps)
    compute_states(xns, xn_subs, tns, setup.model, setup.timestepper, steps, setup.dt, setup.x0, setup.t0)
    dx = setup.model.spaces.dx
    energy = [assemble(hamiltonian.total_energy_form(xn_subs[k], setup.coeff_sub or None, dx)) for k in (0, steps)]
    return abs(energy[1] - energy[0]) / abs(energy[0])


@needs_learned_components
@pytest.mark.jax
@pytest.mark.parametrize("bracket", ["cf", "lp"])
def test_learned_energy_drift_shrinks_with_dt(tmp_path, bracket):
    """The energy drift of a short RK4 run with a learned energy is time error (production upwinding).

    The brackets conserve the energy for any upwinding, and for any network they conserve the
    learned energy as they conserve the analytic one. Testing the B_h projection with q = dh/dt (in
    B_h's space) gives <B_h, dh/dt> = int_P de/dh dh/dt dx_P = d/dt int_P e dx_P, and the same for
    S. So the drift over a fixed time must shrink with dt. A learned B inconsistent with the
    learned energy would leave a drift that does not.

    This test found a bug in the analytic discretization: without lumped mass, each block of the
    mixed form had its own estimated quadrature degree, which broke the brackets' energy
    cancellation. The analytic drift over 4800 s did not shrink with dt (1.05e-8, 5.30e-9,
    5.56e-9 at dt 800, 400, 200), and the teacher's was 2.6e-7 at every dt. Fixed by one degree
    for all forms (spatial-discretization.quadrature_degree);
    tests/unit/test_energy_conservation.py checks the semi-discrete rate. The learned energy is a
    residual network with a random last layer (a "teacher"); the analytic run checks the setup.
    """
    steps, dt = 6, 800.0
    learned_block = block(residual_scale=1.0e-3, treat_as_coeffs=False, hidden=[8])
    drifts = {}
    for label, hamiltonian, extra, teacher in (('analytic', 'tswe', None, None),
                                               ('learned', 'tswe-nn', learned_block, (11, 1.0))):
        drifts[label] = [energy_drift(write_cfg(tmp_path, bracket, hamiltonian=hamiltonian, block=extra, dt=dt / k,
                                                num_steps=steps * k, name=f"{label}-{k}.cfg"),
                                      steps * k, teacher)
                         for k in (1, 2)]
    print(drifts)
    for label, (coarse, fine) in drifts.items():
        if coarse < 1e-12:
            continue  # at round-off: nothing to measure
        assert fine <= 0.25 * coarse, (
            f"{label} energy drift {coarse:.3e} (dt {dt}) -> {fine:.3e} (dt {dt / 2}): it does not shrink with dt")


# ---------------------------------------------------------------------------------------------
# Convexity of ICNN energies (JAX only)
# ---------------------------------------------------------------------------------------------

@pytest.mark.jax
@pytest.mark.parametrize("with_topography", [False, True])
def test_icnn_energy_is_convex_in_h_and_S(with_topography):
    """The ICNN density's (h, S) Hessian is positive semidefinite (b is only conditioning)."""
    pytest.importorskip("jax")
    import jax
    from dimswe.ml.energies import LearnedEnergyDensity, energy_network

    network, affine = energy_network('icnn', with_topography, hidden=(8, 8))
    density = LearnedEnergyDensity(network, H0, G, affine_features=affine)
    theta = network.init_params(7)
    rng = np.random.default_rng(8)
    for _ in range(20):
        h = H0 * (1 + 0.2 * rng.standard_normal())
        S = G * h * (1 + 0.2 * rng.standard_normal())
        z = np.array([h, S, 30.0 * rng.standard_normal()][:network.n_inputs])
        hessian = np.asarray(jax.hessian(lambda hs: density(jax.numpy.concatenate([hs, z[2:]]), theta))(z[:2]))
        # nondimensionalize, so the eigenvalues are comparable
        units = np.array([H0, G * H0])
        hessian = hessian * np.outer(units, units) / density.energy_scale
        assert np.min(np.linalg.eigvalsh(hessian)) > -1e-10
