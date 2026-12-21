"""Well-balanced initialization of the CF and LP models (TODO-thermal-sw-initial-conditions.md §11, Phase 6).

A lake at rest (``u = 0``, ``h + B = H``, uniform buoyancy ``s0``) is discretely steady on the CF and LP
models when ``h + P(b) = H`` and ``S = s0 h`` hold to round-off, where ``b`` is the CG-interpolated
topography and ``P`` the projection into the DG density space: the two diamond terms then combine to
``-(s0 (h + P(b)), L h)``, which vanishes for a constant. ``spatial-discretization.well_balanced_init``
(default true on CF/LP) projects ``h + B - b`` and ``(S/h)(h + B - b)`` instead of ``h`` and ``S``.

With direct solves everywhere (``tests.gradient_helpers.SOLVER_PARAMETERS``):

- after ``Model.initialize`` of a lake at rest over a seamount or a ridge, on a periodic domain and in a
  walled channel, ``h + P(b)`` is constant and ``S = s0 h`` to round-off;
- one RK4 step leaves the balanced lake at rest to round-off, far below the speed the unbalanced
  initialization (``well_balanced_init: false``) produces;
- without topography the option changes nothing (bit-identical initial states); with topography and a
  vortex the depth changes by exactly ``P(B - b)``, the projected interpolation error of ``B``;
- ``ParametricInitialCondition`` projects the same balanced state as ``Model.initialize`` (LP, Ro);
- the moist densities are rescaled with the depth, so ``Qv / h`` and ``S / h`` stay uniform for a
  uniform lake;
- ``advdens-cf-h1`` rejects the option, and a non-bool value is an error.
"""
import math

import numpy as np
import pytest
from firedrake import Constant, Function, assemble, dx, inner

from dimswe.models import get_model
from dimswe.optimize_common import ParametricInitialCondition
from dimswe.parameters import get_parameters
from dimswe.logger import EmptyLogger
from dimswe.variables import WELL_BALANCED_PROJECTION, well_balanced_expressions

from tests.gradient_helpers import build_model, flat

#: model kinds: (cfg, hamiltonian); the walled channel is CF only
KINDS = {'cf': ('tests/mtswe-cf.cfg', 'tswe'), 'lp': ('tests/mtswe-lp.cfg', 'tswe'),
         'cf-walls': ('tests/tswe-cf-walls.cfg', 'tswe')}
#: round-off bound of the balance relations, relative to the depth scale
ROUNDOFF = 1e-11


def lake_parameters(kind, well_balanced=None, hamiltonian=None, **ic):
    """A test cfg with a vortex over topography (default: a lake at rest, Ro = 0) and the given option.

    Args:
        kind: a key of KINDS.
        well_balanced: value of ``spatial-discretization.well_balanced_init`` (None leaves it unset).
        hamiltonian: overrides the kind's Hamiltonian (for example ``mtswe``).
        **ic: further ``initial-conditions`` keys (``Ro``, ``topography``, ...).
    """
    cfg, default_hamiltonian = KINDS[kind]
    parameters = get_parameters(cfg)
    parameters['model']['hamiltonian'] = hamiltonian or default_hamiltonian
    section = {'name': 'vortexovertopography', 'Ro': 0.0, 'tracer_init_conds': [], 'dg_tracer_init_conds': []}
    section.update(ic)
    parameters['initial-conditions'] = section
    if well_balanced is not None:
        parameters.setdefault('spatial-discretization', {})['well_balanced_init'] = well_balanced
    return parameters


def domain_mean(mesh, expr):
    """Mean of expr over the mesh, as a Python float (a numpy scalar times a UFL vector would iterate
    over the vector's components)."""
    return float(assemble(expr * dx(domain=mesh))) / float(assemble(Constant(1.0) * dx(domain=mesh)))


def rms(mesh, expr):
    """Root mean square of a scalar or vector expression over the mesh."""
    return math.sqrt(domain_mean(mesh, inner(expr, expr)))


def rms_speed(mesh, x_sub):
    """RMS speed of a state: the CF velocity v, or m/h for LP."""
    return rms(mesh, x_sub['v'] if 'v' in x_sub else x_sub['m'] / x_sub['h'])


def balance_defects(setup):
    """RMS of h + P(b) - mean and of S - s0 h, relative to the mean depth, after initialization.

    s0 is the ratio of the means of S and h; P(b) is the direct projection of the Hamiltonian's CG
    topography into the depth's DG space.
    """
    mesh, h, S = setup.model.mesh, setup.x0_sub['h'], setup.x0_sub['S']
    b = setup.model.dynamics.hamiltonian.bottom_topography
    Pb = Function(h.function_space()).project(b, solver_parameters=WELL_BALANCED_PROJECTION)
    mean_depth = domain_mean(mesh, h)
    surface = h + Pb
    s0 = domain_mean(mesh, S) / mean_depth
    return (rms(mesh, surface - domain_mean(mesh, surface)) / mean_depth,
            rms(mesh, S - s0 * h) / (abs(s0) * mean_depth))


def speed_after_one_step(setup):
    """RMS speed after one step of the setup's timestepper (direct solves) from its initial state."""
    model = setup.model
    x1, x1_sub, _ = model.get_full_var('wb_x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, setup.x0, float(setup.t0), setup.dt)
    return rms_speed(model.mesh, x1_sub)


CASES = [('cf', 'seamount'), ('cf', 'ridge'), ('lp', 'seamount'), ('lp', 'ridge'), ('cf-walls', 'seamount')]


@pytest.mark.parametrize('kind,topography', CASES)
def test_balanced_lake_relations_hold_to_roundoff(kind, topography):
    """After Model.initialize, h + P(b) is constant and S = s0 h to round-off; without the option the
    surface carries the projection error of B (it is not balanced)."""
    balanced = build_model(parameters=lake_parameters(kind, topography=topography))
    surface_defect, buoyancy_defect = balance_defects(balanced)
    print(kind, topography, 'balanced defects', surface_defect, buoyancy_defect)
    assert surface_defect <= ROUNDOFF
    assert buoyancy_defect <= ROUNDOFF

    plain = build_model(parameters=lake_parameters(kind, well_balanced=False, topography=topography))
    plain_surface_defect, _ = balance_defects(plain)
    print(kind, topography, 'unbalanced surface defect', plain_surface_defect)
    assert plain_surface_defect > 1e3 * ROUNDOFF


@pytest.mark.parametrize('kind,topography', CASES)
def test_balanced_lake_stays_at_rest(kind, topography):
    """One RK4 step: the balanced lake stays at rest to round-off, far below the unbalanced one."""
    balanced = speed_after_one_step(build_model(parameters=lake_parameters(kind, topography=topography)))
    plain = speed_after_one_step(build_model(parameters=lake_parameters(kind, well_balanced=False,
                                                                        topography=topography)))
    print(kind, topography, 'RMS speed after one step: balanced', balanced, ' unbalanced', plain)
    assert math.isfinite(plain) and plain > 0.0
    assert balanced <= 1e-6 * plain


@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_option_changes_nothing_without_topography(kind):
    """A flat bottom (B a plain 0): the balanced and plain initial states are identical."""
    on = build_model(parameters=lake_parameters(kind, Ro=0.3, topography_height=0.0))
    off = build_model(parameters=lake_parameters(kind, well_balanced=False, Ro=0.3, topography_height=0.0))
    assert np.array_equal(flat(on.x0[0]), flat(off.x0[0]))


@pytest.mark.parametrize('kind', ['cf', 'lp'])
def test_depth_changes_by_the_projected_interpolation_error(kind):
    """With topography and a vortex the balanced depth differs from the plain projection P(h) by
    P(B - b), so the accuracy of the initialization is unchanged.

    The projection is linear for a fixed quadrature rule, but each right-hand side is integrated with
    the degree estimated from its own expression: ``h + B - b`` (the model), ``h`` and ``B - b`` get
    different rules, and the narrow seamount on 6 x 6 cells is not integrated exactly by them. The
    identity therefore holds only to quadrature error, measured at 5e-5 of the change (CF and LP).
    The balance itself does not depend on it (``test_balanced_lake_relations_hold_to_roundoff``).
    """
    setup = build_model(parameters=lake_parameters(kind, Ro=0.3))
    model, mesh = setup.model, setup.model.mesh
    varexpr = model.get_initial_expressions(setup.parameters, model.get_t_var())
    b = model.dynamics.hamiltonian.bottom_topography
    h_balanced = setup.x0_sub['h']
    space = h_balanced.function_space()
    # the plain initialization (well_balanced_init: false) and the projected interpolation error
    h_plain = Function(space).project(varexpr['h'], solver_parameters=WELL_BALANCED_PROJECTION)
    error = Function(space).project(varexpr['bottom_topography'] - b, solver_parameters=WELL_BALANCED_PROJECTION)
    difference = rms(mesh, h_balanced - h_plain)
    print(kind, 'RMS depth change', difference, ' RMS P(B - b)', rms(mesh, error))
    assert difference > 0.0
    residual = rms(mesh, h_balanced - h_plain - error)
    print(kind, 'quadrature residual', residual, 'relative', residual / difference)
    assert residual <= 1e-3 * difference


def test_parametric_map_matches_balanced_initialize_lp():
    """ParametricInitialCondition (Ro) projects the same balanced state as Model.initialize on LP."""
    setup = build_model(parameters=lake_parameters('lp', Ro=0.3))
    ic_map = ParametricInitialCondition(setup.model, setup.parameters, ['Ro'])
    x0_map = ic_map.forward(ic_map.get_initial_values(setup.parameters))
    x0_model = flat(setup.x0[0])
    assert np.allclose(x0_map, x0_model, rtol=1e-6, atol=1e-8 * np.max(np.abs(x0_model)))


def test_moist_densities_keep_their_mixing_ratio():
    """mtswe lake at rest: S and Qv are rescaled with h, so Qv / h and S / h stay uniform."""
    setup = build_model(parameters=lake_parameters('cf', hamiltonian='mtswe', subsaturation=0.01))
    mesh, h = setup.model.mesh, setup.x0_sub['h']
    for name in ('S', 'Qv'):
        density = setup.x0_sub[name]
        ratio = domain_mean(mesh, density) / domain_mean(mesh, h)
        defect = rms(mesh, density - ratio * h) / (abs(ratio) * domain_mean(mesh, h))
        print(name, 'ratio', ratio, 'defect', defect)
        assert defect <= ROUNDOFF


def test_expressions_without_topography_are_returned_unchanged():
    """well_balanced_expressions returns the dict itself when B is a plain 0 or absent."""
    varexpr = {'h': 1.0, 'S': 2.0, 'bottom_topography': 0.0}
    assert well_balanced_expressions(varexpr, 0.3) is varexpr
    assert well_balanced_expressions({'h': 1.0}, 0.3) == {'h': 1.0}


def test_expressions_rebalance_depth_and_densities():
    """With numbers: h -> h + B - b, S -> (S/h)(h + B - b), Qv likewise, the velocity unchanged."""
    varexpr = {'h': 2.0, 'S': 4.0, 'Qv': 0.02, 'v': 0.5, 'bottom_topography': 0.5}
    balanced = well_balanced_expressions(varexpr, 0.4)
    assert balanced['h'] == pytest.approx(2.1)
    assert balanced['S'] == pytest.approx(2.0 * 2.1)
    assert balanced['Qv'] == pytest.approx(0.01 * 2.1)
    assert balanced['v'] == 0.5
    assert varexpr['h'] == 2.0


def test_h1_model_rejects_the_option():
    """advdens-cf-h1 keeps its own continuous densities: well_balanced_init: true is an error there."""
    parameters = get_parameters('tests/tswe_small.cfg')
    parameters.setdefault('spatial-discretization', {})['well_balanced_init'] = True
    with pytest.raises(ValueError, match='well_balanced_init'):
        get_model(parameters, EmptyLogger(), has_dynamics_statistics=False)


def test_non_bool_option_is_an_error():
    """well_balanced_init must be true, false or null."""
    with pytest.raises(ValueError, match='well_balanced_init'):
        get_model(lake_parameters('cf', well_balanced='yes'), EmptyLogger(), has_dynamics_statistics=False)
