"""Semi-discrete energy conservation of the metriplectic brackets, in the production setting.

The CF and LP Poisson brackets conserve the Hamiltonian for any upwinding: tested with the
functional derivatives (F or u, and B_a), the transport and diamond terms cancel pairwise and the
vorticity terms vanish pointwise (docs: metriplectic theory, discrete conservation properties).
So the semi-discrete energy rate

    dH/dt = dH/dx [xdot],    xdot = f(x0) = (x1 - x0)/dt for one explicit Euler step,

must vanish to round-off, relative to the sizes of its contributions per variable. This test has
no time-stepping error, unlike an energy-drift test over a run.

It runs with full upwinding (alpha_s 1, upwind_v, as in the test cfgs), with and without lumped
mass, for the analytic thermal shallow-water Hamiltonian (any Firedrake) and for a learned
residual energy with random last-layer weights (Firedrake main).

Why both mass settings: the terms that cancel in the energy argument are rational (a/rho,
F.F_perp/rho, atilde/rho_avg) and sit in different blocks of the mixed form (the velocity block
tested with F, the density blocks tested with B_a), which Firedrake assembles separately. So all
forms must use one quadrature rule. With lumped mass that is the GLL rule. Without it, the
measures used to be plain dx and dS, with a degree estimated per block. That broke the
cancellation: relative dH/dt of 1e-2 (CF) and 2e-8 (LP), against 1e-11 lumped. It also gave an
energy drift that did not shrink with dt (1.05e-8, 5.30e-9, 5.56e-9 over 4800 s at dt 800, 400,
200). The spaces now use one fixed degree, spatial-discretization.quadrature_degree, default
3 * order (dimswe.meshes.quadrature_degree).
"""

import pytest
import yaml

pytest.importorskip("firedrake")

from firedrake import Function, assemble, derivative, split  # noqa: E402

from dimswe.ml.compat import incompatibility_message, learned_components_problems  # noqa: E402
from tests.gradient_helpers import build_model  # noqa: E402

_PROBLEMS = learned_components_problems()
BASE_CFGS = {'cf': 'tests/mtswe-cf.cfg', 'lp': 'tests/mtswe-lp.cfg'}


def write_cfg(tmp_path, bracket, learned, lump_mass):
    """tests/mtswe-{cf,lp}.cfg as tswe (or tswe-nn), one explicit Euler step, the given mass lumping."""
    with open(BASE_CFGS[bracket]) as handle:
        parameters = yaml.safe_load(handle)
    parameters['model']['hamiltonian'] = 'tswe-nn' if learned else 'tswe'
    parameters['timestepping']['method'] = 'Euler'
    parameters['timestepping']['num_steps'] = 1
    parameters['spatial-discretization']['lump_mass'] = lump_mass
    if learned:
        parameters['neural_hamiltonian'] = {'energy_part': 'internal', 'architecture': 'residual', 'hidden': [8],
                                            'seed': 3, 'residual_scale': 1.0e-3, 'treat_as_coeffs': False}
    path = tmp_path / f"energy-{bracket}-{'nn' if learned else 'analytic'}-{lump_mass}.cfg"
    path.write_text(yaml.safe_dump(parameters), encoding="utf-8")
    return str(path)


def energy_rate(cfg, teacher=None):
    """Return (dH/dt, its contributions per state variable) after building the model.

    teacher: (seed, scale) of a random last layer for a learned energy (None for analytic).
    """
    setup = build_model(cfg)
    model = setup.model
    hamiltonian = model.dynamics.hamiltonian
    if teacher is not None:
        from dimswe.ml.weights import get_weights, set_weights
        set_weights(hamiltonian.weights,
                    hamiltonian.network.with_random_output_layer(get_weights(hamiltonian.weights), *teacher))
    x0 = setup.x0[0]
    x1, x1_sub, _ = model.get_full_var('x1', split_x_and_aux=True)
    setup.timestepper.take_forward_step(x1, x1_sub, setup.x0, setup.t0, setup.dt)
    xdot = Function(x0.function_space())
    xdot.assign((x1[0] - x0) / float(setup.dt))

    names = model.get_x_var_list()
    energy = hamiltonian.total_energy_form(dict(zip(names, split(x0))), None, model.spaces.dx)
    contributions = {}
    for k, name in enumerate(names):
        direction = Function(x0.function_space())
        direction.subfunctions[k].assign(xdot.subfunctions[k])
        contributions[name] = float(assemble(derivative(energy, x0, direction)))
    return float(assemble(derivative(energy, x0, xdot))), contributions


def test_default_quadrature_degree_is_fixed():
    """Without lumped mass the spaces' measures carry one fixed degree, 3 * order by default."""
    from dimswe.meshes import quadrature_degree

    assert quadrature_degree({'spatial-discretization': {'order': 2}}) == 6
    assert quadrature_degree({'spatial-discretization': {'order': 3, 'quadrature_degree': 7}}) == 7
    with pytest.raises(ValueError, match="positive integer"):
        quadrature_degree({'spatial-discretization': {'order': 2, 'quadrature_degree': 0}})


CASES = [pytest.param(bracket, learned, lump_mass, id=f"{bracket}-{'learned' if learned else 'analytic'}-"
                      f"{'lumped' if lump_mass else 'default-quadrature'}",
                      marks=[pytest.mark.jax, pytest.mark.skipif(
                          bool(_PROBLEMS), reason="learned components unsupported here: "
                          + (incompatibility_message(_PROBLEMS) if _PROBLEMS else ""))] if learned else [])
         for bracket in ('cf', 'lp') for learned in (False, True) for lump_mass in (True, False)]


@pytest.mark.parametrize("bracket, learned, lump_mass", CASES)
def test_upwinded_brackets_conserve_energy(tmp_path, bracket, learned, lump_mass):
    """dH/dt vanishes to round-off relative to its contributions (full upwinding)."""
    rate, contributions = energy_rate(write_cfg(tmp_path, bracket, learned, lump_mass),
                                      teacher=(11, 1.0) if learned else None)
    scale = sum(abs(value) for value in contributions.values())
    print(f"dH/dt = {rate:.6e}, contributions {contributions}, relative {abs(rate) / scale:.3e}")
    assert scale > 0
    assert abs(rate) <= 1e-10 * scale, f"dH/dt = {rate:.3e} relative to {scale:.3e}: {contributions}"
