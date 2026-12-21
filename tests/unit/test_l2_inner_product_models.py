"""The L2 inner products on the state spaces of the metriplectic LP and CF models, orders 1-3.

optimizer.inner_product auto (dimswe.optimize_common.lumped_l2_scaling) and diagonal
(diagonal_l2_scaling) on the state of the double-vortex LP and CF models (tests/mtswe-lp.cfg and
tests/mtswe-cf.cfg, Q family on a 4 x 4 periodic rectangle) at orders 1, 2 and 3:

- LP: the state is the momentum (a vector-valued DG r-1) and the densities (DG r-1), all on
  Gauss-Legendre points (the spectral variant). That basis is L2-orthogonal on affine cells, so
  the mass matrix is diagonal under the model's exact quadrature: auto and diagonal give the same
  factors, the exact L2 inner product.
- CF: the velocity is in H(div) (RTCF r), which has no lumped mass, so auto raises and names
  diagonal; diagonal gives positive factors for every component, and on the densities (DG r-1)
  the same factors as the lumped mass.
"""

import numpy as np
import pytest

pytest.importorskip("firedrake")

from dimswe.logger import EmptyLogger  # noqa: E402
from dimswe.models import get_model  # noqa: E402
from dimswe.optimize_common import diagonal_l2_scaling, lumped_l2_scaling  # noqa: E402
from dimswe.parameters import get_parameters  # noqa: E402

CONFIGS = {"lp": "tests/mtswe-lp.cfg", "cf": "tests/mtswe-cf.cfg"}


def build_state(bracket, order):
    """The model's state Function and its dx, for a 4 x 4 mesh at the given order."""
    parameters = get_parameters(CONFIGS[bracket])
    parameters["mesh"].update({"nx": 4, "ny": 4})
    parameters["spatial-discretization"]["order"] = order
    model = get_model(parameters, EmptyLogger())
    x, _, _ = model.get_x_var("layout")
    return model, x


def component_sizes(x):
    """Rank-local number of values of each state component, in order."""
    return [int(np.asarray(sub.dat.data_ro).size) for sub in x.subfunctions]


@pytest.mark.parametrize("order", [1, 2, 3])
def test_lp_state_has_a_diagonal_mass_and_both_inner_products_agree(order):
    model, x = build_state("lp", order)
    lumped = lumped_l2_scaling(x, model.spaces.dx)
    diagonal = diagonal_l2_scaling(x, model.spaces.dx)
    assert lumped.size == sum(component_sizes(x)) and np.all(lumped > 0)
    np.testing.assert_allclose(diagonal, lumped, rtol=1e-8)
    # the lumped masses of each scalar component add up to the domain's area
    if model.mesh.comm.size == 1:
        components = sum(int(np.prod(sub.ufl_shape, dtype=int)) for sub in x.subfunctions)
        assert np.sum(1.0 / lumped ** 2) == pytest.approx(components, rel=1e-10)


@pytest.mark.parametrize("order", [1, 2, 3])
def test_cf_velocity_needs_the_mass_diagonal(order):
    model, x = build_state("cf", order)
    velocity = x.subfunctions[0].function_space().ufl_element()
    assert "RTCF" in str(velocity), velocity
    with pytest.raises(ValueError, match="Piola-mapped.*inner_product diagonal"):
        lumped_l2_scaling(x, model.spaces.dx)
    diagonal = diagonal_l2_scaling(x, model.spaces.dx)
    sizes = component_sizes(x)
    assert diagonal.size == sum(sizes) and np.all(np.isfinite(diagonal)) and np.all(diagonal > 0)
    # the densities (DG r-1 on Gauss-Legendre points) have a diagonal mass: the same factors as
    # the lumped mass of the same components
    densities = x.subfunctions[1:]
    lumped = np.concatenate([lumped_l2_scaling(sub, model.spaces.dx) for sub in densities])
    np.testing.assert_allclose(diagonal[sizes[0]:], lumped, rtol=1e-8)
