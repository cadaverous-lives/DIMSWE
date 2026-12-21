"""Check that the workflow's pure-Python optimizer-method tables match dimswe's.

workflows/optimize_params.py validates optimizer specs without importing Firedrake, so it keeps
its own copy (METHOD_TABLES) of every backend's MethodTable, used at run time by
dimswe.optimize_common.resolve_hessp_use. These tests (which need Firedrake, to import dimswe) keep
the two in sync, and check that every spec the workflow accepts is accepted at run time too. The
method tables import without the backends' optional packages (get_method_table).
"""

import pytest

from dimswe import optimize_common as dimswe_optimize_common
from dimswe import optimize_scipy as dimswe_optimize
from workflows import optimize_params

BACKENDS = tuple(optimize_params.METHOD_TABLES)
# MethodTable fields mirrored one to one
MIRRORED_FIELDS = ("known", "hessp", "hessp_required", "bounded", "strict_bounds", "distributed", "gtol_norm",
                   "default_unbounded", "default_bounded", "case")


def test_workflow_lists_every_dimswe_backend():
    assert set(BACKENDS) == set(dimswe_optimize_common.BACKENDS)


@pytest.mark.parametrize("backend", BACKENDS)
def test_method_tables_match(backend):
    runtime = dimswe_optimize_common.get_method_table(backend)
    mirror = optimize_params.METHOD_TABLES[backend]
    for field in MIRRORED_FIELDS:
        value = getattr(runtime, field)
        assert (set(mirror[field]) == set(value)) if isinstance(value, tuple) else (mirror[field] == value), field


def test_hessp_method_tables_match():
    assert set(optimize_params.HESSP_METHODS) == set(dimswe_optimize.HESSP_METHODS)
    assert set(optimize_params.HESSP_REQUIRED_METHODS) == set(dimswe_optimize.HESSP_REQUIRED_METHODS)
    assert set(optimize_params.BOUNDED_METHODS) == set(dimswe_optimize.BOUNDED_METHODS)
    assert tuple(optimize_params.CHECKPOINT_MODES) == tuple(dimswe_optimize_common.CHECKPOINT_MODES)
    from dimswe import assembly as dimswe_assembly
    assert tuple(optimize_params.MASS_INVERSE_MODES) == tuple(dimswe_assembly.MASS_INVERSE_MODES)
    assert optimize_params.DEFAULT_OPTIMIZER["mass_inverse"] == "auto"
    assert tuple(optimize_params.INNER_PRODUCTS) == tuple(dimswe_optimize_common.INNER_PRODUCTS)
    assert optimize_params.DEFAULT_OPTIMIZER["inner_product"] == "l2"
    # the workflow default null is passed through and resolved by dimswe (stages when supported)
    assert optimize_params.DEFAULT_OPTIMIZER["checkpoint"] is None


def agreeing_specs(backend, target, parameters):
    """Yield (spec, has_bounds) for every method/use_bounds combination the workflow accepts."""
    table = optimize_params.METHOD_TABLES[backend]
    for method in table["known"] + (None,):
        if method in table["full_hessian"]:
            continue
        for use_bounds in (True, False):
            spec = optimize_params.apply_optimizer_defaults(
                {"backend": backend, "method": method, "use_bounds": use_bounds})
            try:
                optimize_params.validate_optimizer_spec(spec, target, parameters)
            except ValueError:
                continue
            has_bounds = optimize_params.target_has_bounds(target, use_bounds, parameters)
            yield {**spec, "method": optimize_params.resolve_method(spec, has_bounds)}, has_bounds


@pytest.mark.parametrize("backend", BACKENDS)
def test_workflow_validation_agrees_with_runtime_checks(backend):
    # every method/bounds combination the workflow accepts for the coeffs target is also accepted
    # by the runtime check in optimize() (has_hessp is always true for the workflow's optimizer)
    table = dimswe_optimize_common.get_method_table(backend)
    accepted = list(agreeing_specs(backend, "coeffs", {}))
    assert accepted
    for spec, has_bounds in accepted:
        dimswe_optimize_common.resolve_hessp_use(spec["method"], None, True, has_hessp=True, has_bounds=has_bounds,
                                                 table=table)


@pytest.mark.parametrize("backend", BACKENDS)
def test_workflow_ic_params_bounds_agree_with_runtime_checks(backend):
    """The same agreement for ic-params with bounded and unbounded parameters (§4a of
    TODO-thermal-sw-initial-conditions.md): when validation accepts a method, the runtime check does
    too, with has_bounds as the workflow decides it (target_has_bounds)."""
    bounded = optimize_params.normalize_parameter_specs(
        "ic-params", {"initial-conditions.subsaturation": {"initial": 0.01, "bounds": [0.0, 0.05]}})
    unbounded = optimize_params.normalize_parameter_specs("ic-params", {"initial-conditions.ox": {"initial": 0.1}})
    table = dimswe_optimize_common.get_method_table(backend)
    for parameters in (bounded, unbounded):
        for spec, has_bounds in agreeing_specs(backend, "ic-params", parameters):
            dimswe_optimize_common.resolve_hessp_use(spec["method"], None, True, has_hessp=True,
                                                     has_bounds=has_bounds, table=table)

