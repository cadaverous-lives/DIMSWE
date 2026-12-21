"""Tests for dimswe/ml/compat.py, the Firedrake/UFL/JAX check of the learned components.

The detection logic is tested with fake modules in sys.modules (an entry of None makes a module
unimportable), so these tests run without Firedrake or JAX and cover both the supported layout
(Firedrake main and UFL main) and the unsupported one (Firedrake 2026.10.0 with UFL 2026.2.x).
Subprocess tests check that the analytic models do not import dimswe.ml, and that building a
learned component on an unsupported install raises the explanation without importing JAX.
"""

import importlib
import os
import subprocess
import sys
import types

import pytest

# the dimswe package imports Firedrake; the detection tests themselves only use fake modules
pytest.importorskip("firedrake")

from dimswe.ml import compat  # noqa: E402


def make_module(name, **attributes):
    """Return a fake module with the given attributes."""
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def install_fake_stack(monkeypatch, ufl_main=True, firedrake_main=True, jax=True):
    """Put fake ufl, firedrake and jax modules in sys.modules.

    ufl_main / firedrake_main select the module layout of the main branches (supported) or of
    UFL 2026.2.x / Firedrake 2026.10.0 (unsupported); jax=False makes jax unimportable.
    """
    modules = {
        'ufl': make_module('ufl'),
        'ufl.algorithms': make_module('ufl.algorithms'),
        'firedrake': make_module('firedrake'),
    }
    if ufl_main:
        modules['ufl.algorithms.apply_derivatives'] = make_module('ufl.algorithms.apply_derivatives')
        modules['ufl.algorithms.restructure_base_form'] = make_module(
            'ufl.algorithms.restructure_base_form', restructure_base_form=object())
    else:
        modules['ufl.algorithms.apply_derivatives'] = make_module(
            'ufl.algorithms.apply_derivatives', BaseFormOperatorDerivativeRecorder=object)
        modules['ufl.algorithms.restructure_base_form'] = None
    if firedrake_main:
        modules['firedrake.assemble'] = make_module('firedrake.assemble', restructure_base_form=object())
    else:
        modules['firedrake.assemble'] = make_module('firedrake.assemble')
    if jax:
        modules['jax'] = make_module('jax')
        modules['firedrake.ml'] = make_module('firedrake.ml')
        modules['firedrake.ml.jax'] = make_module('firedrake.ml.jax')
    else:
        modules['jax'] = None
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_supported_stack_has_no_problems(monkeypatch):
    """Firedrake main, UFL main and JAX: no problems, and the check passes."""
    install_fake_stack(monkeypatch)
    assert compat.learned_components_problems() == []
    compat.check_learned_components_support()


def test_release_ufl_is_detected(monkeypatch):
    """UFL 2026.2.x (form-level external-operator derivatives) is reported."""
    install_fake_stack(monkeypatch, ufl_main=False)
    problems = compat.learned_components_problems()
    assert len(problems) == 1 and 'UFL' in problems[0]


def test_release_firedrake_is_detected(monkeypatch):
    """Firedrake 2026.10.0 (no restructure_base_form assembly) is reported."""
    install_fake_stack(monkeypatch, firedrake_main=False)
    problems = compat.learned_components_problems()
    assert len(problems) == 1 and 'Firedrake' in problems[0]


def test_missing_jax_is_detected(monkeypatch):
    """A missing JAX is reported (and firedrake.ml.jax is then not tried)."""
    install_fake_stack(monkeypatch, jax=False)
    assert compat.learned_components_problems() == ['JAX is not installed']


def test_check_raises_with_explanation(monkeypatch):
    """The error names the problems and the installed versions, and says analytic models still work."""
    install_fake_stack(monkeypatch, ufl_main=False, firedrake_main=False, jax=False)
    with pytest.raises(compat.IncompatibleFiredrakeError) as error:
        compat.check_learned_components_support()
    message = str(error.value)
    assert 'Analytic models are not affected' in message
    assert 'JAX is not installed' in message and 'UFL' in message and 'Firedrake main' in message
    for name in ('firedrake', 'fenics-ufl', 'jax'):
        assert name in message


def test_analytic_models_do_not_import_learned_components():
    """Importing the analytic models must not import dimswe.ml (so no check, and no JAX, is needed)."""
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import dimswe.models; "
            "loaded = [m for m in sys.modules if m == 'dimswe.ml' or m.startswith('dimswe.ml.')]; "
            "assert not loaded, loaded")
    subprocess.run([sys.executable, "-I", "-c", code, repo], check=True)


def test_operator_module_refuses_unsupported_install(monkeypatch):
    """Importing the operator module on Firedrake 2026.10.0 raises the explanation, before any JAX import."""
    install_fake_stack(monkeypatch, ufl_main=False, firedrake_main=False, jax=False)
    monkeypatch.delitem(sys.modules, 'dimswe.ml.pointwise_operator', raising=False)
    with pytest.raises(compat.IncompatibleFiredrakeError, match="Analytic models are not affected"):
        importlib.import_module('dimswe.ml.pointwise_operator')


_BUILD_UNSUPPORTED = r"""
import sys
sys.path.insert(0, sys.argv[1])
import firedrake  # noqa: F401
import dimswe.ml.compat as compat

jax_before = 'jax' in sys.modules
# an unsupported install, whatever this one is
compat.learned_components_problems = lambda: ['UFL 2026.2.0 records external-operator derivatives at the form level']
from tests.gradient_helpers import build_model
try:
    build_model(sys.argv[2])
except compat.IncompatibleFiredrakeError as error:
    assert 'Analytic models are not affected' in str(error), str(error)
else:
    raise AssertionError('building a learned component did not raise IncompatibleFiredrakeError')
heavy = [m for m in sys.modules if m.startswith('dimswe.ml.') and m != 'dimswe.ml.compat']
assert not heavy, heavy
assert jax_before or 'jax' not in sys.modules, 'jax was imported'
"""


@pytest.mark.parametrize("component", ["hamiltonian", "physics"])
def test_building_learned_component_on_unsupported_install_raises_before_jax(tmp_path, component):
    """A model with a learned component fails at build time with the explanation, importing no JAX.

    Runs in a fresh interpreter with the check faked to report an unsupported stack, so it is
    meaningful on any install (and checks that nothing but dimswe.ml.compat was imported).
    """
    pytest.importorskip("firedrake")
    import yaml

    if component == "hamiltonian":
        with open("tests/mtswe-cf.cfg") as handle:
            parameters = yaml.safe_load(handle)
        parameters["model"]["hamiltonian"] = "tswe-nn"
        parameters["neural_hamiltonian"] = {"hidden": [4], "treat_as_coeffs": False}
    else:
        with open("tests/mtswe-cf-physics.cfg") as handle:
            parameters = yaml.safe_load(handle)
        parameters["model"]["forcing_terms"] = ["neuralthreewayphysics"]
        parameters["timestepping"]["termlist"] = [["model"], ["neuralthreewayphysics"]]
        parameters["neuralthreewayphysics"] = {"hidden": [4], "gamma_r": 0.001, "qprecip": 0.0001, "L": 10.0,
                                               "treat_as_coeffs": False}
    cfg = tmp_path / f"{component}.cfg"
    cfg.write_text(yaml.safe_dump(parameters), encoding="utf-8")
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    subprocess.run([sys.executable, "-I", "-c", _BUILD_UNSUPPORTED, repo, str(cfg)], check=True, cwd=repo)
