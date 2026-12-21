"""Check that the installed Firedrake, UFL and JAX support DIMSWE's learned components.

The learned components embed JAX models in UFL forms as Firedrake ``JaxOperator`` subclasses and
let UFL differentiate them like any other expression (plans/jax-nn-plan.md sections 0-2). That relies
on the expression-level chain rule for external operators in UFL main (2026.3.0.dev0 and later),
where UFL calls ``_ufl_expr_reconstruct_`` for each operand derivative, and on Firedrake main,
which assembles such forms through ``ufl.algorithms.restructure_base_form``.

UFL 2026.2.x (pinned by Firedrake 2026.10.0, the latest release when this was written) instead
differentiates external operators at the form level, as ``Action(dF/dN, dN/du)``, which needs
trial-function directions and bare-Function operands. DIMSWE's tangent-linear and second-order
adjoint steps use Function directions, and its RK stages make the operands expressions, so the
learned components cannot work there.

The check is by feature, not by version number, so it keeps working when a release includes
the new code. It is only made when a learned component is used: the analytic models never
import ``dimswe.ml``.
"""

import importlib
import importlib.metadata


class IncompatibleFiredrakeError(RuntimeError):
    """Raised when a learned component is used with an unsupported Firedrake, UFL or JAX."""


# Shown with every incompatibility message.
_ADVICE = (
    "DIMSWE's learned (JAX neural-network) components need Firedrake and UFL from their main "
    "branches (UFL 2026.3.0.dev0 or later, with the expression-level chain rule for external "
    "operators) and JAX. Analytic models are not affected: remove the learned components from "
    "the configuration, or install Firedrake main (which installs UFL main) and "
    "`pip install jax`."
)


def _distribution_version(name):
    """Return the installed version of a distribution, or 'not installed'."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def installed_versions():
    """Return the installed versions of the packages the learned components depend on.

    Returns:
        dict mapping distribution name to version string ('not installed' if missing).
    """
    return {name: _distribution_version(name) for name in ("firedrake", "fenics-ufl", "jax")}


def _has_module(name):
    """Return True if the module can be imported."""
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


def learned_components_problems():
    """Return the reasons why learned components cannot run here (empty if they can).

    Checks, by feature:

    - JAX is installed;
    - UFL has the expression-level chain rule for external operators: the module
      ``ufl.algorithms.restructure_base_form`` exists and the form-level recorder
      ``BaseFormOperatorDerivativeRecorder`` of UFL 2026.2.x is gone;
    - Firedrake assembles base forms with UFL's ``restructure_base_form``;
    - ``firedrake.ml.jax`` (Firedrake's JaxOperator) can be imported.

    Returns:
        list of human-readable problem descriptions.
    """
    problems = []
    has_jax = _has_module("jax")
    if not has_jax:
        problems.append("JAX is not installed")

    if not _has_module("ufl"):
        problems.append("UFL is not installed")
    else:
        apply_derivatives = importlib.import_module("ufl.algorithms.apply_derivatives")
        if (not _has_module("ufl.algorithms.restructure_base_form")
                or hasattr(apply_derivatives, "BaseFormOperatorDerivativeRecorder")):
            problems.append("UFL differentiates external operators at the form level "
                            "(UFL 2026.2.x or older); UFL main is needed")

    if not _has_module("firedrake"):
        problems.append("Firedrake is not installed")
    else:
        assemble_module = importlib.import_module("firedrake.assemble")
        if not hasattr(assemble_module, "restructure_base_form"):
            problems.append("Firedrake does not assemble base forms with UFL's restructure_base_form "
                            "(Firedrake 2026.10.0 or older); Firedrake main is needed")
        elif has_jax and not _has_module("firedrake.ml.jax"):
            problems.append("firedrake.ml.jax (JaxOperator) cannot be imported")
    return problems


def incompatibility_message(problems):
    """Return the full error message for a list of problems from learned_components_problems."""
    versions = ", ".join(f"{name} {version}" for name, version in installed_versions().items())
    return (_ADVICE + " Installed: " + versions + ". Problems: " + "; ".join(problems) + ".")


def check_learned_components_support():
    """Raise IncompatibleFiredrakeError unless learned components can run here.

    Call this before building any learned component (and before importing modules that need
    JAX), so that an unsupported install fails at configuration time with an explanation instead
    of deep inside UFL or Firedrake.

    Raises:
        IncompatibleFiredrakeError: with the installed versions and every problem found.
    """
    problems = learned_components_problems()
    if problems:
        raise IncompatibleFiredrakeError(incompatibility_message(problems))
