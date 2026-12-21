"""Learned (JAX neural-network) components for DIMSWE (plans/jax-nn-plan.md).

Nothing in this subpackage is imported by the analytic models, so DIMSWE runs without JAX and on
any supported Firedrake release as long as no learned component is configured. The learned
components need Firedrake and UFL from their main branches; ``dimswe.ml.compat`` checks this and
raises ``IncompatibleFiredrakeError`` with an explanation when they are used on an older install.
"""
