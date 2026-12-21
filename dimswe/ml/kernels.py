"""Pointwise JAX functions and their derived kernels (pure JAX, no Firedrake).

``PointwiseKernels`` wraps a function of one point, ``f(z, *vectors)`` with ``z`` the vector of
scalar features and ``vectors`` rank-1 operands (network weights, tangent directions), and
derives from it the functions that ``PointwiseJaxOperator`` (dimswe.ml.pointwise_operator) needs
for UFL derivatives: df/dz_i, the JVP in a vector operand, and the Jacobian in a vector operand.
Derived kernels and jitted batches over the points are cached, so that rebuilding forms reuses
the same function objects and JAX does not recompile.

Feature derivatives are canonical: mixed partials of the same function are one kernels object
whatever the order of differentiation (d2f/dz0dz1 and d2f/dz1dz0 are the same), so a form with
both gets one operator, which is evaluated once (plans/jax-nn-plan.md section 10).
"""

from .jax_setup import import_jax

jax = import_jax()
import jax.numpy as jnp  # noqa: E402


class PointwiseKernels:
    """A pointwise JAX function, its derived functions and its batched, jitted versions.

    Derived functions (feature derivatives, JVPs, Jacobians) and jitted batches are cached here,
    so rebuilding forms (each expand_derivatives makes new derivative operators) reuses the same
    function objects and JAX does not recompile.

    Attributes:
        pointwise: ``f(z, *vectors)`` of one point, z of shape (n_features,), returning out_shape.
        n_features: number of scalar feature operands.
        out_shape: value shape of f.
        name: label, extended by derivations (for logs and errors).
    """

    def __init__(self, pointwise, n_features, out_shape, name, _base=None, _partials=()):
        """Store the function and its signature; derived kernels are created on demand.

        _base and _partials are set by feature_derivative only: the kernels this one is a pure
        feature derivative of, and the sorted feature indices of that derivative.
        """
        self.pointwise = pointwise
        self.n_features = int(n_features)
        self.out_shape = tuple(int(n) for n in out_shape)
        self.name = str(name)
        self._base = self if _base is None else _base
        self._partials = tuple(_partials)
        self._derived = {}
        self._batched = {}
        self._batched_vjp = {}

    def __repr__(self):
        """Name and signature, for logs and error messages."""
        return ("PointwiseKernels(" + self.name + ", n_features=" + str(self.n_features)
                + ", out_shape=" + str(self.out_shape) + ")")

    def batched(self, in_axes):
        """Return f vmapped over the points (jitted, cached by in_axes).

        Args:
            in_axes: per vector operand, None (shared by all points) or 0 (one row per point).
        """
        key = tuple(in_axes)
        if key not in self._batched:
            self._batched[key] = jax.jit(jax.vmap(self.pointwise, in_axes=(0,) + key))
        return self._batched[key]

    def batched_vjp(self, k, in_axes):
        """Return the jitted VJP of the batch in a shared vector operand k (cached by k and in_axes).

        The returned function maps ``(cotangent, z, *vectors)`` to the gradient with respect to
        ``vectors[k]`` of ``sum(cotangent * f(z_p, vectors))`` over the points p; that operand must be
        shared by all points (in_axes[k] None). Jitting the VJP itself, not only the batch it
        differentiates, means JAX traces and compiles the pullback once instead of linearizing the
        batch on every call.

        Args:
            k: index of the vector operand.
            in_axes: as for batched().
        """
        key = (int(k), tuple(in_axes))
        if key[1][k] is not None:
            raise ValueError("VJPs are only available for vector operands shared by all points")
        if key not in self._batched_vjp:
            batch = jax.vmap(self.pointwise, in_axes=(0,) + key[1])

            def vjp(cotangent, z, *vectors):
                """Pull the cotangent at the points back to vector operand k."""
                def along(v):
                    """The batch as a function of vector operand k alone."""
                    return batch(z, *vectors[:k], v, *vectors[k + 1:])

                _, pullback = jax.vjp(along, vectors[k])
                return pullback(cotangent)[0]

            self._batched_vjp[key] = jax.jit(vjp)
        return self._batched_vjp[key]

    def _derive(self, key, make):
        """Return the cached derived kernels for key, creating them with make() once."""
        if key not in self._derived:
            self._derived[key] = make()
        return self._derived[key]

    def feature_derivative(self, i):
        """Kernels of df/dz_i (same signature and output shape), as one forward-mode JVP.

        Feature derivatives are canonical: for a kernels object that is itself a feature
        derivative, the result is the base function's partial derivative with the sorted
        multi-index, so mixed partials taken in any order are the same object.
        """
        i = int(i)
        if not 0 <= i < self.n_features:
            raise ValueError(repr(self) + " has no feature " + str(i))
        return self._base._partial(tuple(sorted(self._partials + (i,))))

    def _partial(self, partials):
        """Kernels of the partial derivative of this (base) function in the sorted feature indices.

        Built from the partial in partials[:-1] by one more forward-mode JVP in partials[-1], and
        cached here, at the base.
        """
        if not partials:
            return self

        def make():
            parent = self._partial(partials[:-1])
            f, n, i = parent.pointwise, self.n_features, partials[-1]

            def derivative_i(z, *vectors):
                """The parent partial derivative, differentiated in z_i at one point."""
                unit = jnp.zeros(n).at[i].set(1.0)
                return jax.jvp(lambda zz: f(zz, *vectors), (z,), (unit,))[1]

            name = self.name + "".join("_dz" + str(j) for j in partials)
            return PointwiseKernels(derivative_i, n, self.out_shape, name, _base=self, _partials=partials)
        return self._derive(('partial', partials), make)

    def vector_jvp(self, k):
        """Kernels of the JVP D_k f[d] in vector operand k, with d appended as the last vector."""
        def make():
            f = self.pointwise

            def jvp_k(z, *vectors):
                """D_k f(z, vectors[:-1])[vectors[-1]] at one point."""
                *operands, direction = vectors

                def along(v):
                    """f as a function of vector operand k alone."""
                    return f(z, *operands[:k], v, *operands[k + 1:])

                return jax.jvp(along, (operands[k],), (direction,))[1]

            return PointwiseKernels(jvp_k, self.n_features, self.out_shape, self.name + "_jvp" + str(k))
        return self._derive(('jvp', k), make)

    def vector_jacobian(self, k, dim):
        """Kernels of the Jacobian in vector operand k (output shape out_shape + (dim,))."""
        def make():
            f = self.pointwise

            def jacobian_k(z, *vectors):
                """df/dv_k at one point."""
                return jax.jacfwd(f, argnums=1 + k)(z, *vectors)

            return PointwiseKernels(jacobian_k, self.n_features, self.out_shape + (int(dim),),
                                    self.name + "_jac" + str(k))
        return self._derive(('jacobian', k), make)
