"""Field inversion and closure training (LSR, EM0, k-step rollouts), matrix free.

``dimswe.inversion.core`` holds the backend-agnostic algorithms (numpy only);
``dimswe.inversion.backends`` holds the model backends (a numpy Lorenz-96 reference,
DIMSWE/Firedrake, and a pyhommexx stub). See ``docs/field_inversion_plan.md``.
"""
