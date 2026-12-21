API reference
=============

One page per module, generated from the docstrings. Each page starts with summary tables of the
module's classes and functions, followed by the full entries; class entries list their base
classes, so hierarchies such as ``BracketBase`` → ``PoissonBracket`` → the concrete brackets can be
followed by clicking through.

The ``dimswe`` package re-exports most of its modules with ``from .x import *``, so in user code
``dimswe.get_model`` and ``dimswe.models.get_model`` are the same object. This reference lists every
object only under the module that defines it.

.. Every table below writes its stub pages to api/generated/ (not under version control); the
   page layout comes from _templates/autosummary/module.rst. The template must be named by its path
   relative to templates_path ("autosummary/module.rst"): a bare "module.rst" is not found and
   autosummary silently falls back to its generic base.rst, which renders empty module pages.
   The explicit template also matters for names such as dimswe.plotting.plot_elliptic, which
   autosummary resolves to the re-exported *function* of the same name; the template still
   documents the whole module by its full name.

Core model
----------

The geometric-mechanics building blocks: brackets, Hamiltonians and entropies, the variables they
act on, and the models and dynamics assembled from them.

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   dimswe.models
   dimswe.variables
   dimswe.operators
   dimswe.poisson_brackets
   dimswe.metric_brackets
   dimswe.hamiltonians
   dimswe.neural_hamiltonians
   dimswe.entropies
   dimswe.dynamics
   dimswe.dissipation
   dimswe.advection
   dimswe.advection_config

Discretization and physics
--------------------------

Meshes, discrete operators and UFL helpers, initial conditions, and the forcings that fall
outside the geometric-mechanics framework.

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   dimswe.meshes
   dimswe.transport_operators
   dimswe.dg_forms
   dimswe.metriplectic_bcs
   dimswe.ufl_helpers
   dimswe.bernstein
   dimswe.assembly
   dimswe.initial_conditions
   dimswe.tswe_initial_conditions
   dimswe.tswe_ic_helpers
   dimswe.advection_initial_conditions
   dimswe.physics
   dimswe.neural_physics
   dimswe.positivity
   dimswe.wavespeeds

Learned components
------------------

The JAX building blocks of the learned Hamiltonians and learned physics: the feature gate, the
networks and their weight files, the pointwise operators evaluated at quadrature points, and the
energy and rate networks. These modules need JAX and Firedrake/UFL main at run time (the docs are
built without them); see :doc:`../theory/neural_operators` for the design.

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   dimswe.ml.compat
   dimswe.ml.jax_setup
   dimswe.ml.networks
   dimswe.ml.weights
   dimswe.ml.point_spaces
   dimswe.ml.kernels
   dimswe.ml.pointwise_operator
   dimswe.ml.operator_cache
   dimswe.ml.energies
   dimswe.ml.rates

Time stepping
-------------

Explicit Runge–Kutta and LieSplit integrators with forward, adjoint, tangent-linear and
second-order adjoint steps, and the Butcher tableaux of the Runge–Kutta methods with their stability and
SSP analysis.

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   dimswe.timestepping
   dimswe.rk_tableaux

Optimization
------------

PDE-constrained optimization: reduced problems, discrete-adjoint gradients and
forward-over-adjoint Hessian-vector products, and the pieces every optimizer backend shares
(``optimize_common``), minimized with ``scipy.optimize`` (``optimize_scipy``), PETSc TAO
(``optimize_tao``) or PyROL (``optimize_pyrol``) in parallel, or optax (``optimize_optax``).

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   dimswe.optimize_common
   dimswe.optimize_scipy
   dimswe.optimize_tao
   dimswe.optimize_optax
   dimswe.optimize_pyrol

Elliptic problems
-----------------

Mixed FEEC solvers for Hodge Laplacian problems and eigenproblems: differential forms, boundary
conditions, harmonic forms, problem data, variable coefficients and solver configurations.

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   dimswe.elliptic
   dimswe.elliptic_eigen
   dimswe.elliptic_problems
   dimswe.elliptic_coefficients
   dimswe.elliptic_solvers
   dimswe.differential_forms
   dimswe.boundary_conditions
   dimswe.harmonic_forms
   dimswe.numerical_harmonic
   dimswe.topology

Input, output and diagnostics
-----------------------------

Configuration files, checkpoint output, diagnostics and statistics, logging and profiling.

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   dimswe.parameters
   dimswe.output
   dimswe.diagnostics
   dimswe.statistics
   dimswe.logger
   dimswe.profiling
   dimswe.numpy_helpers

Plotting
--------

Plotting routines for saved runs (``plot_model.py``).

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   dimswe.plotting.plotting
   dimswe.plotting.plot_adv_dens
   dimswe.plotting.plot_advection
   dimswe.plotting.plot_maxwell
   dimswe.plotting.plot_elliptic

Workflows
---------

Scripts and helpers for parameter sweeps, batch runs, comparisons, optimization and validation.
Each script module is also a command-line entry point; see the workflows guide for how they fit
together.

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :nosignatures:

   workflows.common
   workflows.opt_helpers
   workflows.losses
   workflows.generate_cfgs
   workflows.run_batch
   workflows.compare_runs
   workflows.optimize_params
   workflows.steady_state
   workflows.validate
   workflows.learned
   workflows.pretrain_nn
   workflows.make_teacher_weights
   workflows.plot_validation
   workflows.compare_optimizers
   workflows.profile_hvp
   workflows.elliptic_convergence
   workflows.advection_convergence
   workflows.elliptic_solver_scaling
