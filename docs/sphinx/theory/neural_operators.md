# Learned components: pointwise neural operators

% Written from dimswe/ml/*.py, dimswe/neural_hamiltonians.py, dimswe/neural_physics.py, the
% network-weight parts of dimswe/timestepping.py and dimswe/optimize_common.py, and plans/jax-nn-plan.md.
% Keep in sync with them. Labels are prefixed with "nn-" because Sphinx labels are global.

DIMSWE can replace two parts of the thermal shallow water models by neural networks written in JAX:

- the **internal or potential energy** of the Hamiltonian (`model.hamiltonian: tswe-nn` or `mtswe-nn`,
  the {ref}`cfg-neural-hamiltonian` block; see {ref}`metri-learned-hamiltonians`);
- the **condensation, evaporation and autoconversion rates** of the moist physics (the
  `neuralthreewayphysics` forcing term, the {ref}`cfg-neuralthreewayphysics` block; see
  {ref}`metri-learned-physics`).

The network weights are model parameters with discrete-adjoint gradients and Hessian-vector products, so
they are trained with the same optimization stack and workflow as the scalar coefficients
({doc}`optimization`, {doc}`hessian_vector_products`, {doc}`../user_guide/workflows`). This page describes
how a network enters a UFL form, how it is differentiated, and why the learned models keep the conservation
properties of the analytic ones.

```{note}
The learned components need JAX (Firedrake's `jax` extra) and Firedrake and UFL from
their `main` branches ({doc}`../install_firedrake_main`). {py:mod}`dimswe.ml.compat` checks this by
feature before anything is built, and raises `IncompatibleFiredrakeError` with an explanation on other
installs. The analytic models never import {py:mod}`dimswe.ml`, so they run without JAX and on Firedrake
releases.
```

(nn-principles)=
## Structure first

A network only replaces a **pointwise** quantity that the analytic model computes from the local state: an
energy density, or a conversion rate. Everything that carries the structure of the model stays analytic:

- the Poisson brackets, and with them the transport, vorticity and Coriolis terms;
- the kinetic energy. It is never learned, and the velocity or momentum is never a network input, so the
  mass flux $F = h v$ (CF) and the velocity $u = m/h$ (LP) stay exactly analytic;
- the antisymmetric source structure of the moist physics and its positivity caps.

The default architectures (`residual`) are corrections that start at zero, so an untrained learned model is
exactly the analytic model. That is the main correctness anchor of the tests, and a natural starting point
for training.

Only smooth activations are offered (`tanh`, `softplus`, ...). A learned Hamiltonian's functional derivative
is already a first derivative of the network, the adjoint step needs the second and Hessian-vector products
the third; ReLU has zero second derivative almost everywhere. Everything runs in float64 with explicit
seeds.

(nn-pointwise)=
## Pointwise operators

(nn-point-spaces)=
### Point spaces

A network is evaluated at the quadrature points of one rule, not in a finite element space.
{py:class}`~dimswe.ml.point_spaces.PointSpace` pairs a quadrature rule with Firedrake `Quadrature` element
spaces on its points and the measure $\mathrm{d}x_P$ that integrates with exactly that rule. A network
$N$ evaluated into such a space holds its values at exactly the points where a form using $\mathrm{d}x_P$
evaluates its integrand:

$$
\int_\Omega N\big(z(x)\big)\,\phi(x)\,\mathrm{d}x_P \;=\; \sum_q w_q\, N\big(z(x_q)\big)\,\phi(x_q),
$$

so "pointwise network" means "integrand evaluated by the network", with no projection or interpolation
error. The learned terms are always integrated with their point space's measure.
{py:func}`~dimswe.ml.point_spaces.get_point_space` uses the rule of DIMSWE's physics measure: the GLL rule of
the CG degree with `lump_mass`, and otherwise the default rule of degree $2r + 2$ for order $r$ (or the
block's `quadrature_degree`).

(nn-evaluation)=
### Evaluation

{py:class}`~dimswe.ml.pointwise_operator.PointwiseJaxOperator` is a Firedrake `JaxOperator` (an
`MLOperator` external operator) that evaluates a JAX function of one point, $f(z, \theta)$, at every
quadrature point of a point space. Its operands are

- **features**: scalar UFL expressions, such as $h/H_0$ or $S/(g h)$, or the stage expressions
  $x_k + \Delta t \sum_j a_{ij} F_j$ that the Runge–Kutta integrators substitute with `replace()`. They are
  evaluated at the points and stacked into $z$;
- **vector operands**: Functions on a vector Real space, such as the network weights $\theta$, which are
  shared by all points (or vector-valued expressions, which are evaluated per point).

The batch over the points is `jax.jit(jax.vmap(f))`, built once per function and cached
({py:class}`~dimswe.ml.kernels.PointwiseKernels`), so rebuilding forms does not recompile. The
operators of one form are evaluated together in one jitted function, and forms with the same
operators (the same residual at every Runge–Kutta stage) share that function, so it is compiled
once; compiled programs are also kept on disk for later runs (see {doc}`../getting_started`). Each
rank evaluates only its own points.

Firedrake evaluates an external operator on every assembly of a form that contains it, and a time
step assembles many forms with the same operators, or with operators of the same features (the
projections of $B_h$ and $B_S$, the adjoint and second-order forms with their higher derivatives,
the three rates of the physics). Each point space therefore has a cache
({py:mod}`dimswe.ml.operator_cache`): the features of one tuple of expressions are interpolated once
for all operators that use them, and an operator is not evaluated again while none of the Functions,
Constants or weights it reads has changed. Changes are detected with Firedrake's data versions,
and the decision to recompute is taken collectively over the ranks. `DIMSWE_JAX_OPERATOR_CACHE=0`
turns the cache off. The features of one tuple are interpolated together, as one vector-valued
expression, with a persistent assembler.

Forms that DIMSWE assembles repeatedly (stage residuals, projections, increments) do not go through
Firedrake's external-operator assembly, which repeats symbolic work on every call: their
derivatives are expanded once, each operator is replaced once by a value Function shared by all
forms that contain it ({py:class}`~dimswe.ml.pointwise_operator.FormOperatorValues`), and those
Functions are rewritten before an assembly only when the operator values changed. The forms are
then assembled like analytic ones. The operators of one form are evaluated together
({py:class}`~dimswe.ml.pointwise_operator.FusedEvaluation`): one cache check, and one jitted JAX
call with a `vmap` per operator, in which XLA can share the network's forward pass between the
value, its derivatives and its JVPs.

(nn-linearization)=
### Symbolic linearization

DIMSWE differentiates every form symbolically: the adjoint is `action(adjoint(derivative(...)))` of the
stage residuals, and the tangent-linear and second-order adjoint steps are UFL directional derivatives of
those, in `Function` directions and with stage expressions as operands. A learned energy needs derivatives
of the network up to third order. Firedrake's `MLOperator` assembles at most first derivatives, as dense
Jacobians of the whole dof vector, with `Function` operands only, so that path cannot be used.

Instead, derivatives never reach Firedrake's external-operator assembly. UFL `main` differentiates an
external operator by the chain rule, calling the operator's `_ufl_expr_reconstruct_` with a raised
derivative index and the operand's direction. `PointwiseJaxOperator` intercepts that call and returns an
ordinary UFL expression instead. For a direction $\delta u$ of the state,

$$
\frac{\mathrm{d}}{\mathrm{d}\epsilon} N_f\big(z(u + \epsilon\,\delta u)\big)\Big|_{\epsilon=0}
\;=\; \sum_i N_{\partial_i f}\big(z(u)\big)\; \mathrm{D}z_i(u)[\delta u],
$$

where $N_{\partial_i f}$ is another `PointwiseJaxOperator`, of the feature derivative $\partial f/\partial z_i$
(a JAX JVP of $f$ in a unit vector), and $\mathrm{D}z_i(u)[\delta u]$ is the UFL derivative of the feature
expression. In a weight direction $\delta\theta$:

- if $\delta\theta$ is a `Function` (a tangent, as in Hessian-vector products), the result is the operator
  of the JVP $\mathrm{D}_\theta f(z, \theta)[\delta\theta]$, with $\delta\theta$ as an extra vector operand,
  so the $n_\text{points} \times n_\theta$ Jacobian is never formed;
- if it contains an `Argument`, the result is $J_\theta \cdot \delta\theta$, with $J_\theta$ the Jacobian
  operator. The weights never get `Argument` directions (see below), so DIMSWE never forms it.

Mixed partial derivatives are canonical: $\partial_0\partial_1 f$ and $\partial_1\partial_0 f$ are the same
kernels, and so the same operator. The derived operators are of the same class, so derivatives of any order
are plain UFL again: `derivative`, `adjoint`, `action` and `replace` work unchanged, Jacobian matrices are ordinary sparse matrices (a feature
derivative is a pointwise scalar times a UFL expression), and only forward evaluations are ever assembled.
No `Argument` ever enters an operator.

(nn-weights)=
### Weights, gradients and Hessian-vector products

The flat weight vector of a network lives in one Function on `VectorFunctionSpace(mesh, 'R', 0, dim=n)`
({py:mod}`dimswe.ml.weights`), replicated on every rank. Firedrake has no `Argument` on a vector Real space,
so UFL cannot build a gradient with respect to the weights. They get their own gradient path,
{py:class}`~dimswe.ml.pointwise_operator.ParameterGradient`, a JAX vector-Jacobian product. For a functional
$\mathcal{F}$ that depends on the weights through operators $N^{(k)}(\theta)$,

$$
\frac{\mathrm{d}\mathcal{F}}{\mathrm{d}\theta}
\;=\; \sum_k \Big(\frac{\partial \mathcal{F}}{\partial N^{(k)}}\Big)^{\!\top} \frac{\partial N^{(k)}}{\partial \theta}:
$$

the operators are replaced by the components of one mixed Function of their values, all cotangents
$\partial\mathcal{F}/\partial N^{(k)}$ are assembled together as one 1-form on that mixed space, and one
jitted JAX gradient of $\sum_k \langle \partial\mathcal{F}/\partial N^{(k)}, N^{(k)}(\theta)\rangle$ pulls them all
back to the weights. The result is summed over the ranks (an MPI allreduce), so every rank holds the same
gradient.

In the time stepper, $\mathcal{F}$ is the sum of the adjoint-weighted stage residuals of a step, so the
weight gradient is one more increment of the existing adjoint sweep, next to the coefficient increment.
For Hessian-vector products, the directional derivative of the same functional along all tangents (state,
stages, coefficients and weights) and the second-order adjoints is built once with UFL; its weight gradient
is the weight part of the Hessian-vector product increment. The optimizer vector is
$[\text{coefficients}, \theta_1, \theta_2, \ldots]$ (`get_parameter_size`), so every `scipy.optimize` method
DIMSWE supports, first or second order, trains the weights. The scalar coefficients of a learned block, such
as the residual scale $\varepsilon$ or the physics' $L$, stay ordinary DIMSWE coefficients.

(nn-conservation)=
## Why conservation is kept

(nn-energy)=
### Energy

The learned Hamiltonian is the analytic one with part of the energy density replaced,

$$
H_h(x) \;=\; \int_\Omega \mathcal{H}_\text{analytic}(x)\,\mathrm{d}x \;+\; \int_\Omega e_\theta(h, S[, b])\,\mathrm{d}x_P,
$$

and its discrete functional derivatives are $L^2$ projections that integrate each part with the measure of
that part:

$$
\int_\Omega B_h\,\phi\,\mathrm{d}x \;=\; \int_\Omega \partial_h\mathcal{H}_\text{analytic}\,\phi\,\mathrm{d}x
\;+\; \int_\Omega \partial_h e_\theta\,\phi\,\mathrm{d}x_P \quad\text{for all } \phi,
$$

and the same for $B_S$. Here $\partial_h e_\theta$ is the feature derivative of the same pointwise function, so
for every discrete variation $\delta x$, $\mathrm{d}H_h[\delta x] = \langle B, \delta x\rangle$ exactly: the
projected $B$ is the exact discrete variational derivative of the discrete energy, as for the analytic
Hamiltonian. The brackets see the energy only through $B$, and the Poisson bracket is antisymmetric, so

$$
\frac{\mathrm{d}H_h}{\mathrm{d}t} \;=\; \langle B, \mathcal{J}(x)\,B\rangle \;=\; 0
$$

whatever the energy is. The cancellation is the one of the analytic model
({ref}`metri-properties`), so it has the same discrete requirement: every bracket integral uses one
quadrature rule (`spatial-discretization.quadrature_degree`, default $3r$, or the GLL rule with `lump_mass`).
The semi-discrete learned dynamics conserve the learned energy to round-off, and the explicit time
integration up to its discretization error, as in the analytic model. Mass is conserved exactly as before,
since the transport terms are unchanged.

(nn-water)=
### Water

The learned physics keeps the structure of `threewayphysics`: the network only gives three nonnegative rates
$C, E, A$, and the sources are built from them in UFL,

$$
S_v = E - C, \qquad S_c = C - E - A, \qquad S_r = A, \qquad S_b = E - C,
$$

as one integrand on one measure (the point space's). So $S_v + S_c + S_r = 0$ at every quadrature point,
and testing the three water equations with the constant function gives a zero total source: total water
$\int (Q_v + Q_c + Q_r)\,\mathrm{d}x$ is conserved discretely, by any network. The caps
$C \le \max(0, q_v/\Delta t)$, $E \le q_c/\Delta t$ and $A \le \max(0, q_c/\Delta t - E)$, applied in UFL after
the network, keep $q_v$ and $q_c$ nonnegative over one Euler step of length $\Delta t$.

(nn-architectures)=
## Architectures

The networks are frozen dataclasses in {py:mod}`dimswe.ml.networks`. Their fields are their configuration,
which is saved next to the weights, so a weights file cannot be loaded into a different network. Inputs are
nondimensionalized with fixed, untrained scales.

(nn-energy-architectures)=
### Learned energy

{py:class}`~dimswe.ml.energies.LearnedEnergyDensity` is $e_\theta = g H_0^2\,\mathrm{NN}_\theta(\text{features})$
($g H_0^2$ is the scale of the analytic internal energy $hS/2$). `energy_part: internal` learns $hS/2$ and keeps
$S b$ analytic; `energy_part: potential` learns $hS/2 + S b$, with $b/H_0$ as an extra input.

| `architecture` | learned density | features | starts at |
| --- | --- | --- | --- |
| `residual` (default) | analytic term $+\ \varepsilon\,\mathrm{NN}_\theta$, an MLP with a zero last layer; $\varepsilon$ is `residual_scale`, optionally optimized | $h/H_0$, $S/(g h)$ | the analytic model |
| `mlp` | $\mathrm{NN}_\theta$, a full MLP | $h/H_0$, $S/(g h)$ | a random energy (or pretrained weights) |
| `icnn` | $\mathrm{NN}_\theta$, convex in $(h, S)$ | $h/H_0$, $S/(g H_0)$ | a random convex energy (or pretrained weights) |

The ICNN ({py:class}`~dimswe.ml.networks.ICNN`) is partially input-convex: it has positive weights on its
hidden states (through a softplus) and convex, increasing activations, so its output is convex in its first
inputs for any value of the others. Its features are affine in $(h, S)$, so the density is convex in
$(h, S)$ and its Hessian is positive semidefinite, as a hyperbolic linearization needs. The topography $b$ is a non-convex conditioning input. A zero-output start is not possible with
positive weights, so `mlp` and `icnn` are meant to start from pretrained weights (`workflows/pretrain_nn.py`).

(nn-rate-architectures)=
### Learned rates

{py:class}`~dimswe.ml.rates.PhysicsRate`: one MLP with three outputs $N_C, N_E, N_A$ (one weights vector) of
the features $(q_v/q_0, q_c/q_0, q_r/q_0, s/g - 1, h/H_0 - 1, q_\text{sat}/q_0, b/H_0)$, with $s = S/h$ and the
analytic saturation mixing ratio $q_\text{sat}$ computed in UFL and passed in, so the network learns a
correction rather than the thermodynamics. Each rate is its own scalar operator.

| `mode` | rates | scalar coefficients | starts at |
| --- | --- | --- | --- |
| `residual` (default) | analytic rate $\times \exp(N_k)$, zero last layer | `gamma_r`, `qprecip`, `L` | the analytic physics |
| `rates` | $r_0\,\mathrm{softplus}(N_k)$, with $r_0$ = `rate_scale` | `L` | a random positive rate (or pretrained weights) |

Both modes give nonnegative rates before the caps.

(nn-training)=
## Training and verification

A learned block's weights are trained like any coefficient: the optimization spec's `networks` entry
chooses which networks are trained and scaled (`{fixed: true}`, `{scale: ...}`), `weight_decay` adds
$\tfrac{\lambda}{2}\lVert\theta - \theta_0\rVert^2$, and the trained weights are written as `.npz` files that
later runs load with `weights_file`. `workflows/pretrain_nn.py` fits a network offline to the analytic part it
replaces, and `workflows/make_teacher_weights.py` writes the truth of a twin experiment. See "Learned
components" in {doc}`../user_guide/workflows`.

**Which optimizer.** The weights are replicated parameters, so every optimizer backend can train them, on any
number of ranks ({ref}`opt-methods`):

- **optax** first-order methods (`adam` and its relatives) for warm starts and for many weights: they are cheap
  per iteration and robust far from the optimum. Their learning rate is in the scaled variables, and
  `partition` gives the scalar coefficients of a learned block their own rate. `shampoo` and `soap`
  precondition each layer with Kronecker factors and are experimental.
- **L-BFGS** (SciPy `L-BFGS-B`, TAO `lmvm`/`blmvm`, PyROL `lbfgs`) for polishing a trained network.
- **Newton methods with weight HVPs** (TAO `bntr`, PyROL `trust-region`, SciPy `trust-constr`) when a few
  accurate steps are worth an HVP sweep each, near the optimum or for small networks.

`stages` chains them in one job, for example Adam for a few hundred steps and then TAO `bntr`, each stage
starting from the weights the last one reached. Training the weights together with an initial-state field
(`coeffs+ic-field`) needs TAO or PyROL on more than one rank, since the state is distributed.

**Weight decay.** `weight_decay` adds $\tfrac{\lambda}{2}\lVert\theta - \theta_0\rVert^2$ to the loss, so every
backend sees it, in the gradient and in the HVPs, and it pulls the weights towards their initial values
$\theta_0$ (zero for the residual architectures' last layer). optax's `adamw` (and `shampoo`/`soap` with a
nonzero `weight_decay` of their own) instead apply a decoupled decay inside the update: they shrink every
parameter they update (in the scaled variables, towards zero) without changing the loss, so the reported loss
does not include it, and `partition` decides which segments they apply to. The two cannot be combined in one job:
the weights would be decayed twice.

The tests check every piece against an analytic reference:

- Taylor tests of the operators' derivatives, and of the gradients and Hessian-vector products in the
  coefficients, the weights and the initial state;
- the learned Hamiltonian and physics with the network replaced by the analytic function written in JAX,
  which must reproduce the analytic model's states, gradients and Hessian-vector products to round-off;
- energy conservation of the semi-discrete learned dynamics (with upwinding, with and without lumped mass)
  and water conservation of the learned physics;
- the same gradients and HVPs on several MPI ranks.

Limitations: the H1 model (`advdens-cf-h1`) takes gradients of raw functional derivatives, not projected
ones, so it cannot use the learned Hamiltonians. Optimizing initial-condition fields on more than one rank
needs the TAO or PyROL backend, as for the analytic models. JAX's CPU threads are limited by binding the MPI ranks to cores, not by
`OMP_NUM_THREADS` (see {doc}`../getting_started`).
