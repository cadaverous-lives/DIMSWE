# PDE-constrained optimization

% Written from dimswe/optimize_common.py, dimswe/optimize_scipy.py, dimswe/optimize_tao.py,
% dimswe/optimize_pyrol.py, dimswe/optimize_optax.py, dimswe/timestepping.py and the design notes in
% docs/hessian_vector_products.md. Keep in sync with them. Labels are prefixed "opt-".

DIMSWE fits model parameters to data by minimizing a misfit between model trajectories and observations,
subject to the discrete model equations. Gradients come from the **discrete adjoint**, and Hessian-vector
products from a **forward-over-adjoint** sweep (tangent-linear forward, combined first- and second-order
adjoint backward). Both are exact derivatives of the discrete objective, so first- and second-order methods
of four optimizer backends can use them: SciPy, PETSc TAO, PyROL and optax ({ref}`opt-methods`), the second
two also with controls distributed over MPI ranks ({ref}`opt-parallel`). The per-step building blocks are described in
{doc}`time_stepping`; the full derivation, mapped to the code step by step, is in
{doc}`hessian_vector_products`. The optimization workflow that drives all of this from spec files is
described in {doc}`../user_guide/workflows`.

(opt-problem)=
## The optimization problem

The discrete model advances a state $x_n$ with a time step $x_{n+1} = N(x_n; \theta)$ ({doc}`time_stepping`),
with model coefficients $\theta$ (for example the hyperviscosity or moist-physics parameters with
`treat_as_coeffs: true`). The data are split into **blocks** $b = 1,\dots,B$: block $b$ starts at an initial
state $x_0^b$ and is compared with data $d_n^b$ at observation steps $n \in \mathcal{O}$. The objective is

```{math}
:label: opt-objective

J(\theta, x_0^1, \dots, x_0^B) = \sum_{b=1}^{B}\sum_{n\in\mathcal{O}} \ell\big(x_n^b - d_n^b\big),
\qquad
\ell(e) = \frac{\sigma}{2}\sum_{\text{var}} w_{\text{var}}\,\lVert e_{\text{var}}\rVert_{L^2}^2,
```

with optional per-variable weights $w$ and a scale $\sigma$
({py:class}`~dimswe.optimize_common.ObservationL2Objective`; {py:class}`~dimswe.optimize_common.L2Objective` is the
unweighted final-state case). The three loss types of the workflow are choices of blocks and observation
steps: *final* (one block, the last step), *windowed* (several blocks restarted from the data, each compared at
its end) and *trajectory* (one block, every $K$ steps).

The **optimization type** selects the parameters:

| `opt_type` | Parameters | Initial states |
| --- | --- | --- |
| `coeffs` | the model coefficients $\theta$ | from the data |
| `ics` | the discrete initial states $x_0^b$ | the parameters |
| `coeffs+ics` | both | the parameters |
| `ic-params` | parameters $p$ of an analytic initial condition | $x_0 = x_0(p)$ |

For `ic-params`, {py:class}`~dimswe.optimize_common.ParametricInitialCondition` replaces named entries of the
`initial-conditions` cfg block by real-valued Functions and projects the initial-condition expressions onto
the state space, so $x_0(p)$ and its derivatives in $p$ come from UFL.

(opt-reduced)=
## Reduced problem

The optimizer sees a vector $z$ of **free, scaled** parameters. {py:class}`~dimswe.optimize_common.ReducedProblem` maps it to the
full parameter vector $X$ with a mask $P$ of free entries and scaling factors $S$:

$$
X = X_0 + P S z, \qquad
\nabla_z J = S P^T \nabla_X J, \qquad
H_z = S P^T H_X P S .
$$

Fixed entries keep their start values and get a zero direction. The objective and gradient are memoized on
the last point; bounds are mapped to the scaled variables. `ReducedProblem` also counts the actual
evaluations (`nfev`, `njev`, `nhvp`), which the workflow reports.

**Inner product of field variables.** An optimizer measures steps and gradients with the Euclidean inner
product of $z$. For a discretized field $x$ (an initial state, a DG0 coefficient) that is the sum over its dofs,
which grows with the mesh and weighs every dof alike, so quasi-Newton methods need more iterations on finer or
more graded meshes. The natural inner product is the $L^2$ one, $x^T M y$. With the lumped mass
$M \approx \operatorname{diag}(m_i)$ it is obtained as a change of variables, through the scaling:

$$
S_i = s_i \sqrt{|\Omega| / m_i}
\quad\Longrightarrow\quad
z^T z = \frac{1}{|\Omega|} \sum_i m_i \Bigl(\frac{x_i}{s_i}\Bigr)^2 \approx \frac{1}{|\Omega|}\int_\Omega \Bigl(\frac{x}{s}\Bigr)^2\,\mathrm{d}x ,
$$

with $s_i$ the variable's own scale. Then $\nabla_z J$ is the $L^2$ Riesz representative of the gradient, and a
gradient-norm test is the $L^2$ dual norm, for every backend alike
({py:func}`~dimswe.optimize_common.lumped_l2_scaling`; the workflow's `optimizer.inner_product: auto`). The lumped
mass is exact for DG0 and for DG on Gauss-Legendre points (the spectral variant, whose basis is $L^2$-orthogonal
on affine cells), and spectrally equivalent to the consistent mass for P1/Q1 and Gauss-Lobatto-Legendre
elements. Spaces whose mass rows do not sum to positive values (higher-order Lagrange on simplices) are
rejected, and so are H(div) and H(curl) spaces such as the CF velocity: for a Piola-mapped basis
$\int_\Omega \phi_i \cdot (1, \dots, 1)\,\mathrm{d}x$ is not a mass, and its sign follows the mesh's orientations.

**The mass diagonal.** `optimizer.inner_product: diagonal`
({py:func}`~dimswe.optimize_common.diagonal_l2_scaling`) uses $m_i = M_{ii} = \int_\Omega \phi_i \cdot \phi_i\,\mathrm{d}x$
instead, the diagonal of the consistent mass, which is positive for every basis. On shape-regular meshes
$\operatorname{diag}(M)$ is spectrally equivalent to $M$, with constants that depend on the element and its degree
but not on the mesh, so the optimizer's geometry is again mesh independent (for P2 in 1D the condition number of
$\operatorname{diag}(M)^{-1/2} M \operatorname{diag}(M)^{-1/2}$ is 2.5 on any mesh). Unlike the lumped mass it is
not exact for constants, so $z^T z$ is the mean square only up to such a constant. Where $M$ is diagonal (DG0, DG
on Gauss-Legendre points, GLL elements with `lump_mass`) both give the same factors; for the LP state they agree
exactly, and for the CF state `diagonal` is the one that applies.

(opt-gradient)=
## Gradient: the discrete adjoint

For one block, introduce adjoints $\lambda_n$ for the step equations. Differentiating the Lagrangian of
{eq}`opt-objective` gives the backward recursion

```{math}
:label: opt-adjoint

\lambda_N = s_N, \qquad
\lambda_n = \Big(\frac{\partial N}{\partial x}(x_n)\Big)^T \lambda_{n+1} + s_n \quad (n = N-1, \dots, 0),
```

with the observation sources $s_n = \partial\ell/\partial x\,(x_n - d_n)$ for $n\in\mathcal{O}$ and $s_n = 0$
otherwise (observations lie in $1,\dots,N$, so $s_0 = 0$), and the gradient

$$
\nabla_\theta J = \sum_{b}\sum_{n=0}^{N-1} \Big(\frac{\partial N}{\partial \theta}(x_n^b)\Big)^T \lambda_{n+1}^b,
\qquad
\nabla_{x_0^b} J = \lambda_0^b .
$$

The transposed Jacobian products are the timestepper's adjoint step (`take_adjoint_step`,
{ref}`ts-linearized`), so the gradient is the exact derivative of the discrete objective, up to the
tolerance of the stage solves.

**Primal and dual.** In the code, $\lambda_n$ is stored as a primal Function, and its dual vector is
$M\lambda_n$, which is what the reverse sweep accumulates: the observation sources $s_n$ are assembled as dual
vectors (`source_form`) and added to $\lambda$ after a mass solve. The initial-state gradient returned to the optimizer
is the dual vector $M\lambda_0$, the gradient with respect to the degrees of freedom of $x_0$.
For `ic-params`, the chain rule through $x_0(p)$ gives $\nabla_p J = T^T M\lambda_0$, with the tangents
$T = \partial x_0/\partial p$ ({py:meth}`~dimswe.optimize_common.ParametricInitialCondition.backward`).

(opt-tlm)=
## Tangent-linear model

For a direction $v = (\dot\theta, \dot x_0)$ in parameter space, the tangent-linear model propagates the
state perturbation $w_n = \partial x_n/\partial X \cdot v$:

```{math}
:label: opt-tlm

w_0 = \dot x_0, \qquad
w_{n+1} = \frac{\partial N}{\partial x}(x_n)\, w_n + \frac{\partial N}{\partial\theta}(x_n)\,\dot\theta .
```

$\dot x_0$ is the initial-state direction for `ics` and `coeffs+ics`, $T\,\dot p$ for `ic-params`, and zero for
`coeffs`; the coefficient direction $\dot\theta$ is constant in time. Each step is the timestepper's
`take_tangent_step`. The tangent trajectory is not an output in itself, but the input of the second-order
adjoint.

(opt-hvp)=
## Hessian-vector products

Differentiating the adjoint recursion {eq}`opt-adjoint` in the direction $v$ gives the **second-order adjoint**
$\dot\lambda_n = \partial\lambda_n/\partial X \cdot v$:

```{math}
:label: opt-soa

\dot\lambda_N = \dot s_N, \qquad
\dot\lambda_n = \Big(\frac{\partial N}{\partial x}\Big)^T \dot\lambda_{n+1}
+ \Big[\frac{\partial^2 N}{\partial x^2} w_n + \frac{\partial^2 N}{\partial x\,\partial\theta}\dot\theta\Big]^T \lambda_{n+1}
+ \dot s_n,
```

with $\dot s_n = (\partial^2\ell/\partial x^2)\, w_n$ at the observation steps, and the Hessian-vector product is

$$
(H v)_{x_0} = \dot\lambda_0, \qquad
(H v)_\theta = \sum_{n} \Big(\frac{\partial N}{\partial\theta}\Big)^T \dot\lambda_{n+1}
+ \Big[\frac{\partial^2 N}{\partial\theta\,\partial x} w_n + \frac{\partial^2 N}{\partial\theta^2}\dot\theta\Big]^T \lambda_{n+1}.
$$

The bracketed terms are second derivatives of the step contracted with the first-order adjoint: they are
never formed as matrices. One reverse step computes them, together with the first-order step, as directional
derivatives of the stage forms (`take_second_order_adjoint_step`, {ref}`ts-linearized`). The losses are
quadratic in the mismatch, so $\dot s_n$ is the observation source evaluated at $w_n$.

For `ic-params`, $x_0(p)$ is nonlinear in $p$, which adds a curvature term:

$$
H_p\,\dot p = T^T \big(H_{x_0}\, T\dot p\big) + \Big[\sum_j \dot p_j\, \frac{\partial^2 x_0}{\partial p_j\,\partial p_k}\Big]_k^T M\lambda_0 .
$$

The full Hessian is never assembled, so scipy methods that need it (`dogleg`, `trust-exact`) are not
supported.

(opt-implementation)=
## Implementation

{py:class}`~dimswe.optimize_common.Lagrangian_ODEConstrainedOptimization` implements `obj`, `jac` and `hessp` on the
full parameter vector, and `full_hessp` / `reduced_problem` connect them to the optimizer backends:

- **`obj`** integrates every block with `compute_states`, storing every state $x_0,\dots,x_N$ (full
  trajectory storage), and assembles the loss at the observation steps.
- **`jac`** runs the forward pass, assembles the observation sources $s_n$ (before the sweep, which may
  reuse the state storage), then runs the reverse sweep {eq}`opt-adjoint` with `take_adjoint_step`, summing the
  coefficient increments over steps and blocks.
- **`hessp`** (`_hvp_sweep`) runs the state and the tangent together (`compute_states_and_tangents`,
  storing both trajectories), assembles the first- and second-order observation sources, and then runs **one
  combined reverse sweep** that advances $\lambda$ and $\dot\lambda$ together with
  `take_second_order_adjoint_step`. Each HVP therefore also yields the gradient. A failed HVP clears the
  coefficient direction, so no stale direction can leak into a later evaluation.

**Cost and reuse.** Without reuse, an HVP costs about twice a gradient. Two mechanisms reduce this
({ref}`ts-reuse`): stage reuse within LieSplit steps, and the **stage checkpoint** (`checkpoint: stages`,
the default for explicit integrators). With the checkpoint, `jac` stores the forward stages and the stage
adjoints of every step, and an HVP at the same point (checked bitwise on every rank) restores them, solving
only the tangent and second-order adjoint stages. Optimizers such as Newton-CG evaluate one gradient followed
by many HVPs at each point, which is the case this targets. For `ic-params`, the initial state, tangents and
second tangents are cached per parameter point and projected with persistent, pre-factored projectors.

(opt-parallel)=
## Parallel runs

The model's fields are distributed over the MPI ranks, and so are the controls that live on them. The
reduced vector $z$ is therefore made of **segments** ({py:class}`~dimswe.optimize_common.Segment`) of two
layouts:

| Control | Segment | Layout |
| --- | --- | --- |
| model coefficients (`coeffs`) | `coeffs` | replicated: every rank holds all of them |
| network weights | `weights:<block>.weights` | replicated |
| initial-condition parameters (`ic-params`) | `ic-params` | replicated |
| initial states (`ics`, the workflow's `ic-field`) | `ic:<block>` | **distributed**: each rank holds its own dofs |
| steady field parameters (DG0) | the field's | **distributed** |
| combinations (`coeffs+ics`) | both kinds, in that order | mixed |

Gradients and HVPs follow the same layouts: initial-state gradients are rank-local dual vectors, while the
coefficient, weight and `ic-params` parts are summed over ranks and so identical on every rank. Every inner
product, norm and maximum of $z$ is then a **global** reduction (`global_dot`, `global_norm`,
`global_max_abs`, `segment_norms`), in which a replicated entry counts once and a distributed entry once on
its own rank.

Three rules keep the ranks in step. Every evaluation is collective, so the objective memo is too: a rank
answers from its memo only if every rank has a hit, so a point that changed on one rank only is evaluated
again everywhere instead of leaving one rank in a solve the others never enter. Replicated entries must
stay identical on every rank; `DIMSWE_CHECK_REPLICATED=1` makes every evaluation check that, which the MPI
tests switch on. And a backend that keeps the whole vector on every rank cannot optimize a distributed
one: {py:func}`~dimswe.optimize_common.require_layout_supported` rejects that combination before any
evaluation.

The parallel speed-up is in the PDE solves; the optimizer's own linear algebra is negligible. What the
parallel backends add is that problems with distributed controls can use those parallel solves at all.
Run one MPI rank per core, with `OPENBLAS_NUM_THREADS=1`, so that BLAS threads do not compete with the ranks.

(opt-methods)=
## Optimizer backends

{py:func}`~dimswe.optimize_common.run_minimize` runs a {py:class}`~dimswe.optimize_common.ReducedProblem` with
one of four backends, each in its own module. Method names, options and stopping tests are the backend's
own; each backend's {py:class}`~dimswe.optimize_common.MethodTable` lists its methods, which of them use or
require HVPs and which take bounds, and a method that cannot honour the problem's bounds is an error
(SciPy keeps its own behaviour, below).

| Backend | Module | Distributed controls | Second-order methods (HVPs) | Notes |
| --- | --- | --- | --- | --- |
| SciPy | {py:mod}`~dimswe.optimize_scipy` | no | `Newton-CG`, `trust-ncg`, `trust-krylov`, `trust-constr` | the default; only `trust-constr` combines HVPs and bounds |
| PETSc TAO | {py:mod}`~dimswe.optimize_tao` | yes | `nls`, `ntr`, `ntl` and the bounded `bnls`, `bntr`, `bntl`, `tron` | comes with Firedrake |
| PyROL | {py:mod}`~dimswe.optimize_pyrol` | yes | `newton-krylov`, `trust-region` (Lin-More with bounds) | optional `rol-python` |
| optax | {py:mod}`~dimswe.optimize_optax` | no | none | first-order methods, `lbfgs`, `shampoo`, `soap`; needs JAX |

**Distributed controls.** TAO and PyROL work on a PETSc `Vec` on the problem's communicator
({py:class}`~dimswe.optimize_common.ReducedVecMap`): each rank owns its distributed entries, and rank 0 also
owns the replicated ones, so the Vec's own dot products and norms are the global ones above. Initial states,
steady DG0 fields and combinations with coefficients and network weights therefore run on any number of
ranks. SciPy and optax keep the whole vector on every rank: they run replicated-only problems (coefficients,
weights, `ic-params`) redundantly on every rank, which gives identical iterates because the gradients are
identical, and refuse distributed ones on more than one rank.

**Stopping.** The backends stop differently, so the same tolerances are not the same tests:

- `gtol` is a max-norm test for SciPy and a 2-norm test for the others. With the workflow's
  `tolerance: relative` it is a fraction of the initial gradient in that norm.
- TAO and PyROL have no function-value test: `gtol`, `xtol` (their step test) and `maxiter` do the stopping,
  and an `ftol` is reported as unused.
- optax's first-order methods are not monotone. They stop when the loss has not improved by `ftol` (relative)
  for `patience` iterations and return the **best** iterate, not the last.

Iteration counts therefore differ between backends on the same problem; the tests compare the final loss and
the optimum.

**optax learning rates and partitioning.** optax steps in the scaled variables $z$, so a learning rate is a
step in units of each parameter's scale, which makes one rate reasonable for parameters of very different
sizes. `partition` gives segments their own transformation (for example a larger rate for the coefficients
than for the weights): its keys are segment kinds (`coeffs`, `weights`, `ic-params`, `ic`) or segment names.
`shampoo` and `soap` precondition each network layer with Kronecker factors, which needs the weights in their
layer shapes; every other segment gets `adam` unless `partition` says otherwise.

**Multi-stage runs.** {py:func}`~dimswe.optimize_common.run_minimize_stages` runs several backends one after the
other on one problem, each stage starting where the last stopped, for example Adam as a warm start and
then a Newton method with HVPs. The problem's memo survives a stage boundary (`restart`), so the next stage's
first evaluation costs nothing, and iteration numbers continue across the stages.

**SciPy methods.** SciPy's `minimize` gets `jac` and, for methods that use them, `hessp`
({py:func}`~dimswe.optimize_scipy.resolve_hessp_use` validates the combination):

| Methods | HVPs | Bounds |
| --- | --- | --- |
| `L-BFGS-B`, `TNC`, `SLSQP` and other first-order methods | never | `L-BFGS-B`, `TNC`, `SLSQP` honour them |
| `Newton-CG` | used when available | rejected |
| `trust-ncg`, `trust-krylov` | required | rejected |
| `trust-constr` | used when available | supported |

The `coeffs` type always applies the model's coefficient bounds unless `use_bounds=False`, so among SciPy's
HVP methods only `trust-constr` can run on it with bounds; TAO's `b*` Newton methods and PyROL's
`trust-region` are the other choices.

(opt-steady)=
## Steady-state optimization

For the time-invariant elliptic models ({doc}`hodge_laplacian`),
{py:class}`~dimswe.optimize_common.SteadyStateConstrainedOptimization` optimizes coefficients $m$ constrained by the
linear problem $R(w; m) = A(m)\,w - L = 0$, with the objective
$J = \sum_v w_v\,\tfrac{\sigma}{2}\lVert x_v - d_v\rVert^2 + \tfrac{\rho}{2}\lVert m - m_{\mathrm{ref}}\rVert^2$
over the solution fields $\sigma$ and $u$ (the regularization acts on the optimization parameters, which are
the logarithms of log-parametrized coefficients). For a field parameter (a DG0 field) the regularization norm
is the $L^2$ norm, $\tfrac{\rho}{2}\int (m - m_{\mathrm{ref}})^2\,\mathrm{d}x$, so the term does not depend on
the mesh: the DG0 mass is diagonal (the cell volumes $|K|$), so the term is
$\tfrac{\rho}{2}\sum_K |K|\,(m_K - m_{\mathrm{ref},K})^2$, its gradient $\rho\,M(m - m_{\mathrm{ref}})$ and its
Hessian $\rho M$. A constant (Real) parameter keeps the plain square $\tfrac{\rho}{2}(m - m_{\mathrm{ref}})^2$.
There is no time stepping:

- **gradient:** one forward solve, one adjoint solve $A^T\lambda = \partial J/\partial w$ (the operator is
  symmetric), and $\mathrm{d}J/\mathrm{d}m = -\lambda^T\,\partial R/\partial m$;
- **HVP:** one tangent solve $A\,\delta w = -(\partial R/\partial m)[\delta m]$, one second-order adjoint solve
  $A\,\delta\lambda = J_{ww}\delta w - (\partial A/\partial m)[\delta m]\,\lambda$, and the directional derivative of
  $-(\partial R/\partial m)^T\lambda$ along $(\delta\lambda, \delta w, \delta m)$, plus $\rho\,M\,\delta m$ (with
  $M$ the identity for constant parameters).

Coefficients with `log_parametrization` are optimized as $\vartheta$ with coefficient $e^\vartheta$. It uses the
same `ReducedProblem`, backends and Taylor test as the time-dependent case.

(opt-verification)=
## Verification

{py:func}`~dimswe.optimize_common.taylor_test` checks a gradient with the remainder
$\lvert J(z_0 + \varepsilon d) - J(z_0) - \varepsilon\, g\cdot d\rvert$, which must decrease at rate 2 in
$\varepsilon$. The unit tests run Taylor tests of every timestepper step (adjoint, tangent, second-order),
of the gradient and of the HVP for every optimization type, symmetry tests $u\cdot Hv = v\cdot Hu$, and
repeatability tests, all with direct stage solvers (with iterative solvers the derivatives are exact only to
the solver tolerance).
