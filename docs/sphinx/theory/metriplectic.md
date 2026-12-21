# Metriplectic models: CF and LP formulations

% Written from dimswe/variables.py, dimswe/hamiltonians.py, dimswe/poisson_brackets.py,
% dimswe/transport_operators.py and dimswe/dynamics.py (MetriplecticDynamics). Keep in sync with them.
% Labels are prefixed with "metri-" because Sphinx labels are global.

The `metriplectic` model type ({py:class}`~dimswe.models.MetriplecticModel`) builds the evolution equations
from the geometric-mechanics objects of a fluid model: a **variable set**, a **Hamiltonian**, one or more
**Poisson brackets**, and (eventually) **metric brackets** with an **entropy**, plus forcing terms that fall
outside that framework. Two Poisson brackets are implemented, selected by `model.poisson_bracket` (see
{doc}`../user_guide/configuration`):

- **LP** (`lp`): the Lie–Poisson bracket in the momentum $m$, discretized with $m$ in a DG vector space;
- **CF** (`cf`): the curl-form bracket in the velocity $v$, discretized with $v$ in $H(\mathrm{div})$.

This page first states both brackets at the continuous level for general advected quantities, in terms of
Lie derivatives and the diamond operator ({ref}`metri-continuous`). It then specializes them to advected
densities, the case the code implements ({ref}`metri-densities`), and describes the discretization
({ref}`metri-discrete`).

```{note}
No metric bracket is implemented yet: {py:class}`~dimswe.models.MetriplecticModel` always uses an empty
list of metric brackets and {py:class}`~dimswe.entropies.EmptyEntropy`
(the classes in {py:mod}`dimswe.metric_brackets` are placeholders). The models are therefore currently
Hamiltonian dynamics plus forcing terms; dissipation comes only from forcing terms.
```

Both formulations work in 1D, 2D and 3D: the brackets and diagnostics are written with the differential-forms
operators for any dimension. The Coriolis term exists only in 2D, and the CF vorticity term only in 2D and 3D
(it is $(\hat v, i_F(\omega)/\rho)$ with the vorticity 2-form $\omega = dv$: $\zeta F^\perp$ in 2D,
$\omega\times F$ in 3D). The shallow-water variable sets take the dimension of the mesh; 1D models run with the
`gaussian` initial condition, while 3D models still lack an initial condition. On the extruded 3D boxes the
interior-facet measure is $dS_h + dS_v$.

(metri-continuous)=
## Continuous formulation: general advected quantities

(metri-lie)=
### Advected quantities, Lie derivative and diamond

A fluid is described by its momentum and a set of **advected quantities** $a$: differential forms of some
degree, possibly vector- or covector-valued (a density, a tracer, a magnetic field, …). An advected quantity
is carried by the flow of the velocity $u$:

$$
\partial_t a + \mathcal{L}_u a = 0,
$$

where $\mathcal{L}_u$ is the **Lie derivative** along $u$. Its dual is the **diamond operator**: for an
advected quantity $a$ and a quantity $b$ in the dual space (in practice $b = \delta H/\delta a$),
$b \diamond a$ is the momentum-like quantity (a one-form density) defined by

```{math}
:label: metri-diamond

\big\langle b \diamond a,\, w\big\rangle = -\big\langle b,\, \mathcal{L}_w a\big\rangle
\qquad \text{for every vector field } w .
```

The momentum $m$ is a one-form density. The coadjoint action of the vector fields on it is again a Lie
derivative, $\operatorname{ad}^*_u m = \mathcal{L}_u m$.

(metri-lp-continuous)=
### The Lie–Poisson bracket

For the state $(m, a_1, a_2, \dots)$ and functionals $\mathcal{A}$, $\mathcal{B}$, the Lie–Poisson bracket of a
fluid with advected quantities, with the Coriolis parameter $f$ and the total density $\rho$ (2D,
$w^\perp = k\times w$), is

```{math}
:label: metri-lp-bracket

\{\mathcal{A}, \mathcal{B}\} =
- \Big\langle \frac{\delta\mathcal{A}}{\delta m},\, \mathcal{L}_{\delta\mathcal{B}/\delta m}\, m \Big\rangle
+ \sum_a \Big[ \Big\langle \frac{\delta\mathcal{B}}{\delta a},\, \mathcal{L}_{\delta\mathcal{A}/\delta m}\, a \Big\rangle
             - \Big\langle \frac{\delta\mathcal{A}}{\delta a},\, \mathcal{L}_{\delta\mathcal{B}/\delta m}\, a \Big\rangle \Big]
- \int f\rho\; \frac{\delta\mathcal{A}}{\delta m}\cdot\Big(\frac{\delta\mathcal{B}}{\delta m}\Big)^\perp .
```

Each term is antisymmetric in $\mathcal{A}$ and $\mathcal{B}$. With the Hamiltonian $H$, $u = \delta H/\delta m$ and
$B_a = \delta H/\delta a$, the equations of motion $\dot{\mathcal{A}} = \{\mathcal{A}, H\}$ are, using
{eq}`metri-diamond` on the second term,

```{math}
:label: metri-lp-equations

\partial_t m + \mathcal{L}_u m + \sum_a B_a \diamond a + f\rho\,u^\perp = 0,
\qquad
\partial_t a + \mathcal{L}_u a = 0 .
```

Only *active* quantities (those $H$ depends on) have a diamond term; *inactive* ones are just transported.

(metri-cf-continuous)=
### The curl-form bracket

The curl form uses the velocity $v = m/\rho$ instead of the momentum, where the total density $\rho$ is itself
one of the advected densities. Its functional derivative $F = \delta H/\delta v$ is the mass flux, and the
transporting velocity is $\delta H/\delta m = F/\rho$. Changing variables in {eq}`metri-lp-bracket`, the
momentum Lie derivative and the diamond term of $\rho$ combine into the vorticity term. In 2D, with
the potential vorticity $q = (\zeta + f)/\rho$, $\zeta = \curltwo v$:

```{math}
:label: metri-cf-bracket

\{\mathcal{A}, \mathcal{B}\} =
- \int q\, \frac{\delta\mathcal{A}}{\delta v}\cdot\Big(\frac{\delta\mathcal{B}}{\delta v}\Big)^\perp
+ \sum_a \Big[ \Big\langle \frac{\delta\mathcal{B}}{\delta a},\, \mathcal{L}_{\rho^{-1}\delta\mathcal{A}/\delta v}\, a \Big\rangle
             - \Big\langle \frac{\delta\mathcal{A}}{\delta a},\, \mathcal{L}_{\rho^{-1}\delta\mathcal{B}/\delta v}\, a \Big\rangle \Big],
```

with the equations of motion

```{math}
:label: metri-cf-equations

\partial_t v + q\,F^\perp + \frac{1}{\rho}\sum_a B_a \diamond a = 0,
\qquad
\partial_t a + \mathcal{L}_{F/\rho}\, a = 0,
```

where now $B_a = \delta H/\delta a$ at fixed $v$.

(metri-densities)=
### Specialization to advected densities

All advected quantities the code implements are **densities**: top-degree forms ($n$-forms, 2-forms in 2D),
represented by scalar proxies. For a density $a$ and a vector field $w$,

$$
\mathcal{L}_w a = \div(a\,w), \qquad b\diamond a = a\,\nabla b,
$$

the second following from {eq}`metri-diamond` by integration by parts. For the momentum density,

$$
\mathcal{L}_u m = (u\cdot\nabla)\,m + (\nabla u)^T m + m\,\div u .
$$

With these, {eq}`metri-lp-equations` and {eq}`metri-cf-equations` become

$$
\begin{aligned}
\text{LP:}\quad & \partial_t m + \mathcal{L}_u m + \sum_a a\nabla B_a + f\rho\,u^\perp = 0,
  && \partial_t a + \div(a\,u) = 0,\\
\text{CF:}\quad & \partial_t v + q\,F^\perp + \sum_a \frac{a}{\rho}\nabla B_a = 0,
  && \partial_t a + \div\!\big(a\,F/\rho\big) = 0 .
\end{aligned}
$$

For the shallow-water Hamiltonians below, with $\rho = h$, the CF equations are the vector-invariant thermal
shallow water equations, $\partial_t v + q F^\perp + \nabla B_h + (S/h)\nabla B_S = 0$, and the continuity
equation $\partial_t h + \div F = 0$.

(metri-variables)=
## Variable sets

A variable set ({py:mod}`dimswe.variables`) fixes the state variables, their spaces and the names of their
functional derivatives. The CF and LP sets are {py:class}`~dimswe.variables.FormVariableSet`s: lists of
{py:class}`~dimswe.variables.FormVariable`, each a named differential form
({py:class}`~dimswe.differential_forms.FormType`) with a role (the momentum, or an active or inactive advected
quantity) and the names of its functional derivatives. The form type is a **bundle**, a **form degree** and,
in 2D, a complex; together they select the conforming finite element space
({py:func}`~dimswe.differential_forms.get_diff_form_space`): bundle `S` is a scalar-valued form, `VV` and `CV` are
vector- and covector-valued forms. The densities are `S` forms of degree $n$ (DG); the LP momentum is a `CV`
form of degree $n$ (DG vectors); the CF velocity is an `S` form of degree $n-1$, which in 2D is the 1-form space
of the curl-div complex, $H(\mathrm{div})$. *Active* densities enter the Hamiltonian, *inactive* ones are only
advected. All the name lists and the spaces of the functional derivatives are derived from the variables.

| Formulation | Class | State | Spaces | Functional derivatives |
| --- | --- | --- | --- | --- |
| CF | {py:class}`~dimswe.variables.AdvDensVariables_CF` | $v$, densities | $v \in H(\mathrm{div})$, densities in DG | $F = \delta H/\delta v$, $B_a = \delta H/\delta a$ |
| LP | {py:class}`~dimswe.variables.AdvDensVariables_LP` | $m$, densities | $m$ in DG vectors, densities in DG | $u = \delta H/\delta m$, $B_a = \delta H/\delta a$ |

The shallow-water variable sets name the densities:

| Class | Active densities | Inactive densities |
| --- | --- | --- |
| `ThermalShallowWaterVariables_CF`, `_LP` | $h$ (depth), $S$ | `model.tracer_names` |
| `MoistThermalShallowWaterVariables_CF`, `_LP` | $h$, $S$ | `model.tracer_names`, $Q_v$, $Q_c$, $Q_r$ |

Here $h$ is the fluid depth, the total density $\rho$ (`get_total_density_expr`), and $S = h\,s$ is the
depth-weighted buoyancy. The moist variables $Q_v$, $Q_c$, $Q_r$ (vapour, cloud and rain water) are
inactive densities: the dynamics only advect them, and they are coupled to $h$ and $S$ by the
`threewayphysics` forcing term ({py:class}`~dimswe.physics.ThreeWayPhysics`).

(metri-hamiltonians)=
## Hamiltonians

Both shallow-water models, thermal (`tswe`) and moist (`mtswe`), use the **thermal shallow water
Hamiltonian**: moisture changes the dynamics only through the physics forcing. With bottom topography
$b$ (a CG function):

| Formulation | Class | $H$ | Functional derivatives |
| --- | --- | --- | --- |
| CF | {py:class}`~dimswe.hamiltonians.ThermalShallowWater_Hamiltonian_CF` | $\int \tfrac12 h\,v\cdot v + \tfrac12 h S + S b$ | $F = h v$, $B_h = \tfrac12 v\cdot v + \tfrac12 S$, $B_S = \tfrac12 h + b$ |
| LP | {py:class}`~dimswe.hamiltonians.ThermalShallowWater_Hamiltonian_LP` | $\int \frac{m\cdot m}{2h} + \tfrac12 h S + S b$ | $u = m/h$, $B_h = -\frac{m\cdot m}{2h^2} + \tfrac12 S$, $B_S = \tfrac12 h + b$ |

In CF, $F$ is the mass flux and lives in $H(\mathrm{div})$; in LP, $u$ is the velocity and lives in the
DG vector space of $m$. $B_h$ and $B_S$ are DG functions in both. In LP, the term $-h\nabla\tfrac12\lvert u\rvert^2$
from $B_h$ cancels against $(\nabla u)^T m$ in $\mathcal{L}_u m$, which recovers the usual momentum equation.

The topography $b$ is interpolated from the initial condition's `bottom_topography` by
`Hamiltonian.initialize`, which the dynamics call from `Model.initialize` (it is zero for initial conditions
without topography, and for the 1D ones, which do not set it). Before this was fixed, $b$ stayed zero in every
run, so results for initial conditions with topography such as `TC5` changed with the fix.

(metri-learned-hamiltonians)=
### Learned potential or internal energy

`tswe-nn` and `mtswe-nn` use the same variables with
{py:class}`~dimswe.neural_hamiltonians.NeuralThermalShallowWater_Hamiltonian_CF` or `_LP`, configured by the
{ref}`cfg-neural-hamiltonian` block. A pointwise network $e_\theta$ (JAX, evaluated at the quadrature
points of the physics measure $\mathrm{d}x_P$) replaces part of the energy, and **never the kinetic
energy**:

| `energy_part` | $H$ (CF; LP uses $\frac{m\cdot m}{2h}$ for the kinetic term) | learned functional derivatives |
| --- | --- | --- |
| `internal` | $\int \tfrac12 h\,v\cdot v + S b \,\mathrm{d}x + \int e_\theta(h, S)\,\mathrm{d}x_P$ | $B_h \mathrel{+}= \partial_h e_\theta$, $B_S \mathrel{+}= \partial_S e_\theta$ |
| `potential` | $\int \tfrac12 h\,v\cdot v\,\mathrm{d}x + \int e_\theta(h, S; b)\,\mathrm{d}x_P$ | the same, with $b$ a fixed input |

With `architecture: residual`, $e_\theta$ is the analytic term plus $\varepsilon\,\mathrm{NN}_\theta$, with a
zero-initialized last layer, so the model starts exactly at the analytic one. The network sees $h$ and $S$
only, so $F = h v$ (CF) and $u = m/h$ (LP) stay analytic. The learned terms of $B_h$ and $B_S$ are projected
with the same measure $\mathrm{d}x_P$ as the energy, so the projected $B$ is the exact discrete variational
derivative of the discrete $H$, and the Poisson bracket conserves the learned energy as it does the analytic
one. These Hamiltonians need projected functional derivatives, so they are available for `metriplectic`
models only, not for `advdens-cf-h1`. How the network enters the forms and is differentiated is described in
{doc}`neural_operators`.

(metri-discrete)=
## Discrete formulation

(metri-structure)=
### Weak form and discrete functional derivatives

In the code every term is a weak form: {py:meth}`MetriplecticDynamics.rhs
<dimswe.dynamics.MetriplecticDynamics.rhs>` sums `rhs(x; x̂)` of every bracket and forcing term, and the time
steppers solve

```{math}
:label: metri-weak

\ip{\hat x}{\frac{\partial x}{\partial t}} = -\,\mathrm{rhs}(x;\hat x) \qquad \forall \hat x,
```

with the mass matrix of the state space on the left. The functional derivatives are **auxiliary
variables**: they are not evaluated pointwise but computed at every stage by an $L^2$ projection into the space
of the corresponding state variable,

$$
\ip{\hat F}{F} = \ip{\hat F}{\tfrac{\delta H}{\delta x}(x)} \qquad \forall \hat F,
$$

so that the bracket sees discrete functional derivatives in the same spaces as the state.

(metri-transport)=
### Discrete Lie derivative and diamond

The continuous pairings $\langle \hat a, \mathcal{L}_w a\rangle$ are replaced by upwinded DG forms, computed by
{py:func}`~dimswe.transport_operators.lie_derivative` for a form type
({py:class}`~dimswe.differential_forms.FormType`: degree, dimension, bundle, complex) and a
{py:class}`~dimswe.transport_operators.TransportVelocity`. It is built from Cartan's formula with the cellwise
weak exterior derivative of {py:mod}`dimswe.dg_forms`. Implemented are `S` forms of every degree in their
conforming spaces and `CV` forms of degree $n$ (the momentum); `CV` forms of lower degree and `VV` forms (any
degree) raise `NotImplementedError`. For an `S` form, $d(i_u a)$ is the cellwise weak exterior derivative of the
flux $i_u a$ with its upwinded facet value (this is where upwinding enters; for densities it is the upwind DG
scheme below), and $i_u(d a)$ is a strong volume term, because the conforming space makes the trace of $a$ that $d$
needs continuous. 0-forms (CG) have only the second term, so they are transported by centred Galerkin advection
$(u\cdot\nabla a, \hat a)$ without upwinding. Tracers of these degrees are selected with `model.tracer_degrees`. The brackets still call the previous per-bundle
interface ({py:func}`~dimswe.transport_operators.SVLieDerivative`,
{py:func}`~dimswe.transport_operators.CVLieDerivative`), which now wraps `lie_derivative`;
{py:func}`~dimswe.transport_operators.VVLieDerivative` always raises `NotImplementedError`.

For a density $a$, transported by a vector field $w$ with a weight $\phi$ (the total density $h$ in CF, $1$ in LP):

$$
\mathcal{T}(w, a, \hat a; \phi) = \sum_{e} \int_e \tilde a\,\frac{\{w\}\cdot [\![\hat a\, n]\!]}{\{\phi\}}\,\dd s
\;-\; \int_\Omega \nabla\hat a \cdot \frac{a}{\phi}\, w \,\dd x
\;\approx\; \Big\langle \hat a,\, \mathcal{L}_{w/\phi}\, a\Big\rangle,
$$

where $\{\cdot\}$ is the facet average, $[\![\hat a n]\!] = \hat a^+ n^+ + \hat a^- n^-$, and the facet value
is upwinded with the velocity $v$ (CF) or $u$ (LP):

$$
\tilde a = \tfrac12\left[(1+\alpha)\,a^+ + (1-\alpha)\,a^-\right], \qquad
\alpha = \alpha_s\, s(v^+\cdot n^+).
$$

`spatial-discretization.alpha_s` interpolates between central ($\alpha_s=0$) and full upwind
($\alpha_s=1$) fluxes. For order 1 (DG0 densities) the volume term vanishes and is skipped.

(metri-upwind-switch)=
#### Upwind switch

The switch $s$ is chosen by `spatial-discretization.upwind_switch`
({py:class}`~dimswe.dg_forms.UpwindSwitch`):

| `upwind_switch` | $s(x)$ |
| --- | --- |
| `tanh` (default) | $\tanh(x/\delta)$ |
| `algebraic` | $x/\sqrt{x^2+\delta^2}$ |
| `sign` | $\operatorname{sign}(x)$ (the classical upwinding) |

with the fixed velocity scale $\delta$ = `spatial-discretization.upwind_width` (default $10^{-2}$, in the
velocity units of the model). The sign switch is not differentiable where $v\cdot n$ vanishes or changes sign
along a facet, so the discrete adjoints and Hessian-vector products are only exact away from such facets (UFL
differentiates $\operatorname{sign}$ as zero). The smooth switches make the whole discrete operator
differentiable. They change neither conservation property: mass and energy are conserved for any $\alpha$, since
the transport and diamond terms share the same trace (see {ref}`metri-properties`). The upwind dissipation, proportional to
$\alpha\,(v\cdot n)\,[a]^2$, stays non-negative because $x\,s(x) \ge 0$; it is only weaker, tending to central
fluxes, where $|v\cdot n| \lesssim \delta$. For $|v\cdot n| \gg \delta$ the smooth switches equal
$\operatorname{sign}$ up to exponentially (tanh) or algebraically small terms. Second derivatives scale like
$1/\delta$, so Taylor tests need perturbations of the velocity small compared with $\delta$. The
width is a fixed constant: choose it small compared with the typical normal velocities of the flow (the default
suits flows with velocities of order 1 or larger in the model's units), and set `upwind_switch: sign` to
reproduce the classical upwinding exactly.

The **discrete diamond** is defined from $\mathcal{T}$ exactly as {eq}`metri-diamond` defines the continuous one,
by exchanging the roles of the test function and the transporting field:

```{math}
:label: metri-discrete-diamond

\big\langle b \diamond_h a,\, \hat w \big\rangle := -\,\mathcal{T}(\hat w, a, b; \phi) .
```

So the code never discretizes $a\nabla B_a$ separately: the pressure terms are the same forms as the transport
terms, with arguments exchanged. The momentum operator $\mathcal{T}_m(u, m, \hat m) \approx \langle \hat m, \mathcal{L}_u m\rangle$ of
LP is the analogous upwinded form for the `CV` $n$-form $m$: facet terms with the upwinded $\tilde m$ and the volume terms
$-\int (m\otimes u):\nabla\hat m + \int (m\otimes\hat m):\nabla u$.

(metri-cf)=
### CF: discrete curl-form bracket

{py:class}`~dimswe.poisson_brackets.CurlForm_AdvectedQuantities_Bracket` discretizes {eq}`metri-cf-equations` as

$$
\ip{\hat v}{\partial_t v} = -\,\mathcal{Q}(\hat v; v, F)
\;-\; \sum_{a\ \text{active}} \big\langle B_a \diamond_h a,\, \hat v\big\rangle,
\qquad
\ip{\hat a}{\partial_t a} = -\,\mathcal{T}(F, a, \hat a; h),
$$

with the discrete diamond and Lie derivative of weight $\phi = h$ (so $\langle b\diamond_h a, \hat v\rangle \approx \langle (1/h)\, b\diamond a, \hat v\rangle$).

- **Vorticity term.** $\mathcal{Q}(\hat v; v, F) \approx \ip{\hat v}{q F^\perp}$, split into a Coriolis part
  $\ip{\hat v}{(f/h) F^\perp}$ and a vorticity part in which $\zeta = \curltwo v$ is not formed explicitly. With
  $\psi = \hat v\cdot F^\perp/h$, the pairing $\ip{\psi}{\zeta}$ is written in broken weak form,
  $-\int_\Omega \skewgrad\psi\cdot v\,\dd x$ plus facet terms
  $\int_e (\psi^+ n^{\perp +} + \psi^- n^{\perp -})\cdot\tilde v\,\dd s$ with the upwinded velocity $\tilde v$ (same
  $\alpha$ as above). In the code this is the cellwise weak codifferential of $v$ with the upwind trace
  ({py:func}`~dimswe.dg_forms.cellwise_weak_codifferential`, since $\zeta = -\delta v$ in the curl-div complex),
  and $F^\perp$, $f F^\perp$ are interior products of the 2-forms $1$ and $f$ with $F$
  ({py:func}`~dimswe.differential_forms.interior_product`; the velocity components are grad-curl 1-form proxies).
  This is the `upwind_v: true` path. With `upwind_v: false` the potential vorticity
  $q = (\zeta + f)/h$ is instead an auxiliary variable in the $(n-2)$-forms (CG in 2D, $H(\mathrm{curl})$ in 3D;
  1D has none), from $\ip{\hat q}{h\,q} = \ip{v}{\delta\hat q} + \ip{\hat q}{f}$ plus the boundary terms of the
  weak curl (natural and essential faces, see {ref}`metri-boundaries`), and the vorticity term is
  $\ip{\hat v}{i_F q}$ (in 2D $\ip{\hat v}{q F^\perp}$). Since $F\cdot i_F q = 0$ pointwise, this conserves energy
  for any $q$. Its auxiliary left-hand side depends on the state through $h$, which the time steppers support by
  reassembling the operator and differentiating it in the adjoint steps ({doc}`time_stepping`).
- **Densities** are transported by the mass flux, $\partial_t a + \div(aF/h) = 0$, with the upwinded facet value
  of $a$ divided by the facet average of $h$. For $a = h$ this is the continuity equation $\partial_t h + \div F = 0$
  up to the facet ratio $\tilde h/\{h\}$.
- **Inactive densities** are transported the same way but have no diamond term.

(metri-lp)=
### LP: discrete Lie–Poisson bracket

{py:class}`~dimswe.poisson_brackets.LiePoisson_AdvectedQuantities_Bracket` discretizes {eq}`metri-lp-equations` as

$$
\ip{\hat m}{\partial_t m} = -\,\mathcal{T}_m(u, m, \hat m)
\;-\; \sum_{a\ \text{active}} \big\langle B_a \diamond_h a,\, \hat m\big\rangle
\;-\; \ip{\hat m}{h f\, u^\perp},
\qquad
\ip{\hat a}{\partial_t a} = -\,\mathcal{T}(u, a, \hat a; 1),
$$

with weight $\phi = 1$ and the facet values upwinded with $u$. Inactive densities are transported by $u$ and
have no diamond term.

(metri-properties)=
### Discrete conservation properties

Because the diamond terms are built from the same forms as the transport terms, the semi-discrete equations
(before time integration) inherit the conservation properties of the brackets:

- **Energy.** The discrete functional derivatives are $L^2$ projections into the state spaces, so
  $\mathrm{d}H/\mathrm{d}t = \ip{F}{\partial_t v} + \sum_a \ip{B_a}{\partial_t a}$ (CF; $u$ and $m$ for LP), which is
  {eq}`metri-weak` tested with $\hat v = F$ and $\hat a = B_a$. In that test the transport and diamond terms cancel
  pairwise by {eq}`metri-discrete-diamond`, for any upwinding. The vorticity and Coriolis terms vanish pointwise since
  $F\cdot F^\perp = 0$, and the LP momentum operator is antisymmetric, $\mathcal{T}_m(u, m, u) = 0$, facet terms
  included. So $H$ is conserved by the semi-discrete Hamiltonian dynamics. Discretely, this needs every integral
  to use one quadrature rule. The cancelling integrands are rational (for example $a/\rho$), so they are not
  integrated exactly, and they sit in different blocks of the mixed form, which Firedrake assembles separately.
  So the spaces' measures use the GLL rule with `lump_mass`, and otherwise one fixed degree
  (`spatial-discretization.quadrature_degree`, default $3r$), never a per-block estimate.
- **Mass.** Testing a density equation with $\hat a = 1$ gives zero, since the facet terms cancel ($n^+ = -n^-$)
  and $\nabla 1 = 0$: the integral of every density, active or inactive, is conserved.

The explicit time integration conserves these only up to the time-discretization error (mass exactly, being
linear). Forcing terms (hyperviscosity, physics) change them by design. These statements hold on periodic meshes
and with walls; open boundaries exchange mass and energy, see below.

(metri-boundaries)=
### Boundary conditions

On non-periodic meshes every face of the mesh gets a type in `model.boundary_conditions` (the face names and
parser of the elliptic problems, {py:mod}`dimswe.boundary_conditions`); fully periodic meshes need none. The
boundary machinery is in {py:mod}`dimswe.metriplectic_bcs`.

- **Natural faces** get exterior-facet transport terms ({py:class}`~dimswe.dg_forms.BoundaryTrace`): the exterior
  state is taken from the initial condition at the current (stage) time, the transport velocity $u_b$ on the
  boundary is that of the exterior state ($u = m/\rho$ for LP, $F/\rho = v$ for CF), and the boundary value of
  every advected quantity is upwinded with $u_b\cdot n$: the interior value on outflow facets, the data on inflow
  facets. A density thus gets the flux $\tilde a_b\, u_b\cdot n$, and a $k$-form tracer of lower degree also the
  upwind correction of its conforming trace (for a 0-form, $(a_{\mathrm{ext}} - a)\, u_b\cdot n$ on inflow
  facets). The CF vorticity term gets the boundary part of its weak curl, with the exterior velocity as tangential
  data, and so do the vorticity diagnostics. With `model.boundary_data: homogeneous` the interior state and
  velocity are used instead (extrapolation).
- **Only the transport terms** have boundary terms. The diamond terms keep none, like their continuous
  counterparts (the force $a\nabla B_a$), so for continuous fields and exact data the discrete equations are the
  strong ones. The mass budget is $\mathrm{d}/\mathrm{d}t \int a = -\oint \tilde a_b\, u_b\cdot n$, reported as
  the statistic `boundary_flux_<dens>` (computed from the brackets' own boundary terms, on the natural-face
  measure with the fixed degree `spatial-discretization.boundary_quadrature_degree`, so it equals the bracket's
  mass rate to round-off), and the energy budget is $\mathrm{d}H/\mathrm{d}t = -\oint (\ldots)\, u_b\cdot n$.
  Faces where the data have no normal velocity are therefore **walls**: no mass, tracer or energy flux, and the
  semi-discrete energy is conserved exactly.
- **Essential faces** constrain the variables that have a trace. The densities and the LP momentum are $n$-forms
  (DG) without one, so LP models reject essential faces (`ValueError`). For CF, essential faces are
  **walls only** for now: $v\cdot n = 0$ and $F\cdot n = 0$, imposed strongly with homogeneous `DirichletBC`s on
  the normal traces of $v$ (in the stage solves) and of the mass flux $F$ (in its auxiliary solve), see
  {doc}`time_stepping`. The initial condition must have no normal velocity on the essential faces at any time
  (checked when the model is built, with the time derivative from `ufl.diff`); open or time-dependent essential
  faces raise `NotImplementedError` (future work). On walls:
  - the weak curl of the vorticity term (both `upwind_v` variants) and of the vorticity diagnostics uses the
    interior velocity as the tangential boundary value (free slip);
  - the transport of a $k$-form tracer with $0 < k < n$ gets the boundary part of its weak $d(i_u a)$ with the
    interior values; the density fluxes $a\, u\cdot n$ vanish exactly, since $F\cdot n = 0$;
  - the diamond terms have no boundary terms, as on natural faces.

  So walls conserve mass and, for densities and 0-forms, energy exactly. The planned open essential condition is
  $v\cdot n = g\cdot n$ with $g = v_{\mathrm{ic}}(t)$, together with $F\cdot n = h_b\, g\cdot n$ for the mass flux,
  while the densities keep their natural (upwinded) transport terms with $u_b = g$.

**Boundary data and boundary values.** Two depths appear on the boundary, and they are different:

- $h_{\mathrm{ic}}$ is the **data**: the depth of the initial condition on the boundary at the current time. It is
  the exterior state of the natural (and planned essential) conditions and does not depend on the solution.
- $h_b$ is the **boundary value used in the fluxes**: the upwinded trace between the interior depth $h$ and the
  data ({py:func}`~dimswe.dg_forms.exterior_upwind_trace`),

  $$
  h_b = \tfrac12\left[(1+\alpha)\, h + (1-\alpha)\, h_{\mathrm{ic}}\right], \qquad
  \alpha = \alpha_s\, s(u_b\cdot n),
  $$

  with the upwind switch $s$ above, so with full upwinding ($\alpha_s = 1$) and the sign switch
  $h_b = h_{\mathrm{ic}}$ on inflow facets ($u_b\cdot n < 0$) and $h_b = h$, the interior value, on outflow
  facets ($u_b\cdot n > 0$); a smooth switch blends the two where $|u_b\cdot n| \lesssim \delta$. On walls ($u_b\cdot n = 0$) the flux
  $h_b\, u_b\cdot n$ vanishes whatever $h_b$ is. (Every advected quantity $a$ has its $a_b$ in the same way, written
  $\tilde a_b$ above.)

The mass flux through the boundary is $h_b\, u_b\cdot n$: outflow is set by the interior and only inflow by the
data, so the data never over-determine the depth on outflow facets. For the planned open CF essential faces the mass
flux $F$ gets the same value, $F\cdot n = h_b\, g\cdot n$, so that $F\cdot n$ equals the density's mass flux on every
facet, walls and open faces alike. The alternative $F\cdot n = h_{\mathrm{ic}}\, g\cdot n$ would be simpler (data only),
but it disagrees with the mass flux on outflow facets wherever the interior depth differs from the data. The price
of the consistent choice is that $F$'s boundary data depend on the solution (the interior $h$ on outflow facets),
which the adjoint and tangent-linear solves have to account for.

These natural conditions are upwind, characteristic-free data: well suited to walls and to inflow/outflow of
advected quantities, but not guaranteed to be well-posed for subcritical open boundaries of the full shallow-water
system. The data are frozen at the model's own initial condition (they are not rebuilt when initial-condition
parameters are optimized).

(metri-forcing)=
## Forcing terms

Forcing terms listed in `model.forcing_terms` add their own `rhs` to {eq}`metri-weak`:

- `threewayphysics` ({py:class}`~dimswe.physics.ThreeWayPhysics`, moist model): exchange between
  $Q_v$, $Q_c$, $Q_r$ and the source of $S$;
- `neuralthreewayphysics` ({py:class}`~dimswe.neural_physics.NeuralThreeWayPhysics`, moist model, Firedrake
  main): the same exchange with learned condensation, evaporation and autoconversion rates, see
  {ref}`metri-learned-physics`;
- `hyperviscosity` and `dg1limiter` are written for the H1 formulation, see {doc}`advdens_h1`.

(metri-learned-physics)=
### Learned moist physics

{py:class}`~dimswe.neural_physics.NeuralThreeWayPhysics` keeps the structure of `threewayphysics`; a network
(JAX, evaluated at the quadrature points of the physics measure) only supplies the three rates, condensation
$C$, evaporation $E$ and autoconversion $A$, from the features $q_v, q_c, q_r, s, h, q_\mathrm{sat}$ and $b$.
With `mode: residual`, they are the analytic rates times $\exp(N_k)$ (a zero-initialized last layer starts at
the analytic physics); with `mode: rates`, they are $r_0\,\mathrm{softplus}(N_k)$. In both modes the caps
$C \le \max(0, q_v/\Delta t)$, $E \le q_c/\Delta t$ and $A \le \max(0, q_c/\Delta t - E)$ keep $q_v, q_c \ge 0$
over one Euler step, and the sources $S_v = E - C$, $S_c = C - E - A$, $S_r = A$, $S_b = E - C$ are one
integrand on one quadrature rule, so total water is conserved discretely.
See {doc}`neural_operators` for the rate networks and how they are differentiated.

## Time integration

The equations are advanced with the explicit Runge–Kutta or LieSplit integrators of
{py:mod}`dimswe.timestepping` ({doc}`time_stepping`); each stage solves {eq}`metri-weak` (one mass-matrix solve for
the state and one projection per auxiliary variable). The adjoint, tangent-linear and second-order adjoint steps
used by the optimization are derived from the same forms ({doc}`optimization`).
