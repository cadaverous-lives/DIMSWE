# The H1 advected-density model

% Written from dimswe/dynamics.py (AdvDensCF_H1_Dynamics), dimswe/variables.py (AdvDensVariables_CF_H1),
% dimswe/hamiltonians.py, dimswe/dissipation.py, dimswe/transport_operators.py (DG1LimiterTransport) and
% dimswe/models.py (AdvDensH1Model). Keep in sync with them. Labels are prefixed with "h1-".

The `advdens-cf-h1` model type ({py:class}`~dimswe.models.AdvDensH1Model`) discretizes the curl form of the
(moist) thermal shallow water equations with **continuous** finite elements: the velocity and the active
densities are all in $H^1$ (CG). Together with hyperviscosity, the DG1 tracer transport and LieSplit time
integration, it mimics the spatial and temporal numerics of the HOMME dynamical core.

Unlike the {doc}`metriplectic models <metriplectic>`, it does not use bracket objects: the dynamics class
{py:class}`~dimswe.dynamics.AdvDensCF_H1_Dynamics` writes the curl-form equations directly, using the curl-form
thermal shallow water Hamiltonian ({py:class}`~dimswe.hamiltonians.ThermalShallowWater_Hamiltonian_CF`,
{ref}`metri-hamiltonians`). The formulation is two-dimensional; 1D and 3D raise `NotImplementedError`.

(h1-variables)=
## Variables and spaces

{py:class}`~dimswe.variables.AdvDensVariables_CF_H1` (with the shallow-water subclasses
`ThermalShallowWaterVariables_CF_H1` and `MoistThermalShallowWaterVariables_CF_H1`), for order $r$:

| Variable | Space | Role |
| --- | --- | --- |
| $v$ | vector $\mathrm{CG}_r$ | velocity |
| $h$, $S$ | $\mathrm{CG}_r$ | active densities: depth and depth-weighted buoyancy |
| `model.tracer_names` | $\mathrm{CG}_r$ | CG tracers, transported by the dynamics like $S$ (no momentum term) |
| $Q_v$, $Q_c$, $Q_r$ (moist), `model.dg_tracer_names` | spectral $\mathrm{DG}_1$ | DG tracers, transported by the `dg1limiter` term |

The DG tracers always use degree 1, independent of `spatial-discretization.order`. With
`spatial-discretization.lump_mass: true` (family `Q`), the integrals use Gauss–Lobatto–Legendre quadrature
at the CG nodes, so the CG mass matrices are diagonal, as in a spectral element method.

The CG tracers of `model.tracer_names` are transported by the dynamics themselves (the `model` term,
{eq}`h1-density`), while the DG tracers are transported by the `dg1limiter` forcing term. Each CG
tracer needs an entry in `spatial-discretization.use_split_form`.

(h1-equations)=
## Equations

The functional derivatives of the curl-form Hamiltonian, $F = hv$, $B_h = \tfrac12 v\cdot v + \tfrac12 S$
and $B_S = \tfrac12 h + b$, are **evaluated pointwise** as UFL expressions
({py:meth}`~dimswe.hamiltonians.ThermalShallowWater_Hamiltonian_CF.compute_raw_dfdx_expressions`). Unlike CF
and LP, they are not projected, so the H1 dynamics have no auxiliary variables of their own. With the same
sign convention as the other models, $\ip{\hat x}{\partial_t x} = -\mathrm{rhs}(x; \hat x)$, and with
$F^\perp = k\times F$, $\zeta = \curltwo v$ and Coriolis parameter $f$:

```{math}
:label: h1-momentum

\ip{\hat v}{\partial_t v} = -\ip{\hat v}{\frac{f + \zeta}{h}\,F^\perp}
\;-\; \sum_{a\in\{h, S\}} \ip{\hat v}{\frac{a}{h}\,\nabla B_a},
```

```{math}
:label: h1-density

\ip{\hat a}{\partial_t a} = -\ip{\hat a}{\div\!\left(\frac{a}{h}\,F\right)}, \qquad a \in \{h, S\} \cup \texttt{tracer\_names}.
```

Since every field is continuous, all derivatives are taken directly, with no integration by parts and no
facet terms. For $a = h$, $a/h = 1$ and {eq}`h1-density` is the continuity equation $\partial_t h + \div F = 0$,
and the pressure term of {eq}`h1-momentum` is $\nabla B_h$.

The passive CG tracers ($a$ in `model.tracer_names`) obey the same equation {eq}`h1-density` but are not in
the Hamiltonian, so they have no term in {eq}`h1-momentum`. Transporting them with the mass flux $F$ (rather
than with $v$) makes their equation the continuity equation times the mixing ratio $a/h$: if $a = c\,h$ with
a constant $c$, both the plain and the split form reduce to $c\,\ip{\hat a}{\div F}$, so the `model` term keeps
$a = c\,h$ exactly. (The `hyperviscosity` term acts on $v$, $h$ and $S$ only, so its stage does not.)

(h1-split)=
### Split form

For each density, `spatial-discretization.use_split_form` selects between the form above and a split
form. With $\chi = a/h$:

$$
\ip{\hat a}{\partial_t a} = -\tfrac12\ip{\hat a}{\div(\chi F) + \nabla\chi\cdot F + \chi\,\div F},
$$

$$
-\ip{\hat v}{\chi\nabla B_a} \;\longrightarrow\;
-\tfrac12\ip{\hat v}{\chi\nabla B_a + \nabla(B_a\chi)} - \tfrac12\ip{\chi}{\div(\hat v B_a)}.
$$

In the continuum both are identical to the plain forms, since $\div(\chi F) = \nabla\chi\cdot F + \chi\div F$,
and after integrating the last term by parts the momentum term is again $-\ip{\hat v}{\chi\nabla B_a}$. The
discrete forms differ: the split form averages the advective and conservative forms, so that the density
and momentum terms are discrete transposes of each other. For $a = h$, $\chi = 1$ and the two forms coincide.

(h1-forcing)=
## Forcing terms

The H1 model needs hyperviscosity for stability, and usually the DG1 tracer transport. Both are forcing
terms listed in `model.forcing_terms`, typically advanced in their own LieSplit stages.

**Hyperviscosity** ({py:class}`~dimswe.dissipation.Hyperviscosity`, `hyperviscosity`) acts on $v$, $h$ and
$S$. For each of them it adds an auxiliary variable $Q_q$ in the same CG space, a weak Laplacian,

$$
\ip{\hat Q}{Q_q} = -\ip{\nabla\hat Q}{\nabla q},
$$

and the biharmonic (fourth-order) term

$$
\ip{\hat q}{\partial_t q} \mathrel{+}= \ip{\nabla\hat q}{\nu\,\nabla Q_q}, \qquad \nu = c_0\,\delta^{s},
\quad \delta = \max(\Delta x, \Delta y)/r,
$$

which integrates by parts to $-\nu\,\Delta^2 q$ (dissipative). `hyperviscosity.c0` and `hyperviscosity.s`
set $c_0$ and $s$; with `treat_as_coeffs: true` they are optimizable model coefficients.

**DG1 tracer transport** ({py:class}`~dimswe.transport_operators.DG1LimiterTransport`, `dg1limiter`)
transports every DG tracer $d$ with the velocity $v$ in upwinded DG form,

$$
\ip{\hat d}{\partial_t d} = -\sum_e\int_e \tilde d\,(\hat d^+ v^+\cdot n^+ + \hat d^- v^-\cdot n^-)\,\dd s
+ \int_\Omega \nabla\hat d\cdot d\,v\,\dd x,
$$

a weak form of $\partial_t d + \div(d\,v) = 0$, with the upwinded facet value $\tilde d$ of
{ref}`metri-transport` ($\alpha_s$ = `spatial-discretization.alpha_s`). Despite the name, no limiter is
applied.

**Moist physics** ({py:class}`~dimswe.physics.ThreeWayPhysics`, `threewayphysics`, moist model only)
exchanges water between $Q_v$, $Q_c$ and $Q_r$ and adds the matching source to $S$. All its source terms use
one quadrature rule (`threewayphysics.quadrature_degree`, default $2r + 2$, or the GLL rule with
`lump_mass`), so that total water is conserved. `neuralthreewayphysics` is the same with learned rates
(see {ref}`metri-learned-physics`).

(h1-time)=
## Time integration

`mtswe-h1.cfg` advances the dynamics, the hyperviscosity and the DG1 transport in three LieSplit stages, with
two RK4 substeps for the dynamics, one Euler step for the hyperviscosity and two SSPRK43 substeps for the
tracers:

```yaml
timestepping:
 method: LieSplit
 termlist: [[model,], [hyperviscosity,], [dg1limiter,]]
 timestepper_list: [RK4, Euler, SSPRK43]
 subcycle_list: [2, 1, 2]
```

See {ref}`cfg-timestepping` for the options.

## Limitations

- The linearized dynamics (`linear_rhs`) are not implemented for the H1 dynamics, the hyperviscosity, the
  DG1 transport or the moist physics.
- The learned Hamiltonians (`tswe-nn`, `mtswe-nn`) are not available: their functional derivatives live at
  quadrature points and must be projected, while this model differentiates the raw $B$ expressions.
- The 3D diagnostics of the H1 model are not implemented.
