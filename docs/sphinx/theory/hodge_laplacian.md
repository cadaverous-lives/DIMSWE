# The Hodge Laplacian in DIMSWE

% Differential forms, vector proxies and sign conventions. This page is the only maintained version of
% these notes; it replaced docs/hodge_laplacian.tex. The macros \dd, \cod, \tr, \hodge, \Hspace, \R,
% \curltwo, \skewgrad, \grad, \curl, \div, \code and \ip are defined in conf.py (mathjax3_config).
% Labels are prefixed with "hodge-" because Sphinx section and equation labels are global.

*Differential forms, vector proxies and sign conventions.*

This note documents the elliptic Hodge Laplacian problems solved by {py:mod}`dimswe.elliptic`. It states the
continuous problem in the language of differential forms, the mixed weak formulation of Arnold, Falk and
Winther, and the vector-calculus proxies used for every (dimension, complex, form degree) combination. It
fixes every sign convention used in the code:

- the exterior derivative and codifferential of each proxy,
- the boundary pairings and the proxies of constant forms,
- the sign of the mixed system,
- the treatment of boundary conditions, harmonic forms and their two constraint mechanisms.

The last section, {ref}`hodge-code`, maps each formula to the function that implements it.

(hodge-forms)=
## Differential forms on box-shaped domains

Let $\Omega\subset\R^n$, $n\in\{1,2,3\}$, be a box $\prod_{i=1}^n [a_i,b_i]$ in which each coordinate
direction is either *bounded* or *periodic* (identified ends). We write $\Lambda^k(\Omega)$ for the smooth
differential $k$-forms, $0\le k\le n$. With Cartesian coordinates $x_1,\dots,x_n$ (in the code: `x`, `y`,
`z`) every $k$-form is

$$
\omega = \sum_{|I|=k} \omega_I \, \dd x^I, \qquad
\dd x^I = \dd x_{i_1}\wedge\cdots\wedge\dd x_{i_k}, \quad I=\{i_1<\dots<i_k\}.
$$

*Index sets are always taken in increasing order* $x<y<z$; this matters for the signs of the constant-form
proxies in {ref}`hodge-constant`.

**Exterior derivative.** $\dd:\Lambda^k\to\Lambda^{k+1}$, $\dd\circ\dd=0$, with $\dd\Lambda^n=0$. The
sequence

$$
0 \to \Lambda^0 \xrightarrow{\dd} \Lambda^1 \xrightarrow{\dd} \cdots \xrightarrow{\dd} \Lambda^n \to 0
$$

is the de Rham complex.

**Inner product and Hodge star.** The Euclidean metric gives the pointwise inner product in which the
$\dd x^I$ are orthonormal, the $L^2$ inner product $\ip{\omega}{\eta} = \int_\Omega
\langle\omega,\eta\rangle\,\dd x$, and the Hodge star $\hodge:\Lambda^k\to\Lambda^{n-k}$ with
$\omega\wedge\hodge\eta = \langle\omega,\eta\rangle\,\dd x_1\wedge\cdots\wedge\dd x_n$.

**Codifferential.** $\cod:\Lambda^{k}\to\Lambda^{k-1}$ is the formal $L^2$ adjoint of $\dd$: for
$w\in\Lambda^{k}$ and $z\in\Lambda^{k+1}$,

```{math}
:label: hodge-ibp-forms

\ip{\dd w}{z} = \ip{w}{\cod z} + \int_{\partial\Omega} \tr w \wedge \tr \hodge z ,
```

where $\tr$ is the pullback to the boundary. We never need an explicit formula for $\cod$ in terms of
$\hodge$; in the code $\cod$ is *defined* through its proxy formulas (the
{ref}`proxy operator table <hodge-tab-operators>`), which are verified to satisfy {eq}`hodge-ibp-forms`.

**Hodge Laplacian.** $\Delta_H = \dd\cod + \cod\dd : \Lambda^k\to\Lambda^k$ (non-negative; for $k=0$ it is
$-\Delta$). The problem is: given $f\in\Lambda^k$, find $u\in\Lambda^k$ with

```{math}
:label: hodge-strong

(\dd\cod + \cod\dd)\,u = f - p \quad\text{in }\Omega, \qquad u\perp\Hspace^k, \qquad p\in\Hspace^k,
```

plus boundary conditions ({ref}`hodge-bc`). Here $\Hspace^k$ is the space of harmonic $k$-forms
({ref}`hodge-harmonic`); $p=P_{\Hspace}f$ is the harmonic part of the data that the operator cannot reach.
When $\Hspace^k=\{0\}$, $p$ is absent and {eq}`hodge-strong` is the usual Hodge Laplace equation.

(hodge-weak)=
## Mixed weak formulation and the sign convention of the code

Introduce $\sigma=\cod u\in\Lambda^{k-1}$ (absent for $k=0$). Testing $\sigma=\cod u$ with
$\tau\in\Lambda^{k-1}$ and using {eq}`hodge-ibp-forms` with $(w,z)=(\tau,u)$ gives
$\ip{\sigma}{\tau} = \ip{u}{\dd\tau} - \int_{\partial\Omega}\tr\tau\wedge\tr\hodge u$. Testing
{eq}`hodge-strong` with $v\in\Lambda^k$ and using {eq}`hodge-ibp-forms` with $(w,z)=(v,\dd u)$ gives
$\ip{\cod\dd u}{v} = \ip{\dd u}{\dd v} - \int_{\partial\Omega}\tr v\wedge\tr\hodge\dd u$.

**The code's form.** The $\sigma$ equation is *multiplied by $-1$*, so that the system operator is symmetric
(this is what makes the PETSc nullspace equal to the transpose nullspace and allows MINRES):

```{math}
:label: hodge-mixed

\boxed{
\begin{aligned}
  -\ip{\sigma}{\tau} + \ip{u}{\dd\tau} &= \textstyle\int_{\Gamma_n} B_{k-1}(\tau, g_u)
     && \forall\tau\in V^{k-1},\\
  \ip{\dd\sigma}{v} + \ip{\dd u}{\dd v} + \ip{p}{v} &= \ip{f}{v} + \textstyle\int_{\Gamma_n} B_k(v, g_{\dd u})
     && \forall v\in V^{k},\\
  \ip{u}{q} &= 0 && \forall q\in\Hspace^k,
\end{aligned}}
```

with $B_j(w,z)\,\dd s = \tr w\wedge\tr\hodge z$ the boundary pairing of {eq}`hodge-ibp-forms` for $\dd$ acting
on $j$-forms (the {ref}`proxy operator table <hodge-tab-operators>`). The terms on essential faces
$\Gamma_e$ drop out because the test functions have vanishing trace there. Absent pieces:

- $\sigma,\tau$ and the first row for $k=0$ (primal problem);
- $\ip{\dd u}{\dd v}$ and the $B_k$ term for $k=n$;
- $p,q$ and the last row when $\Hspace^k=\{0\}$.

```{admonition} Remark (relation to AFW)
:class: note

Arnold–Falk–Winther write the first row as
$\ip{\sigma}{\tau}-\ip{u}{\dd\tau}=-\int_{\Gamma_n} B_{k-1}(\tau,g_u)$.
{py:func}`~dimswe.boundary_conditions.build_natural_terms` returns the boundary functionals in that
(unscaled) convention, i.e. $\sigma$-term $=-\sum_{\text{faces}}\int B_{k-1}(\tau,g_u)$, and
`EllipticProblem._natural_terms` negates it.
```

In block form, with $M_\sigma$ the $V^{k-1}$ mass matrix, $D$ the matrix of $\ip{\dd\sigma}{v}$, $K$ that
of $\ip{\dd u}{\dd v}$ and $C$ that of $\ip{p}{v}$,

$$
\begin{pmatrix} -M_\sigma & D^T & 0\\ D & K & C\\ 0 & C^T & 0 \end{pmatrix}
\begin{pmatrix}\sigma\\ u\\ p\end{pmatrix} =
\begin{pmatrix} b_\sigma\\ b_u\\ 0\end{pmatrix},
$$

which is symmetric and indefinite.

(hodge-proxies)=
## Vector proxies

The code represents forms by scalar or vector *proxies*: $0$- and $n$-forms by scalars, intermediate degrees
by vectors in $\R^n$. All proxy maps below are pointwise isometries (rotations and sign changes), so the
$L^2$ inner product of forms is the ordinary $\int u\cdot v$ (or $\int uv$) of proxies, and the mass
matrices are the usual ones.

### The proxy maps

1D ($\Lambda^0\to\Lambda^1$)
: $w\mapsto w$, $a\,\dd x\mapsto a$.

2D grad-curl ($\Lambda^1$ proxy in $H(\mathrm{curl})$)
: $a\,\dd x+b\,\dd y\mapsto (a,b)$, $c\,\dd x\wedge\dd y\mapsto c$.

2D curl-div ($\Lambda^1$ proxy in $H(\mathrm{div})$, rotated)
: $a\,\dd x+b\,\dd y\mapsto (-b,\,a)$, $c\,\dd x\wedge\dd y\mapsto -c$.

3D
: $a_1\dd x+a_2\dd y+a_3\dd z\mapsto(a_1,a_2,a_3)$;
  $b_1\,\dd y\wedge\dd z+b_2\,\dd z\wedge\dd x+b_3\,\dd x\wedge\dd y\mapsto(b_1,b_2,b_3)$;
  $c\,\dd x\wedge\dd y\wedge\dd z\mapsto c$.

**Why the curl-div 2-form proxy carries a minus sign.** In the curl-div complex the 1-form proxy is the
rotation $R(a,b)=(-b,a)$ of the Cartesian components. It is forced by requiring that $\dd$ on 0-forms be
$\skewgrad w = (-\partial_y w,\partial_x w)$: $\dd w = w_x\dd x+w_y\dd y\mapsto(-w_y,w_x)$. With $\dd$ on
1-forms equal to $\div$,

$$
\dd(a\,\dd x+b\,\dd y) = (\partial_x b-\partial_y a)\,\dd x\wedge\dd y,
\qquad \div(-b,a) = -(\partial_x b - \partial_y a),
$$

so the scalar proxy of $c\,\dd x\wedge\dd y$ must be $-c$. Flipping the 1-form map instead would break
$\dd w=\skewgrad w$. This sign is invisible in the operators (which are written directly in proxies) and in
the harmonic *spans*; it only fixes the sign of the constant 2-form proxy ({ref}`hodge-constant`).

### Operators, adjoints and boundary pairings

The {ref}`proxy operator table <hodge-tab-operators>` is implemented by
{py:func}`~dimswe.differential_forms.exterior_derivative`, {py:func}`~dimswe.differential_forms.codifferential`
and {py:func}`~dimswe.differential_forms.boundary_pairing`. Here $n$ is the outward unit normal,

$$
\skewgrad w = (-\partial_y w,\ \partial_x w),\qquad
\curltwo w = \partial_x w_1 - \partial_y w_0,\qquad
a\times b = a_0 b_1 - a_1 b_0\ \ \text{(2D, scalar)},
$$

matching {py:func}`~dimswe.ufl_helpers.skewgrad` and {py:func}`~dimswe.ufl_helpers.curl2D`.

(hodge-tab-operators)=
```{table} Proxy operators
| case ($w\in\Lambda^k$, $z\in\Lambda^{k+1}$) | $\dd w$ | $\cod z$ | $B_k(w,z)$ |
| --- | --- | --- | --- |
| 1D, $k=0$ | $\partial_x w$ | $-\partial_x z$ | $w\,z\,n$ |
| 2D grad-curl and 3D, $k=0$ | $\grad w$ | $-\div z$ | $w\,(z\cdot n)$ |
| 2D curl-div, $k=0$ | $\skewgrad w$ | $-\curltwo z$ | $w\,(n\times z)$ |
| 2D grad-curl, $k=1$ | $\curltwo w$ | $-\skewgrad z=(\partial_y z,-\partial_x z)$ | $(n\times w)\,z$ |
| 3D, $k=1$ | $\curl w$ | $\curl z$ | $(n\times w)\cdot z$ |
| 2D curl-div $k=1$, 3D $k=2$ | $\div w$ | $-\grad z$ | $(w\cdot n)\,z$ |
| any, $k=n$ | $0$ (`None`) | — | $0$ |
```

$\cod$ in row $k$ is $\cod_{k+1}$, the adjoint of $\dd_k$; it maps $(k+1)$-form proxies to $k$-form proxies.
`codifferential(z, j, ...)` takes the degree $j$ of its argument $z$ and returns `None` for $j=0$.

Each row satisfies the proxy version of {eq}`hodge-ibp-forms`,

```{math}
:label: hodge-ibp

\int_\Omega \dd w\cdot z\,\dd x = \int_\Omega w\cdot \cod z\,\dd x + \int_{\partial\Omega} B_k(w,z)\,\dd s .
```

For example, for 2D curl-div $k=0$:

$$
\int(-w_y z_0 + w_x z_1) = \int w\,(\partial_y z_0-\partial_x z_1) + \int_{\partial\Omega} w\,(n_x z_1-n_y z_0),
$$

i.e. $\cod z=-\curltwo z$ and $B=w\,(n\times z)$; for 2D grad-curl $k=1$:

$$
\int(\partial_x w_1-\partial_y w_0)z = \int w\cdot(\partial_y z,-\partial_x z) + \int_{\partial\Omega}(n_x w_1-n_y w_0)z .
$$

The remaining rows are the classical Green formulas. All signs are checked by
`tests/unit/test_differential_forms.py::test_integration_by_parts_identity` (random smooth fields, all 8
cases with $k<n$), together with $\dd^2=0$ (symbolic and on discrete functions) and $\cod^2=0$.

### The Hodge Laplacian of the proxies

Because the proxy maps are constant isometries on a flat domain, $\Delta_H$ acts on every proxy as minus the
componentwise Laplacian:

$$
\begin{array}{lll}
k=0: & \cod\dd u = -\div\grad u = -\Delta u & (\text{curl-div: } -\curltwo\skewgrad u = -\Delta u),\\[2pt]
\text{2D grad-curl } k=1: & \dd\cod u+\cod\dd u = -\grad\div u + \operatorname{rot}\curltwo u = -\Delta u,\\[2pt]
\text{3D } k=1: & -\grad\div u + \curl\curl u = -\Delta u,\\[2pt]
\text{3D } k=2: & \curl\curl u - \grad\div u = -\Delta u,\\[2pt]
k=n: & \dd\cod u = -\div\grad u \ \ (\text{2D grad-curl: } -\curltwo\skewgrad u) = -\Delta u,
\end{array}
$$

with $\operatorname{rot}c = (\partial_y c,-\partial_x c)$. This is verified for all 12 cases by
`test_hodge_laplacian_is_minus_vector_laplacian` and is how
{py:func}`~dimswe.differential_forms.hodge_laplacian_expr` turns an exact solution into a source.

### Discrete spaces

For the `Q` family (tensor-product $Q_r^-$ spaces on quadrilaterals and extruded hexahedra, order $r$) the
discrete complex used by {py:func}`~dimswe.differential_forms.form_space` is

| | $V^0$ | $V^1$ | $V^2$ | $V^3$ |
| --- | --- | --- | --- | --- |
| 1D | $\mathrm{CG}_r$ | $\mathrm{DG}_{r-1}$ | | |
| 2D grad-curl | $\mathrm{CG}_r$ | $\mathrm{RTCE}_r$ | $\mathrm{DG}_{r-1}$ | |
| 2D curl-div | $\mathrm{CG}_r$ | $\mathrm{RTCF}_r$ | $\mathrm{DG}_{r-1}$ | |
| 3D | $\mathrm{CG}_r$ | $\mathrm{NCE}_r$ | $\mathrm{NCF}_r$ | $\mathrm{DG}_{r-1}$ |

The other families (`spatial-discretization.family`, element table in
{py:func}`~dimswe.meshes.family_elements`) are, with $n$ the dimension:

| family | $V^0$ | $V^1$ ($H(\mathrm{curl})$) | $V^{n-1}$ ($H(\mathrm{div})$) | $V^n$ |
| --- | --- | --- | --- | --- |
| `P-` ($\mathcal{P}_r^-$, simplices) | $\mathrm{CG}_r$ | $\mathrm{N1curl}_r$ | $\mathrm{RT}_r$ | $\mathrm{DG}_{r-1}$ |
| `P+` ($\mathcal{P}_r$, simplices, $r\ge n$) | $\mathrm{CG}_r$ | $\mathrm{N2curl}_{r-1}$ | $\mathrm{BDM}_{r-n+1}$ | $\mathrm{DG}_{r-n}$ |
| `S-` (trimmed serendipity; unusable, see below) | $\mathrm{S}_r$ | $\mathrm{SminusCurl}_r$ | $\mathrm{SminusDiv}_r$ | $\mathrm{DPC}_{r-1}$ |
| `S` (serendipity, 2D, $r\ge2$) | $\mathrm{S}_r$ | $\mathrm{BDMCE}_{r-1}$ | $\mathrm{BDMCF}_{r-1}$ | $\mathrm{DPC}_{r-2}$ |

The table gives the 2D / 3D element names where they differ. 1D is $\mathrm{CG}_r\to\mathrm{DG}_{r-1}$ for
every family. The serendipity families are 2D only, since Firedrake supports only Q/DQ elements on
hexahedra, and `S-` is currently rejected altogether because FIAT's trimmed serendipity elements do not
implement a dual basis, which FIAT needs even to assemble forms.

Each is a subcomplex ($\dd V^k\subset V^{k+1}$, checked numerically by `tests/unit/test_derham_families.py`).
3D Q-family meshes are extruded, because NCE/NCF are only available on extruded hexahedra. RTCE/RTCF/NCE/NCF,
the trimmed serendipity elements and BDMCE/BDMCF cannot be interpolated into, so data (harmonic forms,
essential boundary data, diagnostics) are put into them by an explicit $L^2$ projection
({py:func}`~dimswe.harmonic_forms.interpolate_or_project`).

(hodge-bc)=
## Boundary conditions

### Faces

Every bounded direction contributes two logical faces; periodic directions contribute none:

| direction | low side | high side |
| --- | --- | --- |
| $x$ | `left` | `right` |
| $y$ | `bottom` | `top` |
| $z$ | `back` | `front` |

In 3D the logical `bottom`/`top` are the $y$ faces; the $z$ faces are `back`/`front` even though on extruded
meshes Firedrake calls them `"bottom"`/`"top"` (measures `ds_b`/`ds_t`). Firedrake subdomain ids are
numbered consecutively $1,2,\dots$ over the bounded directions (low side first) for intervals, rectangles,
`PeriodicRectangleMesh` and the base of extruded meshes; non-extruded 3D meshes (`BoxMesh`,
`PeriodicBoxMesh`) keep the fixed ids 1–6. {py:func}`~dimswe.boundary_conditions.verify_boundary_registry`
checks this geometrically.

### Essential and natural conditions

Each face carries one type. With $\tr$ the tangential trace and $\tr\hodge$ the trace of the Hodge dual
("normal" trace),

- **essential** ($\Gamma_e$): $\tr u = \tr g_u$ and $\tr\sigma=\tr g_\sigma$, imposed strongly by
  `DirichletBC` on the natural trace of each space (value for CG, tangential trace for $H(\mathrm{curl})$,
  normal trace for $H(\mathrm{div})$, nothing for DG);
- **natural** ($\Gamma_n$): $\tr\hodge u=\tr\hodge g_u$ and $\tr\hodge\dd u = \tr\hodge g_{\dd u}$, imposed
  weakly by the boundary functionals of {eq}`hodge-mixed`.

The data are passed as *full fields* ($g_u$, $g_\sigma=\cod g_u$, $g_{\dd u}=\dd g_u$, by default from the
exact solution); the traces and pairings are applied by the code. Their meaning per case:

| case | essential | natural |
| --- | --- | --- |
| $k=0$ | $u=g$ (Dirichlet) | $\nabla u\cdot n = g$ (Neumann) |
| $k=n$, $\sigma\in H(\mathrm{div})$ or CG (1D) | $\sigma\cdot n=g$ (flux) | $u=g$ (weak Dirichlet) |
| $k=n=2$, grad-curl ($\sigma\in H(\mathrm{curl})$) | $n\times\sigma=g$ | $u=g$ (weak) |
| 2D grad-curl $k=1$ ($u\in H(\mathrm{curl})$) | $n\times u$, $\sigma=-\div u$ | $u\cdot n$, $\curltwo u$ |
| 2D curl-div $k=1$ ($u\in H(\mathrm{div})$) | $u\cdot n$, $\sigma=-\curltwo u$ | $n\times u$, $\div u$ |
| 3D $k=1$ ($u\in H(\mathrm{curl})$) | $n\times u$, $\sigma=-\div u$ | $u\cdot n$, $n\times\curl u$ |
| 3D $k=2$ ($u\in H(\mathrm{div})$) | $u\cdot n$, $n\times\sigma$ ($\sigma=\curl u$) | $n\times u$, $\div u$ |

(hodge-harmonic)=
## Harmonic forms

### Definition and the Künneth rule

$$
\Hspace^k = \{h\in\Lambda^k: \dd h=0,\ \cod h=0,\ \tr h=0 \text{ on }\Gamma_e,\ \tr\hodge h=0\text{ on }\Gamma_n\}.
$$

For a constant form $\dd x^I$ on a face normal to $x_i$,

$$
\tr\,\dd x^I = 0 \iff i\in I, \qquad \tr\hodge\dd x^I = 0 \iff i\notin I .
$$

Let $P$ be the periodic directions, $E$ the bounded directions with both faces essential and $N$ those with
both faces natural. Then (Künneth):

- if some bounded direction has different types on its two faces, $\Hspace^k=\{0\}$;
- otherwise $\Hspace^k=\operatorname{span}\{\dd x^I: E\subseteq I\subseteq E\cup P,\ |I|=k\}$, of dimension
  $\binom{|P|}{k-|E|}$.

Examples:

- $k=0$ all-natural gives the constants;
- $k=n$ all-essential gives the volume form;
- fully periodic gives all $\binom{n}{k}$ constant forms;
- a periodic-$x$ cylinder with natural $y$ faces has $\Hspace^1=\operatorname{span}\{\dd x\}$, and with
  essential $y$ faces $\Hspace^1=\operatorname{span}\{\dd y\}$.

This is {py:func}`~dimswe.harmonic_forms.harmonic_index_sets`. Constant forms lie in every discrete space
and are discretely harmonic: $\dd h=0$ and $\ip{h}{\dd\tau}=0$ for all $\tau\in V^{k-1}$ with the essential
conditions (checked by `test_harmonic_basis_is_discretely_harmonic`).

(hodge-constant)=
### Proxies of constant forms

{py:func}`constant_form_values(I, k, n, complex) <dimswe.differential_forms.constant_form_values>`, with
$I$ in increasing order:

| case | proxy of $\dd x^I$ |
| --- | --- |
| $k=0$ | $1$ |
| $k=n$ | $1$, except 2D curl-div: $\dd x\wedge\dd y\mapsto -1$ |
| $H(\mathrm{curl})$ 1-forms (2D grad-curl, 3D) | $\dd x_i\mapsto e_i$ |
| 2D curl-div 1-forms | $\dd x\mapsto(0,1)$, $\dd y\mapsto(-1,0)$ |
| 3D 2-forms | $\dd y\wedge\dd z\mapsto e_x$, $\dd x\wedge\dd z\mapsto -e_y$, $\dd x\wedge\dd y\mapsto e_z$ |

The 3D entry $\dd x\wedge\dd z\mapsto -e_y$ is the increasing-order statement of $\dd z\wedge\dd x\mapsto e_y$.
All values are pinned by $\dd(x_{i_1}\,\dd x^{I\setminus\{i_1\}}) = \dd x^I$ evaluated with the operators of
the {ref}`proxy operator table <hodge-tab-operators>` (`test_constant_form_proxy_matches_d_of_coordinates`);
e.g. $\curl(0,0,x)=(0,-1,0)$ and, in curl-div, $\div(x\,(-1,0))=-1$.

### Orthonormal basis

{py:func}`~dimswe.harmonic_forms.orthonormalize_harmonic_basis` puts each constant proxy into $V^k$
(interpolation, or $L^2$ projection with LU, which is exact since $V^k$ contains constants) and applies
modified Gram–Schmidt twice in the $L^2$ inner product. All later formulas use this $L^2$-orthonormal basis
$\{h_i\}_{i=1}^m$.

### Compatibility of exact data

```{admonition} Proposition
:class: important

Let $u$ be smooth, $\sigma=\cod u$, $f=\Delta_H u$, and take exact boundary data. Then the solution of
{eq}`hodge-mixed` has $p=0$ (up to discretization of the data).
```

```{admonition} Proof (sketch)

Let $h\in\Hspace^k$, so $\dd h=0$ and $\cod h=0$. For the exact fields, {eq}`hodge-ibp` applied to
$\ip{\dd\sigma}{h}$ and to $\ip{\dd u}{\dd h}=0$ gives

$$
\ip{f}{h}=\ip{\dd\sigma+\cod\dd u}{h}=\int_{\partial\Omega}B_{k-1}(\sigma,h)-\int_{\partial\Omega}B_k(h,\dd u).
$$

Testing the second row of {eq}`hodge-mixed` with $v=h$ and using
$\ip{\dd\sigma_h}{h}=\int_{\partial\Omega}B_{k-1}(\sigma_h,h)$ gives

$$
\ip{p}{h} = \int_{\partial\Omega} B_{k-1}(\sigma-\sigma_h,h) - \int_{\Gamma_e}B_k(h,\dd u)
          + \int_{\Gamma_n}B_k(h,g_{\dd u}-\dd u) .
$$

On $\Gamma_e$, $\tr\sigma_h=\tr g_\sigma=\tr\sigma$ and $\tr h=0$, so both $\Gamma_e$ terms vanish; on
$\Gamma_n$, $\tr\hodge h=0$ kills $B_{k-1}(\sigma-\sigma_h,h)$ and $g_{\dd u}=\dd u$ kills the last term. ∎
```

### Numerical harmonic forms

On meshes without the box structure (or with `harmonic_forms: numerical`) the basis is computed: the
harmonic forms are the kernel $\{(0,h)\}$ of the mixed operator with homogeneous BCs, i.e. the eigenvectors
with $\lambda=0$ of the eigenproblem of {ref}`hodge-eigen`.

Their number is the Betti number $b_k=\dim V^k_0-\operatorname{rank}\dd_k-\operatorname{rank}\dd_{k-1}$ of
the discrete complex relative to $\Gamma_e$. It is computed independently from incidence ranks on the
lowest-order complex (cohomology does not depend on the order) and used as a check, together with
$\|\sigma\|\ll\|u\|$ for every accepted mode and the spectral gap between the zero and the first non-zero
eigenvalue ({py:mod}`dimswe.topology`, {py:mod}`dimswe.numerical_harmonic`).

Hence manufactured problems only need $u\perp\Hspace^k$ (zero mean of every proxy component) for $u_h$ to
approximate $u$ directly. {py:class}`~dimswe.elliptic_problems.SineProblem` uses full-period factors
$\sin(2\pi m_i s_i+\phi)$ in normalized coordinates $s_i\in[0,1]$, which are periodic and zero-mean in every
direction. Errors are always measured against $u-P_{\Hspace}u$.
{py:class}`~dimswe.elliptic_problems.IncompatibleSourceProblem` adds $\sum_I a_I\,\dd x^I$ (harmonic $I$
only) to $f$, so that $p=\sum_I a_I\,\dd x^I$.

(hodge-constraint)=
## Enforcing the harmonic constraint

### `lagrange`

$p=\sum_i p_i h_i$ with one *scalar* $\R$-space block per $h_i$ (Firedrake supports neither arguments on
vector-valued $\R$ spaces nor monolithic matrices with $\R$ blocks). The coupling is

$$
\sum_i \bigl[p_i\,\ip{h_i}{v} + q_i\,\ip{u}{h_i}\bigr]
$$

({py:func}`~dimswe.harmonic_forms.harmonic_constraint_form`). The bordered system is solved matrix-free with
right-preconditioned GMRES, preconditioned by the assembled

$$
a_P = a_0 + \varepsilon\ip{u}{v} + \sum_i p_i q_i ,
$$

where $a_0$ is {eq}`hodge-mixed` without the coupling and $\varepsilon =$ `lagrange_regularization`
(default 1): an additive fieldsplit with `AssembledPC` + LU on the non-$\R$ blocks and the identity on the
$\R$ blocks. On non-harmonic modes the preconditioned operator has eigenvalues $\lambda/(\lambda+\varepsilon)$
($\lambda$ the Hodge Laplacian eigenvalues), and the $m$ harmonic directions coupled to $p$ add $2m$
eigenvalues $\pm(\varepsilon|\Omega|)^{-1/2}$, so few iterations are needed; $\varepsilon$ should be small
compared to $\pi^2/L^2$.

### `nullspace`

Drop $p$ and the last row. The operator is singular with kernel $\{(\sigma,u)=(0,h):h\in\Hspace^k\}$: indeed
$\ip{h}{\dd\tau}=0$ and $\dd h=0$. Since the operator is symmetric ({ref}`hodge-weak`), the kernel is also the
cokernel. The solve proceeds as follows (`EllipticProblem._solve_nullspace`):

1. **Lift** the essential data explicitly: $w=w_g+w_0$, where $w_g$ carries the `DirichletBC` values, and
   assemble $b=L-a(w_g,\cdot)$, zeroed on the constrained dofs.
2. **Project** $b$ orthogonal to the harmonic forms: $b\leftarrow b-\sum_i b(h_i)\,Mh_i$ on the $u$ block,
   with $M$ the $V^k$ mass matrix and $Mh_i$ zeroed on the constrained rows. Since
   $\ip{h_i}{h_j}=\delta_{ij}$ this gives $b(h_i)=0$, and $p_i=b(h_i)$ are the reported coefficients
   ({py:func}`~dimswe.harmonic_forms.project_rhs_orthogonal_to_harmonic`).
3. **Solve** for $w_0$ with homogeneous BCs and the nullspace attached (`VectorSpaceBasis`,
   $\ell^2$-orthonormalized as PETSc requires), with either
   - right-preconditioned GMRES, preconditioned by the LU of the regularized, non-singular
     $a+\varepsilon\ip{u}{v}$, or
   - MINRES and the Riesz-map preconditioner
     $\ip{\sigma}{\tau}+\ip{\dd\sigma}{\dd\tau}+\ip{u}{v}+\ip{\dd u}{\dd v}$.
4. **Remove** the harmonic part: $u\leftarrow u-\sum_i\ip{u}{h_i}h_i$.

The lifting must come *before* the projection. Firedrake's own lifting would run after it and, with nonzero
$g_\sigma$, reintroduce a harmonic component, since $\ip{h}{\dd\tau_j}\neq0$ for basis functions $\tau_j$
with nonzero trace on $\Gamma_e$.

### Consistency of the two approaches

Both give the same $(\sigma_h,u_h,p_h)$. Testing the `lagrange` system with $(0,h_j,0)$ gives
$p_j = b_u(h_j)-\ip{\dd\sigma_h}{h_j}$, and $\ip{\dd(\sigma_h-\sigma_g)}{h_j}=0$ because $\sigma_h-\sigma_g$
satisfies the homogeneous essential conditions, so $p_j$ equals the coefficient of the lifted rhs.

In practice this requires *the same quadrature in both paths*: the code always uses an explicit degree
(`elliptic.quadrature_degree`, default $2r+2$). With UFL's per-form estimate, the combined mixed residual of
`lagrange` and the separately assembled rhs of `nullspace` integrate the source with different rules, and
the solutions differ at the quadrature-error level (observed in 1D, $\sim10^{-5}$). In both approaches $p$ is
reported as a Function in $V^k$.

(hodge-coefficients)=
## Variable coefficients

With $\mu$ on $\Lambda^{k-1}$, $\kappa$ on $\Lambda^{k+1}$ and $c\ge0$ on $\Lambda^k$ (scalars, or SPD tensors
on vector proxies), the code solves $Lu=\dd(\mu^{-1}\cod u)+\cod(\kappa\,\dd u)+c\,u=f$ through

$$
\begin{aligned}
-\ip{\mu\sigma}{\tau}+\ip{u}{\dd\tau} &= \textstyle\int_{\Gamma_n}B_{k-1}(\tau,g_u),\\
\ip{\dd\sigma}{v}+\ip{\kappa\,\dd u}{\dd v}+\ip{c\,u}{v}+\ip{p}{v} &= \ip{f}{v}+\textstyle\int_{\Gamma_n}B_k(v,g_{\dd u}),
\end{aligned}
$$

so $\sigma=\mu^{-1}\cod u$ and the natural datum is the flux $g_{\dd u}=\kappa\,\dd u$, from
$\ip{\cod(\kappa\,\dd u)}{v}=\ip{\kappa\,\dd u}{\dd v}-\int_{\partial\Omega}B_k(v,\kappa\,\dd u)$. The $u$ inner
product is unweighted, so the kernel $\{(0,h)\}$ and the harmonic rule are unchanged; $c>0$ everywhere makes
the problem non-singular and removes the harmonic constraint.

Coefficients marked `treat_as_coeff` are optimization parameters $m$ (with $\exp\theta$ for a log
parametrization). With $R(w;m)=a(w,\cdot;m)-L$ and the adjoint $A^T\lambda=\partial J/\partial w$ (the
operator is symmetric), $\dd J/\dd m=-\lambda^T\partial R/\partial m$. Since $R$ is linear in $w$ and only $A$
depends on $m$, a Hessian-vector product along $\delta m$ needs

- a tangent solve $A\,\delta w=-\partial_m R[\delta m]$, and
- a second-order adjoint solve $A\,\delta\lambda=J_{ww}\delta w-(\partial_m A[\delta m])\lambda$,

after which $\nabla^2 J\,\delta m$ is the directional derivative of $-\partial_m R(w,m)^T\lambda$ along
$(\delta\lambda,\delta w,\delta m)$.

For the eigenproblem the same weights enter $A$ while $M$ stays the unweighted $u$ mass; for constant scalars
the spectrum is $\kappa\lambda_0+c$ ($k=0$), $\lambda_0/\mu+c$ ($k=n$), and $\kappa\lambda_0+c$ for $0<k<n$
only when $\kappa\mu=1$.

(hodge-eigen)=
## Eigenproblems

{py:class}`~dimswe.elliptic_eigen.HodgeLaplacianEigenproblem` (`model.type: elliptic-eigen`) finds $\lambda$
and $(\sigma,u)\neq0$ with homogeneous boundary conditions and

$$
-\ip{\sigma}{\tau} + \ip{u}{\dd\tau} = 0, \qquad
\ip{\dd\sigma}{v} + \ip{\dd u}{\dd v} = \lambda\,\ip{u}{v},
$$

i.e. $Ax=\lambda Mx$ with $A$ the symmetric operator of {eq}`hodge-mixed` and $M$ the $u$-block mass, which
is singular on the $\sigma$ block. Eliminating $\sigma=M_\sigma^{-1}D^T u$ gives
$(DM_\sigma^{-1}D^T+K)u=\lambda M_u u$, so $\lambda\ge0$; with the sign convention of {ref}`hodge-weak` no
eigenvalue changes sign.

Shift-and-invert maps the infinite eigenvalues of the singular $M$ to $0$, away from the target. The default
target is $-1$ rather than $0$: when $\Hspace^k\neq\{0\}$, $A$ is singular and $A-0\cdot M$ cannot be
factored. The harmonic forms are the eigenvectors $(0,h)$ with $\lambda=0$; they are kept (and counted) or
deflated.

On a box with one BC type per face the eigenforms separate into $f(x)\,\dd x^I$, $|I|=k$, with $f$ a product
of 1D factors. Per direction $x_i$ of length $L$:

- both faces essential: $\cos$ ($m\ge0$) for $i\in I$ and $\sin$ ($m\ge1$) otherwise;
- both faces natural: the reverse;
- periodic: $\cos$ and $\sin$ with $(2\pi m/L)^2$ (one mode at $m=0$, two otherwise);
- mixed: quarter waves $((m+\tfrac12)\pi/L)^2$.

Then $\lambda=\sum_i\lambda_i$ and the spectrum is the multiset union over $I$
({py:func}`~dimswe.elliptic_eigen.exact_box_eigenvalues`); the multiplicity of $0$ reproduces the Künneth
rule of {ref}`hodge-harmonic`.

(hodge-solvers)=
## Solvers

The system {eq}`hodge-mixed` is symmetric indefinite. Besides direct LU, the code offers MINRES with the
block-diagonal Riesz-map preconditioner of Arnold, Falk and Winther,

$$
P=\begin{pmatrix}R_{k-1}&0\\0&R_k\end{pmatrix},\qquad
R_{k-1}:\ \ip{\mu\sigma}{\tau}+\ip{\dd\sigma}{\dd\tau},\qquad
R_k:\ \ip{(1+c)\,u}{v}+\ip{\kappa\,\dd u}{\dd v},
$$

the weighted $H\Lambda^{k-1}\times H\Lambda^k$ inner product, for which the preconditioned operator has a
mesh-independent spectrum. The blocks are approximated by

- algebraic multigrid (BoomerAMG on $H^1$, Hypre AMS/ADS on lowest-order simplicial
  $H(\mathrm{curl})$/$H(\mathrm{div})$),
- geometric multigrid on a mesh hierarchy with vertex-star patch smoothers (which capture the kernel of $\dd$
  in $H(\mathrm{curl})$ and $H(\mathrm{div})$), or
- $p$-multigrid;

the $L^2$ block is a block-diagonal mass matrix. For $k=n$ a Schur-complement fieldsplit with a
diagonal-mass approximation is available for comparison. With harmonic forms the `nullspace` treatment is
the scalable one; the `lagrange` multiplier rows are dense.

(hodge-code)=
## Map from formulas to code

| item | implementation |
| --- | --- |
| spaces $V^k$ | {py:func}`~dimswe.differential_forms.form_space` (wraps {py:func}`~dimswe.differential_forms.get_diff_form_space`) |
| $\dd$, $\cod$, $B_k$ ({ref}`proxy operator table <hodge-tab-operators>`) | {py:func}`~dimswe.differential_forms.exterior_derivative`, {py:func}`~dimswe.differential_forms.codifferential`, {py:func}`~dimswe.differential_forms.boundary_pairing` |
| $\Delta_H$ | {py:func}`~dimswe.differential_forms.hodge_laplacian_expr` |
| constant-form proxies | {py:func}`~dimswe.differential_forms.constant_form_values`, {py:func}`~dimswe.differential_forms.constant_form_proxy`, {py:func}`~dimswe.differential_forms.normalize_index_set` |
| faces, ids, measures | {py:func}`~dimswe.boundary_conditions.build_face_registry`, {py:func}`~dimswe.boundary_conditions.measure_for` |
| essential / natural BCs | {py:func}`~dimswe.boundary_conditions.build_essential_bcs`, {py:func}`~dimswe.boundary_conditions.build_natural_terms` |
| harmonic rule and basis | {py:func}`~dimswe.harmonic_forms.harmonic_index_sets`, {py:func}`~dimswe.harmonic_forms.harmonic_basis`, {py:func}`~dimswe.harmonic_forms.orthonormalize_harmonic_basis` |
| `lagrange` pieces | {py:func}`~dimswe.harmonic_forms.harmonic_multiplier_space`, {py:func}`~dimswe.harmonic_forms.harmonic_constraint_form`, {py:func}`~dimswe.harmonic_forms.lagrange_preconditioner_form`, {py:func}`~dimswe.harmonic_forms.lagrange_solver_parameters` |
| `nullspace` pieces | {py:func}`~dimswe.harmonic_forms.project_rhs_orthogonal_to_harmonic`, {py:func}`~dimswe.harmonic_forms.build_harmonic_nullspace`, {py:func}`~dimswe.harmonic_forms.remove_harmonic_component` |
| problem data, MMS | {py:mod}`dimswe.elliptic_problems` ({py:class}`~dimswe.elliptic_problems.SineProblem`, {py:class}`~dimswe.elliptic_problems.PolynomialProblem`, …, {py:func}`~dimswe.elliptic_problems.collect_boundary_data`) |
| mixed system {eq}`hodge-mixed`, solve, errors | {py:class}`~dimswe.elliptic.EllipticProblem`, {py:class}`~dimswe.elliptic.EllipticConfig`, {py:func}`~dimswe.elliptic.elliptic_solver_parameters` |
| shared builders | {py:func}`~dimswe.elliptic.build_block_layout`, {py:func}`~dimswe.elliptic.split_arguments`, {py:func}`~dimswe.elliptic.hodge_bilinear_form`, {py:func}`~dimswe.elliptic.riesz_form` |
| eigenproblems, exact spectra | {py:class}`~dimswe.elliptic_eigen.HodgeLaplacianEigenproblem`, {py:func}`~dimswe.elliptic_eigen.exact_box_eigenvalues` |
| solver parameters, Riesz maps | {py:func}`~dimswe.elliptic_solvers.get_elliptic_solver_parameters`, {py:func}`~dimswe.elliptic.riesz_form` |
| coefficients, sensitivities | {py:mod}`dimswe.elliptic_coefficients`, {py:func}`~dimswe.differential_forms.weighted_hodge_fields`, {py:meth}`~dimswe.elliptic.EllipticProblem.solve_adjoint`, {py:meth}`~dimswe.elliptic.EllipticProblem.coefficient_gradient`, {py:class}`~dimswe.optimize_common.SteadyStateConstrainedOptimization` |

## References

- D. N. Arnold, R. S. Falk, R. Winther, *Finite element exterior calculus, homological techniques, and
  applications*, Acta Numerica 15 (2006) 1–155.
- D. N. Arnold, R. S. Falk, R. Winther, *Finite element exterior calculus: from Hodge theory to numerical
  stability*, Bull. AMS 47 (2010) 281–354.
- D. N. Arnold, *Finite Element Exterior Calculus*, CBMS-NSF Regional Conference Series in Applied
  Mathematics 93, SIAM (2018).
