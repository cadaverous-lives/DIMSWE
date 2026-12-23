# LSR field inversion and closure training: interface plan

Branch `claude/project-thread-pxz52v` (off `main`).

## Status

* Built and tested: the numpy core (protocols, projection LSR with red-black(-red) shooting
  block solves, k-rollout / one-step / field-fit / joint objectives with exact gradients, EM0,
  L-BFGS, work counting), the L96 reference backend, the DIMSWE backend (LieSplit prefix with
  main's UFL tangents/adjoints; learned moist Euler child on the broken-GLL carrier, which with
  the analytical closure reproduces main's `Euler(threewayphysics)` child to round-off; setups
  A/B/C), and the driver `workflows/fieldinv_train.py` (`--method rollout|em0`).
* Tests: `tests/unit/test_inversion_{core,closures,firedrake}.py`,
  `tests/integration/test_fieldinv_train.py` (finite differences, transpose identities, dense
  solves, the projection limit of NOTE_LSR_FILTER.md Lemma 1).
* LSR check (`--method estep`, `workflows/fieldinv_study.sh`): `core.lsr.window_projection`
  projects the remapped background onto the dynamics in the prior's metric with one Gauss–Newton
  block over the whole window, solved to 1e-12. This is not the MAP estimate of the global
  problem: projection LSR is alternating proximal projections onto the blocks' constraint sets,
  whose limit is the projection of the start onto their intersection only when the sets are
  affine (linear dynamics, exact block solves: NOTE_LSR_FILTER.md Lemma 1, von Neumann's
  alternating projections). For nonlinear dynamics it lands elsewhere on the manifold.
  On the 6×6 grid (`tests/mtswe-h1-moist.cfg`, 20 steps of spin-up, 2 steps, every value
  observed, noise 1 % of each field's spread, `--noise-scale std`), with the paper-centred sweep
  (`lsr_field_sweep`): exact block solves end 1.1e-6 (state) / 4.6e-7 (field) from the
  reference, relative to its move from the background and to its field (the curvature gap); the
  relative defect falls ~10× per sweep; the state error drops from 1.37e-4 (data) to 1.135e-4.
  Capping the inner CG (`--cg-maxiter`) moves the limit, since each sweep is centred on the
  iterate it starts from: 5 iterations land 1.2 % / 0.5 % away with state error 1.137e-4, at a
  fifth of the CG work; 2 iterations land 45 % / 19 % away, yet with a lower state error,
  1.059e-4 (the truncated solves damp the noise further). LSRMGinT's sweep (both colours centred
  on the sweep's start, red's multipliers passed to black) gives nearly the same numbers on this
  problem: 4.6e-6 / 1.9e-6 from the reference with exact solves, 1.2 % / 0.5 % with 5
  iterations, 44 % / 18 % with 2.
* Study setup (`workflows/fieldinv_study.sh`): full observations with noise 5 % of each field's
  spread (`--noise 0.05 --noise-scale std`, the defaults; sensor errors are absolute, so they are
  set against how much a field varies, not its mean; a field that is zero over the whole window
  gets the scale `h q_precip`), on the rain-active double vortex of Arjun's
  Test 2B (`workflows/examples/fieldinv_rain_active.cfg`, supersaturated start through
  `--vapour-loading`, since main's initial conditions stop at saturation). 12×12, 40 steps,
  loading 1.07: rain from step 5, above 1 % of its peak in 29 of 40 steps. At 5 % noise the moist
  child's increment per step, over the noise, is 0.29 (S), 1.5 (Qv), 22 (Qc) and 0.35 (Qr) in RMS
  over the 20 training steps, so per step the field is noise-dominated in S and Qr; summed over
  the training samples (√n · SNR ≥ 37 in every moist field, against 1.3k closure parameters) the
  closure stays identifiable.
* Not yet: `lsr_estep` (GN preconditioner) and joint GN–Krylov; MPI; band-limited field
  projection (NOTE_LSR_FILTER.md Sec. 9); the pyhommexx backend.

## The E-step prior (from the projection-LSR filter theory)

mlparareal `experiments/lsrtheta/NOTE_LSR_FILTER.md`: converged projection LSR returns the
field `F = 1/(1 + (w²/W) τ(ω, hλ))` of the background's defect, the Wiener gain for white
background error of precision `W` and a white field of precision `w_N²`. `core.lsr.wiener_prior`
sets, per degree of freedom, `W = 1/σ_obs²` on observed values at data times and `1/σ_bg²`
elsewhere, and `w_N² = 1/σ_c²` per field (`σ_c = 0`: no field). The driver estimates `σ_bg` and
`σ_c` from the innovations over one data interval and widens the filter (`--widen`, default:
half-power at the data's Nyquist frequency `π/K`), since a wide filter that lets some noise
into the field is preferred to losing identifiable signal; the fit then separates the
state-correlated part. A scalar widening scales the filter's Lorentzian equally in `ω` and `hλ`;
widening along `λ` passes spatial noise from the stable small-scale tail, which the fit handles
worse than temporal noise. So with `--narrow-lambda` (default) the field precision becomes
`W_c (M + κ_λ (hΛ)ᵀ M (hΛ))` (`core.lsr.rate_weighted_field`, LSRMGinT's `prior_weights`),
with `hΛ` the linearised hyperviscosity child (`backends.firedrake.ChildRate`) and
`κ_λ = (κ² − 1)/z_W²`, which keeps the `λ` half-power at its Wiener value while `ω` widens.
It is local in time, so the projection limit (Lemma 1) still holds.

## Goal

Learn a moist-physics closure for DIMSWE from sparse, noisy observations with the
methods of the LSR-θ study (k-step rollouts, EM0, later joint MAP and Gauss–Newton–Krylov),
ported from the Julia code (LSRMGinT.jl `src/pde/lsr_field_pde.jl`, mlparareal
`experiments/lsrtheta/julia/common/`). Everything is matrix free, so that a pyhommexx
backend (step, `dpfad` tangent, `prim_step_adj` adjoint) can be plugged in later.

## The problem, stated once

Window of `n` steps of size `h`, states `v_0..v_n`, one model step `Φ_θ`:

    J(v, θ) = (1/n) [ ½ Σ_j ‖√ω_j (H_j v_j − y_j)‖² / σ²  +  ½ Σ_j ‖r_j‖²_M / σ_c² ],
    r_j = (v_{j+1} − Φ_θ(v_j)) / h.

Two generalisations of the Julia code:

* `Φ_θ` is a whole step, not `Ψ + h N_θ`. DIMSWE's learned physics replaces the last
  moist child of the Lie split (`Φ_θ = M_θ ∘ P`), so it is not additive. The additive
  case is `Φ_θ(v) = Ψ(v) + h N_θ(v)`, and the LSR linearisation `Ã_j = Ψ' + h N_x'`
  is simply `∂Φ_θ/∂v`.
* Norms carry the FE mass matrix `M` (`‖r‖²_M = rᵀ M r`). For L96 `M = I`; for a
  spectral-element backend `M` is diagonal.

EM0 = projection-LSR E-step 0 (field form, `v_{j+1} = Φ_{θ0}(v_j) + h c_j`, from a
background, `c = 0`), then an M-step that fits θ to the inferred pairs: one-step
regression `Φ_θ(v_j) ≈ v_{j+1}` (Arjun's H1 objective, evaluated on inferred rather than
true states). k-rollout = Arjun's H_k objective on the observations.

## Layering

```
dimswe/inversion/
  core/            numpy only; no Firedrake, no JAX (enforced by a test)
    interfaces.py  the protocols below
    window.py      Window: observations, weights, σ, h, n; trajectory helpers
    krylov.py      pcg / flexible pcg on array blocks        (performance-critical)
    lsr.py         block shooting operators, red-black(-red) sweeps, projection-LSR E-step
    objectives.py  joint objective + gradient, k-rollout objective + gradient, H1 M-step loss
    em.py          em0()
    optim.py       L-BFGS (port of joint_lib.lbfgs!)
  backends/
    l96.py         numpy Lorenz-96 RK4 + closure; reference backend for the tests
    closures.py    pointwise MLP with hand-written jvp/vjp; setups A/B/C output maps
    firedrake.py   DIMSWE: FiredrakeSpace, SplitStepper (main's LieSplit prefix P +
                   LearnedMoistStep M_θ), point observations
    pyhommexx.py   stub with the same surface
workflows/fieldinv_train.py   driver: --method rollout|em0  --setup A|B|C  --config ...
```

Top-level and algorithm code (`em.py`, `objectives.py`, `lsr.py`) only calls the
protocols. Inner loops (MLP batches, block sweeps, Krylov) are separate functions.

## Protocols (`core/interfaces.py`)

All vectors are flat `float64` numpy arrays of a backend's degrees of freedom
(rank-local). *Primal* arrays are states/fields/tangents; *dual* arrays are gradients
and adjoints. `jvp` maps primal→primal, `vjp` maps dual→dual and is the exact
transpose of `jvp` in the plain coefficient pairing (`yᵀ(J x) = (Jᵀ y)ᵀ x`).

```python
class Space(Protocol):
    size: int
    def mass(self, x) -> dual            # M x
    def riesz(self, g) -> primal         # M⁻¹ g (solve)
    def mass_diag(self) -> array         # diagonal / lumped M, for preconditioners

class Linearisation(Protocol):           # Φ_θ at one state; may hold stages or recompute
    def jvp(self, dx) -> primal          # ∂Φ/∂v · dx
    def vjp(self, lam) -> dual           # (∂Φ/∂v)ᵀ λ
    def jvp_theta(self, dtheta) -> primal        # ∂Φ/∂θ · dθ
    def vjp_theta(self, lam) -> array(nθ)        # (∂Φ/∂θ)ᵀ λ

class Stepper(Protocol):
    space: Space
    h: float
    theta: array                         # read/written by the algorithms
    def step(self, v, j) -> primal                    # Φ_θ(v), step j (time t_j)
    def linearise(self, v, j) -> (primal, Linearisation)
    def linear_diag(self) -> array | None # diag approx of ∂Φ/∂v (preconditioner), optional

class Observations(Protocol):            # per point j, linear
    def apply(self, v, j) -> y                        # H_j v
    def adjoint(self, y, j) -> dual                   # H_jᵀ y
    def weights(self, j) -> ω_j | None                # None: point unobserved
    def gram_diag(self, j) -> array | None            # diag(H_jᵀ ω_j H_j), preconditioner
```

* Forcing directions: the field enters additively (`+ h c_j`), so its products are
  `h·q` and need nothing from the backend. A backend whose forcing enters inside the
  step (pyhommexx's additive-field workaround, Julia `fm_forced`) adds `cjvp/cvjp` to its
  `Linearisation`; `lsr.py` checks `hasattr` and takes the forced path.
* `linearise` returns a handle so that the LSR block solve holds one linearisation per
  step of the block (Julia `lins`), never the whole window. Firedrake keeps the stage
  checkpoint (`store_slot`) in the handle; pyhommexx can recompute from the stored state.
* Threads/MPI: a stepper is not assumed re-entrant; parallel sweeps take a list of them.

## Algorithms (`core/`)

* `lsr.block_shoot(...)`: port of `_field_block_shoot` (primal shooting CG on
  `ζ = (δv_a, q_a..q_{e−1})`), with `G_j` any diagonal state precision and the field prior
  `w_N² h M`. Diagonal preconditioner from `gram_diag`, `mass_diag`, `linear_diag`.
* `lsr.lsr_field_sweep(...)`: red-black (or red-black-red) sweep over blocks, the
  projection-LSR E-step, in the form of the LSR paper's Alg. 4.2: each block is centred on the
  states and fields it starts from (black sees red's update of the shared points) and no
  multipliers are passed. The state metric is `G_j = w_b M (1 + (W_s − 1) mask_j)` (or its Wiener
  form), without a background term: the same sweep as LSRMGinT's `lsr_field!`.
* `lsr.field_bgs_sweep(...)`: block Gauss–Seidel on a fixed problem (fixed centres, multipliers
  carried between blocks), LSRMGinT's `field_bgs!`.
* `lsr.lsr_estep(...)`: the GN-system preconditioner of `joint_lib.lsr_estep`, for the
  later GN–Krylov port (same block operators, linear right-hand side).
* `objectives.rollout_loss(theta, windows, k)`: value + gradient by one forward and one
  adjoint sweep per window (reset-to-observation starts, `M`-weighted misfit).
* `objectives.one_step_loss(theta, pairs)`: the M-step (H1) loss on inferred pairs.
* `objectives.joint_value_grad(v, theta)`: the joint objective (for joint MAP later).
* `em.em0(...)`: background → projection-LSR sweeps → M-step fit.
* `optim.lbfgs(...)`: port with the ftol stall stop. PyROL stays optional.

## DIMSWE backend (`backends/firedrake.py`)

* `FiredrakeSpace`: wraps the model's mixed space; `mass`/`riesz` reuse the persistent
  mass solver (main `assembly.py`).
* `SplitStepper`: `P` = main's `LieSplittingIntegrator` built from the non-moist
  children of the config's `termlist` (exact UFL tangents/adjoints, stage checkpointing
  via `store_slot`/`checkpoint_slot`); `M_θ` = `LearnedMoistStep`:
  `X⁺ = Y + h M⁻¹ Aᵀ G_θ(I Y)`, `I` = interpolation to the GLL carrier, `A` = weak source
  assembly, `G_θ` the pointwise closure. Its jvp/vjp are `I`, `A`, `M⁻¹` (linear) and the
  closure's batch jvp/vjp. This reuses the structure of `jax_moist_adapter.py` /
  `jax_moist_hvp.py` from `learned-physics`, without the JAX dependency (the closure is
  small enough for numpy batch kernels).
* Setups A/B/C: the output maps of `test2b_rain_learning.py` (A: network → A, analytical
  R; B: network → (A, R); C: network → four source densities), ported unchanged.
* Network: default 5→32→32 tanh (Arjun's) for parity. Options behind the same closure
  interface: physically scaled inputs (`q_v − q_sat`, `q_c − q_precip`, `s`), SiLU/wider
  hidden layers, and positivity-structured rates (softplus gates as in B+/BTP).

## Open choices (defaults in brackets)

1. Observations [point values of `h, Qv` on a sub-grid of GLL nodes every `m` steps,
   σ = 1% of the field's std]. Arjun trained on full truth states; sparse/noisy is new.
2. Background for E-step 0 [Φ_{θ0} = analytical-physics-free (dry + transport) rollout
   from the first observation, observed values remapped in].
3. θ0 for EM0 [closure off, i.e. moist child = identity].
4. `w_N`, block length [Wiener prior above; block = data interval].
