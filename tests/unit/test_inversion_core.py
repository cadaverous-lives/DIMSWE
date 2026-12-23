"""Tests of the backend-agnostic inversion core on the numpy Lorenz-96 backend and a linear model.

Derivatives are checked by finite differences and transpose identities; the LSR block solve and
sweep against dense solves of the same quadratic problems. No Firedrake needed.
"""

import ast
import pathlib

import numpy as np
import pytest

from dimswe.inversion.backends import l96
from dimswe.inversion.core import lsr, objectives
from dimswe.inversion.core.em import em0, remapped_background, MStepOptions
from dimswe.inversion.core.lsr import ProjectionOptions
from dimswe.inversion.core.optim import lbfgs

THETA_TRUE = np.array([0.2, -0.3, 0.0, -0.002])


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def stepper():
    return l96.L96Stepper(N=12, h=0.02, theta=THETA_TRUE)


def _attractor_state(st, rng, spinup=300):
    """A state on the model's attractor."""
    x = 8.0 + rng.standard_normal(st.space.size)
    for j in range(spinup):
        x = st.step(x, j)
    return x


# --- core purity -----------------------------------------------------------------------------

def test_core_imports_only_numpy():
    """The core must stay backend-agnostic: numpy, the standard library and itself only."""
    core = pathlib.Path(lsr.__file__).parent
    allowed = {"numpy", "__future__", "collections", "dataclasses", "typing", "time"}
    for path in core.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                names = [node.module.split(".")[0]]
            else:
                continue
            assert set(names) <= allowed, f"{path.name} imports {names}"


# --- the L96 backend's derivatives -------------------------------------------------------------

def test_l96_linearisation_matches_finite_differences(stepper, rng):
    """jvp and jvp_theta against central differences; vjp/vjp_theta are their transposes."""
    x = _attractor_state(stepper, rng)
    dx, lam = rng.standard_normal(x.size), rng.standard_normal(x.size)
    dth = rng.standard_normal(stepper.theta.size)
    _, lin = stepper.linearise(x, 0)
    eps = 1e-6
    fd = (stepper.step(x + eps * dx, 0) - stepper.step(x - eps * dx, 0)) / (2 * eps)
    np.testing.assert_allclose(lin.jvp(dx), fd, rtol=1e-7, atol=1e-9)
    th = stepper.theta.copy()
    stepper.theta = th + eps * dth
    fp = stepper.step(x, 0)
    stepper.theta = th - eps * dth
    fm = stepper.step(x, 0)
    stepper.theta = th
    np.testing.assert_allclose(lin.jvp_theta(dth), (fp - fm) / (2 * eps), rtol=1e-7, atol=1e-9)
    assert lam @ lin.jvp(dx) == pytest.approx(lin.vjp(lam) @ dx, rel=1e-12)
    assert lam @ lin.jvp_theta(dth) == pytest.approx(lin.vjp_theta(lam) @ dth, rel=1e-12)


# --- objectives' gradients -----------------------------------------------------------------------

def _window(stepper, rng, n=16, every=2):
    x0 = _attractor_state(stepper, rng)
    traj = l96.truth_trajectory(stepper, x0, n)
    obs = l96.sparse_observations(traj, every=every, site_stride=2, sigma=0.1, rng=rng)
    return traj, obs


def _fd_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x); e[i] = eps
        g[i] = (f(x + e) - f(x - e)) / (2 * eps)
    return g


def test_rollout_loss_gradient(stepper, rng):
    traj, obs = _window(stepper, rng)
    ys = traj + 0.05 * rng.standard_normal(traj.shape)
    starts, _ = objectives.rollout_starts(obs, 4)
    th = THETA_TRUE + 0.05 * rng.standard_normal(4)
    ynorm = objectives.observation_norm(obs)
    _, g = objectives.rollout_loss(stepper, th, obs, ys, starts, 4, ynorm=ynorm)
    fd = _fd_grad(lambda t: objectives.rollout_loss(stepper, t, obs, ys, starts, 4, ynorm=ynorm, grad=False)[0], th)
    np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-10)


def test_one_step_loss_gradient(stepper, rng):
    traj, _ = _window(stepper, rng)
    v = traj + 0.01 * rng.standard_normal(traj.shape)
    th = THETA_TRUE + 0.05 * rng.standard_normal(4)
    _, g = objectives.one_step_loss(stepper, th, v)
    fd = _fd_grad(lambda t: objectives.one_step_loss(stepper, t, v, grad=False)[0], th)
    np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-10)


def test_joint_gradient(stepper, rng):
    traj, obs = _window(stepper, rng, n=6)
    jp = objectives.JointProblem(stepper, obs, sigma_c=0.5)
    v = traj + 0.01 * rng.standard_normal(traj.shape)
    th = THETA_TRUE.copy()
    _, (gv, gth) = objectives.joint_value_grad(jp, v, th)
    f_v = lambda x: objectives.joint_value_grad(jp, x.reshape(v.shape), th, grad=False)[0]
    np.testing.assert_allclose(gv.ravel(), _fd_grad(f_v, v.ravel()), rtol=1e-5, atol=1e-9)
    f_t = lambda t: objectives.joint_value_grad(jp, v, t, grad=False)[0]
    np.testing.assert_allclose(gth, _fd_grad(f_t, th), rtol=1e-5, atol=1e-9)


# --- LSR against dense solves --------------------------------------------------------------------

class LinearStepper:
    """``Φ(v) = A v`` (θ unused) with a diagonal mass matrix, for exact quadratic problems."""

    class Space:
        def __init__(self, m):
            self.m, self.size = m, m.size

        def mass(self, x):
            return self.m * x

        def riesz(self, g):
            return g / self.m

        def mass_diag(self):
            return self.m.copy()

    class Lin:
        def __init__(self, A):
            self.A = A

        def jvp(self, dx):
            return self.A @ dx

        def vjp(self, lam):
            return self.A.T @ lam

        def jvp_theta(self, dth):
            return np.zeros(self.A.shape[0])

        def vjp_theta(self, lam):
            return np.zeros(1)

    def __init__(self, A, m, h):
        self.A, self.h, self.theta = A, h, np.zeros(1)
        self.space = self.Space(m)

    def step(self, v, j):
        return self.A @ v

    def linearise(self, v, j):
        return self.A @ v, self.Lin(self.A)

    def linear_diag(self):
        return np.diag(self.A).copy()


def _dense_window_solution(st, n, G, ref, chat, Wc, K=None):
    """The exact minimiser of Σ ½‖v_j − ref_j‖²_{G_j} + Σ ½ W_c‖c_j − ĉ_j‖²_M s.t. v_{j+1} = A v_j + h c_j,
    eliminating c_j = (v_{j+1} − A v_j)/h."""
    N, A, h, M = st.space.size, st.A, st.h, np.diag(st.space.m)
    K = Wc * M if K is None else K
    nv = (n + 1) * N
    H = np.zeros((nv, nv)); b = np.zeros(nv)
    for j in range(n + 1):
        s = slice(j * N, (j + 1) * N)
        H[s, s] += np.diag(G[j]); b[s] += G[j] * ref[j]
    for j in range(n):
        # c_j − ĉ_j = C_j v − ĉ_j, C_j = [−A/h, I/h] on (v_j, v_{j+1})
        C = np.zeros((N, nv))
        C[:, j * N:(j + 1) * N] = -A / h
        C[:, (j + 1) * N:(j + 2) * N] = np.eye(N) / h
        H += C.T @ K @ C; b += C.T @ K @ chat[j]
    v = np.linalg.solve(H, b).reshape(n + 1, N)
    c = np.array([(v[j + 1] - A @ v[j]) / h for j in range(n)])
    return v, c


@pytest.mark.parametrize("block,order", [(1, "rb"), (2, "rb"), (4, "rbr")])
def test_lsr_sweeps_converge_to_dense_minimiser(rng, block, order):
    """Repeated sweeps with fixed anchors and persistent multipliers reach the exact minimiser."""
    N, n, h = 5, 8, 0.1
    A = np.eye(N) + h * (0.3 * rng.standard_normal((N, N)) - 0.5 * np.eye(N))
    st = LinearStepper(A, 0.5 + rng.random(N), h)
    G = [0.1 + rng.random(N) for _ in range(n + 1)]
    ref, chat = rng.standard_normal((n + 1, N)), rng.standard_normal((n, N))
    Wc = 0.7
    v_ex, c_ex = _dense_window_solution(st, n, G, ref, chat, Wc)
    v, c = np.zeros((n + 1, N)), np.zeros((n, N))
    lam = None
    for _ in range(500):   # block Gauss–Seidel: slow on the smooth error components for short blocks
        lam = lsr.field_bgs_sweep(st, v, c, ref=ref, chat=chat, G=G, Wc=Wc, block=block, lam=lam, order=order)
    np.testing.assert_allclose(v, v_ex, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(c, c_ex, rtol=1e-6, atol=1e-8)


def test_lsr_field_converges_to_the_projection_of_the_start(rng):
    """NOTE_LSR_FILTER.md Lemma 1: sweeps centred on the current iterate converge to the
    single projection of (v_b, 0) onto the dynamics in the prior's metric (here the Wiener prior)."""
    from dimswe.inversion.core.lsr import ProjectionOptions, lsr_field, wiener_prior
    N, n, h = 3, 8, 0.1
    A = np.diag([0.9, 1.0, 1.1])
    st = LinearStepper(A, np.ones(N), h)
    vb = rng.standard_normal((n + 1, N))
    obs = l96.SiteObservations(n, 1.0, N, [np.array([0])] * (n + 1), [vb[j, :1] for j in range(n + 1)])
    sig_obs, sig_bg, sig_c = np.full(N, 0.1), np.full(N, 0.5), np.full(N, 2.0)
    prior = wiener_prior(st, obs, sigma_obs=sig_obs, sigma_bg=sig_bg, sigma_c=sig_c)
    v, c = vb.copy(), np.zeros((n, N))
    lsr_field(st, obs, v, c, ProjectionOptions(sweeps=600, block=2, tol=1e-14), prior=prior)   # exact solves: the limit depends on the CG tolerance
    v_ex, c_ex = _dense_window_solution(st, n, prior.G, vb, np.zeros((n, N)), prior.Wc[0])
    np.testing.assert_allclose(v, v_ex, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(c, c_ex, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("block", [1, 4])
def test_lsr_field_sweep_is_red_then_black_projection(rng, block):
    """Nonlinear dynamics (LSR paper Alg. 4.2): each colour is the projection of the states and fields
    it starts from onto the block dynamics linearised there, so black sees red's update of the shared points."""
    from dimswe.inversion.core.lsr import block_colours, lsr_field, scalar_prior
    N, n = 8, 16
    st = l96.L96Stepper(N=N, h=0.05)
    traj = l96.truth_trajectory(st, _attractor_state(st, rng), n)
    obs = l96.sparse_observations(traj, every=block, site_stride=2, sigma=0.1, rng=rng)
    v = traj + 0.5 * rng.standard_normal(traj.shape)
    c = 0.1 * rng.standard_normal((n, N))
    opts = ProjectionOptions(w=3.0, ws=10.0, sweeps=1, block=block, tol=1e-14)
    prior = scalar_prior(st, obs, opts)
    v_ex, c_ex = v.copy(), c.copy()
    for colour in block_colours(n, block):
        rows = [j for b in colour for j in range(b * block, (b + 1) * block)]
        # the colour's constraints p_{j+1} − A_j p_j − h q_j = d_j on (p, q)
        C, d = np.zeros((len(rows), N, (2 * n + 1) * N)), np.zeros((len(rows), N))
        for i, j in enumerate(rows):
            phi, lin = st.linearise(v_ex[j], j)
            C[i][:, j * N:(j + 1) * N] = -np.array([lin.jvp(e) for e in np.eye(N)]).T
            C[i][:, (j + 1) * N:(j + 2) * N] = np.eye(N)
            C[i][:, (n + 1 + j) * N:(n + 2 + j) * N] = -st.h * np.eye(N)
            d[i] = phi + st.h * c_ex[j] - v_ex[j + 1]
        C = C.reshape(-1, C.shape[-1])
        CW = C / np.concatenate([np.ravel(prior.G), np.full(n * N, prior.Wc)])
        z = CW.T @ np.linalg.solve(CW @ C.T, d.ravel())
        v_ex += z[:(n + 1) * N].reshape(n + 1, N)
        c_ex += z[(n + 1) * N:].reshape(n, N)
    lsr_field(st, obs, v, c, opts)
    np.testing.assert_allclose(v, v_ex, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(c, c_ex, rtol=1e-9, atol=1e-9)


def test_window_projection_is_the_dense_projection(rng):
    """The whole-window reference gives the projection of the start in one Gauss–Newton step (linear)."""
    from dimswe.inversion.core.lsr import window_projection, wiener_prior
    N, n, h = 3, 8, 0.1
    st = LinearStepper(np.diag([0.9, 1.0, 1.1]), 0.5 + rng.random(N), h)
    vb = rng.standard_normal((n + 1, N))
    obs = l96.SiteObservations(n, 1.0, N, [np.array([0])] * (n + 1), [vb[j, :1] for j in range(n + 1)])
    prior = wiener_prior(st, obs, sigma_obs=np.full(N, 0.1), sigma_bg=np.full(N, 0.5), sigma_c=np.full(N, 2.0))
    v, c = vb.copy(), np.zeros((n, N))
    window_projection(st, v, c, prior, iterations=1, tol=1e-14)
    v_ex, c_ex = _dense_window_solution(st, n, prior.G, vb, np.zeros((n, N)), prior.Wc[0])
    np.testing.assert_allclose(v, v_ex, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(c, c_ex, rtol=1e-8, atol=1e-10)


def test_rate_weighted_prior_keeps_the_projection_limit(rng):
    """The λ-narrowing field precision W_c(M + κ(hΛ)ᵀM(hΛ)) is local in time, so the sweeps still
    converge to the dense projection with that metric."""
    from dimswe.inversion.core.lsr import (DiagonalRate, ProjectionOptions, lsr_field, rate_weighted_field,
                                           wiener_prior)
    N, n, h = 3, 8, 0.1
    A = np.diag([0.5, 0.95, 1.1])
    st = LinearStepper(A, 0.5 + rng.random(N), h)
    vb = rng.standard_normal((n + 1, N))
    obs = l96.SiteObservations(n, 1.0, N, [np.array([0])] * (n + 1), [vb[j, :1] for j in range(n + 1)])
    base = wiener_prior(st, obs, sigma_obs=np.full(N, 0.1), sigma_bg=np.full(N, 0.5), sigma_c=np.full(N, 2.0))
    rate = DiagonalRate(st)
    prior = rate_weighted_field(base, st.space, rate, kappa=5.0)
    v, c = vb.copy(), np.zeros((n, N))
    lsr_field(st, obs, v, c, ProjectionOptions(sweeps=600, block=2, tol=1e-14), prior=prior)
    M = np.diag(st.space.m)
    K = base.Wc[0] * (M + 5.0 * np.diag(rate.z) @ M @ np.diag(rate.z))
    v_ex, c_ex = _dense_window_solution(st, n, base.G, vb, np.zeros((n, N)), None, K=K)
    np.testing.assert_allclose(c, c_ex, rtol=1e-6, atol=1e-8)
    # and the stable mode's field shrinks relative to the unweighted prior
    v0, c0 = vb.copy(), np.zeros((n, N))
    lsr_field(st, obs, v0, c0, ProjectionOptions(sweeps=600, block=2, tol=1e-14), prior=base)
    assert np.linalg.norm(c[:, 0]) < np.linalg.norm(c0[:, 0])


def test_wiener_prior_masks_components_without_field(rng):
    from dimswe.inversion.core.lsr import ProjectionOptions, lsr_field, wiener_prior
    st = l96.L96Stepper(N=8, h=0.02)
    x0 = _attractor_state(st, rng)
    traj = l96.truth_trajectory(st, x0, 8)
    obs = l96.sparse_observations(traj, every=2, site_stride=2, sigma=0.1, rng=rng)
    sig_c = np.where(np.arange(8) < 4, 1.0, 0.0)
    prior = wiener_prior(st, obs, sigma_obs=np.full(8, 0.1), sigma_bg=np.full(8, 1.0), sigma_c=sig_c)
    v, c = traj + 0.1 * rng.standard_normal(traj.shape), np.zeros((8, 8))
    lsr_field(st, obs, v, c, ProjectionOptions(sweeps=2, block=2), prior=prior)
    assert np.all(c[:, 4:] == 0.0) and np.any(c[:, :4] != 0.0)


# --- EM0 on L96 ------------------------------------------------------------------------------------

def test_field_fit_loss_gradient(stepper, rng):
    traj, _ = _window(stepper, rng)
    psi = l96.L96Stepper(N=12, h=0.02)
    c = 0.1 * rng.standard_normal((traj.shape[0] - 1, traj.shape[1]))
    T = objectives.field_targets(psi, traj, c)
    th = THETA_TRUE + 0.05 * rng.standard_normal(4)
    _, g = objectives.field_fit_loss(stepper, th, traj, T)
    fd = _fd_grad(lambda t: objectives.field_fit_loss(stepper, t, traj, T, grad=False)[0], th)
    np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-10)


def test_em0_field_inversion_then_fit_recovers_closure(rng):
    """Field inversion with Ψ alone (no closure) shrinks the defect and the state error; the
    closure fitted to the field is close to the true one on the attractor's range."""
    truth = l96.L96Stepper(N=20, h=0.02, theta=THETA_TRUE)
    psi = l96.L96Stepper(N=20, h=0.02, degree=0)            # Ψ: no closure (θ = 0 has no effect)
    model = l96.L96Stepper(N=20, h=0.02)
    x0 = _attractor_state(truth, rng)
    n = 64
    traj = l96.truth_trajectory(truth, x0, n)
    obs = l96.sparse_observations(traj, every=2, site_stride=1, sigma=0.01, rng=rng)
    bg = remapped_background(psi, obs, obs.remap(np.full(20, 2.0), 0))
    res = em0(psi, model, obs, bg, np.zeros(4), estep_opts=ProjectionOptions(sweeps=6, block=2, w=3.0),
              mstep_opts=MStepOptions(maxit=200))
    assert res.defects[-1] < 0.2 * res.defects[0]
    assert np.linalg.norm(res.v - traj) < np.linalg.norm(bg - traj)
    xs = np.linspace(traj.min(), traj.max(), 50)
    N_true = sum(t * xs**p for p, t in enumerate(THETA_TRUE))
    N_fit = sum(t * xs**p for p, t in enumerate(res.theta))
    assert np.linalg.norm(N_fit - N_true) < 0.5 * np.linalg.norm(N_true)


def test_lbfgs_minimises_rosenbrock():
    f = lambda x: (100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2,
                   np.array([-400 * x[0] * (x[1] - x[0]**2) - 2 * (1 - x[0]), 200 * (x[1] - x[0]**2)]))
    res = lbfgs(f, np.array([-1.2, 1.0]), maxit=500, gtol=1e-10)
    np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-5)


@pytest.mark.parametrize("x0, length", [([3e-3, 4e-3], 5e-6), ([3.0, 4.0], 5e-3), ([0.0, 0.0], 1e-3)])
def test_lbfgs_first_step_length(x0, length):
    """The first trial step is ``1e-3 ‖x₀‖`` long, as in Julia's ``lbfgs!``, and ``1e-3`` from zero."""
    x0, trials = np.array(x0), []

    def f(x):
        trials.append(x.copy())
        return 0.5 * np.sum((x - 10.0)**2), x - 10.0

    lbfgs(f, x0, maxit=1)
    np.testing.assert_allclose(np.linalg.norm(trials[1] - x0), length, rtol=1e-9)
