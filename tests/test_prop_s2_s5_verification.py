"""Comprehensive numerical verification tests for Proposition S2 (Fixed-d_key Rank Obstruction)
and Proposition S5 (Anagenetic Semi-Markov Viral Birth-Death-Sampling Congruence Curve).

Covers:
1. Prop S2: exact 4*K_par-step EventSequence feasibility, causal key/bias constancy on a real
   ConditionalShapeLM, exact 2^{K_par}-state enumeration of every proof inequality (KL duality,
   oddness cancellation, entropy Taylor bound, exact 2nd/4th moments, Cauchy-Schwarz, Hoeffding,
   final lower bound vs true optimal bilinear softmax KL), LP strong duality via scipy.linprog,
   and Cover's hyperplane sign-counting bound.
2. Prop S5: parameter-curve algebra, barrier telescoping identity, 2D characteristic/Volterra
   solver for V_s(t, a) and D_{e,s}(t, a) handling k_w < 1 without singularity via Stieltjes
   change of variable, parity with Markovian 2-state DOP853 ODE and Stadler BD at k_w = 1,
   exact congruence scaling V' = c V, D' = c D, p_unc' = c p_unc to < 1e-10 for k_w in {0.5, 1, 2},
   and Monte Carlo stochastic-process bridge for both V_s(0, 0) and n=2 tree density D_{e,s}.
"""

from __future__ import annotations

import heapq
import math
from itertools import product

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import linprog

from timetreelm.conditional import ConditionalShapeLM, ConditionalShapeLMConfig
from timetreelm.events import EventSequence, matrix_size, replay_open_lineages
from timetreelm.phylodynamics import bd_prob_reach_n, bd_unlabeled_timetree_log_density
from timetreelm.tokenizer import collate_events


# ======================================================================
# Proposition S2 helpers: exact 4*K_par-step construction & optimization
# ======================================================================


def build_prop_s2_sequence(k_par: int, z: tuple[int, ...] | np.ndarray, a_final: int | None = None) -> EventSequence:
    """Build the exact isochronous EventSequence from Proposition S2 for a given z in {0, 1}^{K_par}."""
    n_tips = 4 * k_par + 2
    r0 = 2 * k_par - 1
    j0 = k_par - 1
    targets_s = [k_par - 1 + u for u in range(1, k_par + 1)]
    if a_final is None:
        a_final = targets_s[0]

    parents: list[int] = []
    # Ranks 1..r0: deterministic complete-binary prefix a_t = floor((t - 1) / 2)
    for t in range(1, r0 + 1):
        parents.append((t - 1) // 2)

    # Ranks r0 + u (u = 1..K_par): deterministically choose a_{r0+u} = j_u, creating c_u = r0 + u
    for u in range(1, k_par + 1):
        parents.append(targets_s[u - 1])

    # Ranks r0 + K_par + u (u = 1..K_par): if z_u = 1 branch c_u; if z_u = 0 branch newest open reservoir node
    # Reservoir starts with j0 having D_{r0, j0} = 1 open slot.
    reservoir_open: list[tuple[int, int]] = [(j0, 1)]  # (node_rank, remaining_slots)
    for u in range(1, k_par + 1):
        rank_t = r0 + k_par + u
        c_u = r0 + u
        if int(z[u - 1]) == 1:
            parents.append(c_u)
        else:
            node_r, rem = reservoir_open.pop()
            parents.append(node_r)
            if rem > 1:
                reservoir_open.append((node_r, rem - 1))
            # New node rank_t is inside the reservoir subtree with 2 open slots
            reservoir_open.append((rank_t, 2))

    # Step i = 4 * K_par = m - 1: choose a_final in S
    assert len(parents) == 4 * k_par - 1
    parents.append(a_final)
    return EventSequence.from_isochronous_parents(parents, n_tips=n_tips)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    ex = np.exp(shifted)
    return ex / np.sum(ex)


def _kl_div(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(p * (np.log(p) - np.log(q))))


def _shannon_entropy(p: np.ndarray) -> float:
    return float(-np.sum(p * np.log(p)))


def solve_optimal_bilinear_softmax(
    p_star: np.ndarray,
    k_act: np.ndarray,
    b: np.ndarray,
    *,
    tol: float = 1e-13,
    max_iter: int = 80,
) -> tuple[np.ndarray, float]:
    """Minimize KL(p* || softmax(b + K_act q)) over q in R^{d_key} via damped Newton's method."""
    d_key = k_act.shape[1]
    q_vec = np.zeros(d_key, dtype=np.float64)

    def obj(qv: np.ndarray) -> float:
        logits = b + k_act @ qv
        m = float(np.max(logits))
        lse = m + math.log(float(np.sum(np.exp(logits - m))))
        return float(np.sum(p_star * np.log(p_star)) - np.dot(p_star, logits) + lse)

    cur_val = obj(q_vec)
    for _ in range(max_iter):
        q_bar = _softmax(b + k_act @ q_vec)
        grad = k_act.T @ (q_bar - p_star)
        if float(np.linalg.norm(grad, ord=np.inf)) < tol:
            break
        # Hessian H = K^T (diag(q_bar) - q_bar q_bar^T) K
        kq = k_act * q_bar[:, None]
        k_mean = k_act.T @ q_bar
        hess = k_act.T @ kq - np.outer(k_mean, k_mean)
        hess = hess + 1e-12 * np.eye(d_key)
        step = -np.linalg.solve(hess, grad)

        # Backtracking line search
        t = 1.0
        while t > 1e-10:
            cand = q_vec + t * step
            cand_val = obj(cand)
            if cand_val <= cur_val + 1e-4 * t * float(np.dot(grad, step)):
                q_vec = cand
                cur_val = cand_val
                break
            t *= 0.5
        else:
            break

    q_bar_opt = _softmax(b + k_act @ q_vec)
    return q_bar_opt, _kl_div(p_star, q_bar_opt)


# ======================================================================
# Proposition S2 tests
# ======================================================================


@pytest.mark.parametrize("k_par", [4, 6, 8])
def test_prop_s2_event_sequence_construction_and_causal_invariance(k_par: int) -> None:
    """Verify exact EventSequence feasibility for all 2^{K_par} realizations of z and causal key constancy."""
    r0 = 2 * k_par - 1
    j0 = k_par - 1
    targets_s = [k_par - 1 + u for u in range(1, k_par + 1)]
    children_c = [r0 + u for u in range(1, k_par + 1)]
    step_i = 4 * k_par

    ref_prefix: tuple[int, ...] | None = None
    sample_seqs: list[EventSequence] = []

    for idx, z in enumerate(product((0, 1), repeat=k_par)):
        seq = build_prop_s2_sequence(k_par, z)
        assert seq.m == 4 * k_par + 1
        assert seq.length == step_i

        # Identical prefix s_{<= r0} across all 2^{K_par} realizations
        pref = seq.parents[:r0]
        if ref_prefix is None:
            ref_prefix = pref
        else:
            assert pref == ref_prefix

        d_rows, n_open, _ = replay_open_lineages(seq)
        # After step r0: N_{r0} = 2*K_par + 1, D_{r0, j0} = 1, D_{r0, j_u} = 2
        assert int(n_open[r0]) == 2 * k_par + 1
        assert int(d_rows[r0, j0]) == 1
        for ju in targets_s:
            assert int(d_rows[r0, ju]) == 2

        # After step r0 + K_par: D_{r0+K_par, j_u} = 1, D_{r0+K_par, c_u} = 2
        for ju, cu in zip(targets_s, children_c, strict=True):
            assert int(d_rows[r0 + k_par, ju]) == 1
            assert int(d_rows[r0 + k_par, cu]) == 2

        # Before step i = 4*K_par (row index i - 1): D_{i-1, j_u} = 1 for all u
        for ju in targets_s:
            assert int(d_rows[step_i - 1, ju]) == 1

        if idx < 16:
            sample_seqs.append(seq)

    # Verify causal key constancy, bias constancy, and Part (1) rank <= d_key on a real ConditionalShapeLM
    if k_par == 6:
        torch.manual_seed(7)
        d_key = 2
        cfg = ConditionalShapeLMConfig(
            theta_dim=1,
            isochronous=True,
            d_model=16,
            d_cond=8,
            num_heads=2,
            num_layers=2,
            d_key=d_key,
        )
        model = ConditionalShapeLM(cfg).double().eval()
        with torch.no_grad():
            model.pointer_head.q_proj.weight.normal_(0.0, 0.3)
            model.pointer_head.rel_out.weight.normal_(0.0, 0.3)
            model.pointer_head.rel_out.bias.fill_(0.2)

            batch = collate_events(sample_seqs, dtype=torch.float64)
            theta = torch.full((len(sample_seqs), 1), 0.5, dtype=torch.float64)
            log_n = torch.log(batch.n_tips.to(torch.float64))
            cond = model.cond_encoder(theta, log_n)
            h = model.input_proj(batch.tokens)
            for block in model.blocks:
                h = block(h, cond)
            hidden = model.final_norm(h)
            keys = model.pointer_head.k_proj(hidden)  # (B, L, d_key)
            rel_bias = model.pointer_head._relative_bias_full(
                batch.open_before, batch.m_sizes, cond
            )

            # Keys k_{j_u} and relative bias b_u at step i are strictly constant across all z!
            keys_s = keys[:, targets_s, :]
            assert float((keys_s - keys_s[:1]).abs().max().item()) < 1e-13
            b_s = rel_bias[:, step_i - 1, targets_s]
            assert float((b_s - b_s[:1]).abs().max().item()) < 1e-13

            # Part (1): bilinear residual matrix has rank <= d_key
            steps = torch.arange(1, batch.max_len + 1, dtype=torch.float64)
            step_frac = steps.unsqueeze(0) / batch.m_sizes.to(torch.float64).unsqueeze(1)
            n_open_frac = batch.n_open_before / batch.n_tips.to(torch.float64).unsqueeze(1)
            log_n_seq = log_n.unsqueeze(1).expand(-1, batch.max_len)
            cond_seq = cond.unsqueeze(1).expand(-1, batch.max_len, -1)
            q_in = torch.cat(
                [hidden, cond_seq, step_frac.unsqueeze(-1), n_open_frac.unsqueeze(-1), log_n_seq.unsqueeze(-1)],
                dim=-1,
            )
            q_mat = model.pointer_head.q_proj(q_in)
            bilinear = torch.matmul(q_mat, keys.transpose(-2, -1)) * model.pointer_head.scale
            sv = torch.linalg.svdvals(bilinear[0]).numpy()
            assert int(np.sum(sv > 1e-12)) <= d_key


@pytest.mark.parametrize(
    "k_par,d_key",
    [(4, 1), (4, 2), (6, 1), (6, 2), (6, 3), (8, 1), (8, 2), (8, 3)],
)
@pytest.mark.parametrize("beta", [0.5, 2.0, 4.0])
def test_prop_s2_step_by_step_inequalities_exact_enumeration(
    k_par: int, d_key: int, beta: float
) -> None:
    """Audit every inequality in Prop S2's proof by exact enumeration over all 2^{K_par} states."""
    rng = np.random.default_rng(1000 * k_par + 100 * d_key + int(10 * beta))
    k_act = rng.normal(0.0, 1.0, size=(k_par, d_key))
    b_vec = rng.normal(0.0, 1.2, size=(k_par,))

    # Build V_0, Pi_0, W = col(Pi_0 K_act), and orthogonal projection P_{W^perp} inside V_0
    ones = np.ones((k_par, 1), dtype=np.float64)
    pi0 = np.eye(k_par) - (ones @ ones.T) / float(k_par)
    w_span = np.hstack([ones / math.sqrt(k_par), pi0 @ k_act])
    q_basis, _ = np.linalg.qr(w_span)
    # Trim numerically zero columns if rank-deficient
    u_svd, s_svd, _ = np.linalg.svd(w_span, full_matrices=False)
    rank_w1 = int(np.sum(s_svd > 1e-12))
    q_w1 = u_svd[:, :rank_w1]
    p_w_perp = np.eye(k_par) - q_w1 @ q_w1.T
    dim_w_perp = int(round(float(np.trace(p_w_perp))))
    assert dim_w_perp >= k_par - 1 - d_key

    alpha = min(0.5, beta / 4.0) * math.exp(-beta)

    # Exact enumeration over all 2^{K_par} Rademacher vectors xi in {-1, +1}^{K_par}
    xi_all = np.array(list(product((-1.0, 1.0), repeat=k_par)), dtype=np.float64)
    z_all = 0.5 * (xi_all + 1.0)
    n_states = len(xi_all)

    y_vals = np.empty(n_states, dtype=np.float64)
    m_vals = np.empty(n_states, dtype=np.float64)
    delta_b_dots = np.empty(n_states, dtype=np.float64)
    opt_kls = np.empty(n_states, dtype=np.float64)

    for idx in range(n_states):
        xi = xi_all[idx]
        z = z_all[idx]
        p_star = _softmax(beta * z)
        proj = p_w_perp @ xi
        y_val = float(np.linalg.norm(proj))
        m_val = max(1.0, float(np.max(np.abs(proj))))
        delta = -(alpha / (k_par * m_val)) * proj
        w_vec = p_star + delta

        # Feasibility: w in Delta_K and |delta_u| <= 0.5 * p*_u
        assert abs(float(np.sum(w_vec)) - 1.0) < 1e-14
        assert np.all(np.abs(delta) <= 0.5 * p_star + 1e-15)
        assert np.all(w_vec > 0.0)

        # True optimal bilinear softmax KL
        q_bar_opt, kl_opt = solve_optimal_bilinear_softmax(p_star, k_act, b_vec)
        opt_kls[idx] = kl_opt

        # 1. Exact KL duality identity (eq:iproj_dual) for both optimal and random q
        kl_w_opt = _kl_div(w_vec, q_bar_opt)
        h_diff = _shannon_entropy(w_vec) - _shannon_entropy(p_star)
        dot_b = float(np.dot(delta, b_vec))
        assert abs(kl_opt - (kl_w_opt + h_diff + dot_b)) < 1e-11

        q_rand = _softmax(b_vec + k_act @ rng.normal(size=d_key))
        assert abs(_kl_div(p_star, q_rand) - (_kl_div(w_vec, q_rand) + h_diff + dot_b)) < 1e-11

        # 2. Entropy Taylor bound (eq:entropy_taylor) and chained lower bound
        taylor_rhs = -0.5 * beta * float(np.dot(xi, delta)) - float(np.sum((delta * delta) / p_star))
        chained_rhs = (alpha * beta / (4.0 * k_par)) * (y_val * y_val / m_val)
        assert h_diff >= taylor_rhs - 1e-13
        assert taylor_rhs >= chained_rhs - 1e-13

        y_vals[idx] = y_val
        m_vals[idx] = m_val
        delta_b_dots[idx] = dot_b

    # 3. Oddness cancellation: E[<delta, b>] == 0
    assert abs(float(np.mean(delta_b_dots))) < 1e-12

    # 4. Exact 2nd and 4th moments of Y = ||P_{W^perp} xi||_2
    ey2 = float(np.mean(y_vals**2))
    ey4 = float(np.mean(y_vals**4))
    ey = float(np.mean(y_vals))
    expected_ey4 = dim_w_perp**2 + 2 * dim_w_perp - 2.0 * float(np.sum(np.diag(p_w_perp) ** 2))
    assert abs(ey2 - dim_w_perp) < 1e-12
    assert abs(ey4 - expected_ey4) < 1e-12
    assert ey4 <= 3.0 * (dim_w_perp**2) + 1e-12
    assert ey * ey >= (ey2**3) / ey4 - 1e-12
    assert ey * ey >= (dim_w_perp / 3.0) - 1e-12

    # 5. Cauchy-Schwarz and Hoeffding maximal inequality
    em = float(np.mean(m_vals))
    ey2_over_m = float(np.mean((y_vals**2) / m_vals))
    hoeffding_rhs = 1.0 + math.sqrt(2.0 * math.log(2.0 * k_par))
    assert ey2_over_m >= (ey * ey) / em - 1e-12
    assert em <= hoeffding_rhs + 1e-12

    # 6. Final Eq. (eq:rank_kl_lower) vs TRUE optimal bilinear softmax KL
    kl_lower = (
        (beta * min(1.0, beta / 2.0) * math.exp(-beta))
        / (24.0 * hoeffding_rhs)
        * ((k_par - 1 - d_key) / float(k_par))
    )
    assert kl_lower > 0.0
    assert float(np.mean(opt_kls)) >= kl_lower


def test_prop_s2_sharp_threshold_when_dkey_reaches_kpar_minus_1() -> None:
    """Verify the bottleneck vanishes completely once d_key = K_par - 1."""
    k_par = 6
    d_key = k_par - 1
    rng = np.random.default_rng(77)
    k_act = rng.normal(size=(k_par, d_key))
    b_vec = rng.normal(size=(k_par,))
    max_kl = 0.0
    for z in product((0, 1), repeat=k_par):
        p_star = _softmax(4.0 * np.asarray(z, dtype=np.float64))
        _, kl = solve_optimal_bilinear_softmax(p_star, k_act, b_vec)
        max_kl = max(max_kl, kl)
    assert max_kl < 1e-11


@pytest.mark.parametrize("k_par,d_key", [(6, 1), (6, 2), (8, 1)])
def test_prop_s2_lp_strong_duality_and_cover_bound(k_par: int, d_key: int) -> None:
    """Verify LP strong duality, Hamming lower bound, Cover's theorem, and kappa(beta) bound."""
    rng = np.random.default_rng(500 + 10 * k_par + d_key)
    k_act = rng.normal(size=(k_par, d_key))
    ones = np.ones((k_par, 1), dtype=np.float64)
    w_plus_1 = np.hstack([ones, k_act])
    u_svd, s_svd, _ = np.linalg.svd(w_plus_1, full_matrices=False)
    dim_w1 = int(np.sum(s_svd > 1e-12))
    B_mat = u_svd[:, :dim_w1]  # Orthonormal basis for W + span(1)

    # Exact realizable sign-vector enumeration for dim(W + span(1)) == 2 (d_key == 1)
    realized_signs: np.ndarray | None = None
    if dim_w1 == 2:
        # On the unit circle v(theta) = cos(theta) b0 + sin(theta) b1, coordinate u changes sign
        # at theta_u = atan2(-b0_u, b1_u) mod pi. Evaluate midpoints over [0, 2*pi).
        b0, b1 = B_mat[:, 0], B_mat[:, 1]
        angles_base = np.mod(np.arctan2(-b0, b1), math.pi)
        all_angles = np.sort(np.concatenate([angles_base, angles_base + math.pi]))
        mids = 0.5 * (all_angles + np.roll(all_angles, -1))
        mids[-1] = 0.5 * (all_angles[-1] + all_angles[0] + 2.0 * math.pi)
        sign_set: set[tuple[int, ...]] = set()
        for th in mids:
            v = math.cos(th) * b0 + math.sin(th) * b1
            sign_set.add(tuple(1 if x >= 0.0 else -1 for x in v))
        realized_signs = np.array(sorted(sign_set), dtype=np.float64)

        # Cover's hyperplane sign-counting bound: N_sgn <= 2 * sum_{j=0}^{d_key} C(K - 1, j)
        cover_bound = 2 * sum(math.comb(k_par - 1, j) for j in range(d_key + 1))
        assert len(realized_signs) <= cover_bound

    xi_all = np.array(list(product((-1.0, 1.0), repeat=k_par)), dtype=np.float64)
    primal_vals = np.empty(len(xi_all), dtype=np.float64)

    # Dual LP constraint matrix is constant across xi:
    # vars = [c (dim_w1), t (k_par)]; min sum t_u s.t. (B c)_u - t_u <= xi_u and -(B c)_u - t_u <= -xi_u
    A_dual = np.vstack(
        [
            np.hstack([B_mat, -np.eye(k_par)]),
            np.hstack([-B_mat, -np.eye(k_par)]),
        ]
    )
    c_dual = np.concatenate([np.zeros(dim_w1), np.ones(k_par)])
    bounds_dual = [(None, None)] * dim_w1 + [(0.0, None)] * k_par

    for idx, xi in enumerate(xi_all):
        # Primal LP: max <u, xi> s.t. B^T u = 0, -1 <= u <= 1
        res_p = linprog(
            c=-xi,
            A_eq=B_mat.T,
            b_eq=np.zeros(dim_w1),
            bounds=(-1.0, 1.0),
            method="highs",
        )
        assert res_p.success
        p_val = float(-res_p.fun)
        primal_vals[idx] = p_val

        # Dual LP: min ||xi - B c||_1
        b_dual = np.concatenate([xi, -xi])
        res_d = linprog(
            c=c_dual,
            A_ub=A_dual,
            b_ub=b_dual,
            bounds=bounds_dual,
            method="highs",
        )
        assert res_d.success
        d_val = float(res_d.fun)
        assert abs(p_val - d_val) < 1e-9

        # ||xi - v*||_1 >= d_Ham(xi, sign(v*))
        v_opt = B_mat @ res_d.x[:dim_w1]
        sgn_v = np.where(v_opt >= 0.0, 1.0, -1.0)
        d_ham_opt = float(np.sum(xi != sgn_v))
        assert d_val >= d_ham_opt - 1e-9

        if realized_signs is not None:
            min_d_ham = float(np.min(np.sum(realized_signs != xi[None, :], axis=1)))
            assert d_val >= min_d_ham - 1e-9

    # For K_par >= 4*(d_key + 1) (here K_par = 8, d_key = 1), verify c_0 = 0.01 and kappa(beta)
    if k_par >= 4 * (d_key + 1):
        c0 = 0.01
        assert float(np.mean(primal_vals)) >= c0 * k_par
        b_vec = rng.normal(0.0, 0.8, size=(k_par,))
        for beta in (0.5, 2.0, 4.0):
            alpha2 = min(0.5, beta * c0 / 4.0) * math.exp(-beta)
            kappa_beta = 0.5 * beta * c0 * alpha2 - math.exp(beta) * (alpha2**2)
            assert kappa_beta > 0.0
            kls = [
                solve_optimal_bilinear_softmax(_softmax(beta * 0.5 * (xi + 1.0)), k_act, b_vec)[1]
                for xi in xi_all
            ]
            assert float(np.mean(kls)) >= kappa_beta


# ======================================================================
# Proposition S5 helpers: exact congruence curve, 2D Volterra solver,
# Markovian 2-state DOP853 ODE, and semi-Markov Gillespie simulator
# ======================================================================


def prop_s5_c_max(r0: float, rho: float) -> float:
    return (2.0 * r0) / ((r0 - 1.0) + math.sqrt((r0 - 1.0) ** 2 + 4.0 * r0 * rho))


def prop_s5_congruent_params(
    r0: float, tau: float, rho: float, q0: float, c: float
) -> tuple[float, float, float, float]:
    chi = 1.0 + (1.0 / c - 1.0) * r0
    assert chi > 0.0 and c * rho <= chi + 1e-12
    return (r0 / c) / chi, tau / chi, (c * rho) / chi, q0


_GL8_X, _GL8_W = np.polynomial.legendre.leggauss(8)
_GL8_U = 0.5 * (_GL8_X + 1.0)  # in (0, 1)
_GL8_WU = 0.5 * _GL8_W


def _weibull_survival(a: np.ndarray, u: np.ndarray, q0: float, k_w: float) -> np.ndarray:
    return np.exp(-((q0 * (a + u)) ** k_w) + ((q0 * a) ** k_w))


def _step_quadrature_weights(
    a_grid: np.ndarray,
    dt: float,
    net_r: np.ndarray,  # shape (2,), lambda_s - gamma_s
    q0: float,
    k_w: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 8-point Gauss-Legendre step weights on [0, dt] for all a in a_grid.

    Handles k_w < 1 at a = 0 with ZERO singularity by integrating the Stieltjes measure
    -dS_a(u) = e^{-w} dw in the exact transformed variable w = (q0*(a+u))^{k_w} - (q0*a)^{k_w}.

    Returns arrays of shape (2, len(a_grid)):
        E_s, W_sw0, W_sw1, I_const, W_du0, W_du1.
    """
    a = a_grid[None, :]  # (1, Na)
    qa_k = (q0 * a) ** k_w
    W_tot = ((q0 * (a + dt)) ** k_w) - qa_k  # (1, Na)
    S_dt = np.exp(-W_tot)  # (1, Na)

    # E_s = exp(net_r * dt) * S_a(dt)
    E_s = np.exp(net_r[:, None] * dt) * S_dt  # (2, Na)

    # Stieltjes switch weights via w in [0, W_tot]: u(w) = (qa_k + w)^{1/k_w}/q0 - a
    # Shapes: (Q, Na)
    w_nodes = _GL8_U[:, None] * W_tot  # (8, Na)
    w_wts = _GL8_WU[:, None] * W_tot  # (8, Na)
    u_of_w = (((qa_k + w_nodes) ** (1.0 / k_w)) / q0) - a  # (8, Na)
    u_frac_w = np.clip(u_of_w / dt, 0.0, 1.0)
    exp_neg_w = np.exp(-w_nodes) * w_wts  # (8, Na)

    # Broadcast across states s in {0, 1}: (2, 8, Na)
    exp_ru_w = np.exp(net_r[:, None, None] * u_of_w[None, :, :])
    base_sw = exp_ru_w * exp_neg_w[None, :, :]
    W_sw0 = np.sum(base_sw * (1.0 - u_frac_w[None, :, :]), axis=1)  # (2, Na)
    W_sw1 = np.sum(base_sw * u_frac_w[None, :, :], axis=1)  # (2, Na)

    # Smooth du integrals: u in [0, dt]
    u_nodes = _GL8_U[:, None] * dt  # (8, 1)
    u_wts = _GL8_WU[:, None] * dt  # (8, 1)
    S_u = np.exp(-((q0 * (a + u_nodes)) ** k_w) + qa_k)  # (8, Na)
    exp_ru = np.exp(net_r[:, None, None] * u_nodes[None, :, :])  # (2, 8, 1)
    base_du = exp_ru * S_u[None, :, :] * u_wts[None, :, :]  # (2, 8, Na)

    I_const = np.sum(base_du, axis=1)  # (2, Na)
    W_du0 = np.sum(base_du * (1.0 - _GL8_U[None, :, None]), axis=1)  # (2, Na)
    W_du1 = np.sum(base_du * _GL8_U[None, :, None], axis=1)  # (2, Na)

    return E_s, W_sw0, W_sw1, I_const, W_du0, W_du1


def _interp_age_row(
    vals_2_na: np.ndarray,
    x_grid: np.ndarray,
    x_query: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate a (2, Na) array along transformed age coordinate x = a^{min(1, k_w)}."""
    out = np.empty_like(vals_2_na)
    out[0] = np.interp(x_query, x_grid, vals_2_na[0])
    out[1] = np.interp(x_query, x_grid, vals_2_na[1])
    return out


def build_time_and_age_grids(
    event_times: np.ndarray,
    k_w: float,
    *,
    n_t_min: int = 160,
    n_a: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Build time grid containing exact 0 and all event_times, plus graded age grid."""
    t_m = float(event_times[-1])
    max_dt = t_m / float(n_t_min)
    stops = [0.0] + [float(t) for t in event_times]

    t_pts = [0.0]
    node_grid_idx: list[int] = []
    for k in range(len(stops) - 1):
        t0, t1 = stops[k], stops[k + 1]
        n_sub = max(2, int(math.ceil((t1 - t0) / max_dt)))
        seg = np.linspace(t0, t1, n_sub + 1)[1:]
        t_pts.extend(seg.tolist())
        node_grid_idx.append(len(t_pts) - 1)

    t_grid = np.asarray(t_pts, dtype=np.float64)
    p = min(1.0, k_w)
    x_grid = np.linspace(0.0, t_m**p, n_a + 1, dtype=np.float64)
    a_grid = x_grid ** (1.0 / p)
    return t_grid, a_grid, x_grid, node_grid_idx


def solve_volterra_V(
    t_grid: np.ndarray,
    a_grid: np.ndarray,
    x_grid: np.ndarray,
    *,
    r0: float,
    tau: float,
    rho: float,
    q0: float,
    r_speeds: tuple[float, float],
    k_w: float,
) -> tuple[np.ndarray, list[tuple[np.ndarray, ...]]]:
    """Solve eq:semi_markov_V_int backward on (t_grid, a_grid).

    Returns:
        V: (Nt, 2, Na) array with V[k, s, j] = V_s(t_grid[k], a_grid[j]).
        step_cache: precomputed quadrature weights for each time step k, reused by D_{e,s}.
    """
    gam0 = 1.0 / tau
    r_arr = np.asarray(r_speeds, dtype=np.float64)
    lam = r0 * gam0 * r_arr
    gam = gam0 * r_arr
    psi = rho * gam
    net_r = lam - gam

    nt = len(t_grid)
    na = len(a_grid)
    p = min(1.0, k_w)
    V = np.zeros((nt, 2, na), dtype=np.float64)
    step_cache: list[tuple[np.ndarray, ...]] = [()] * (nt - 1)

    for k in range(nt - 2, -1, -1):
        dt = float(t_grid[k + 1] - t_grid[k])
        E_s, W_sw0, W_sw1, I_const, W_du0, W_du1 = _step_quadrature_weights(
            a_grid, dt, net_r, q0, k_w
        )
        x_next = (a_grid + dt) ** p
        step_cache[k] = (E_s, W_sw0, W_sw1, W_du0, W_du1, x_next)

        v_next = _interp_age_row(V[k + 1], x_grid, x_next)  # (2, Na)
        v_next_sw = V[k + 1, :, 0]  # (2,)

        # Known explicit RHS at each (s, j):
        # rhs_exp = E_s * v_next + W_sw1 * v_next_sw[1-s] + psi * I_const - lam * W_du1 * v_next^2
        rhs_exp = (
            E_s * v_next
            + W_sw1 * v_next_sw[::-1, None]
            + psi[:, None] * I_const
            - lam[:, None] * W_du1 * (v_next * v_next)
        )

        # 1. Solve coupled 2x2 nonlinear system at a = 0 (j = 0) via exact 2x2 Newton to < 1e-15
        v0 = np.maximum(v_next[:, 0].copy(), 0.0)
        a_quad0 = lam * W_du0[:, 0]
        w_sw00 = W_sw0[:, 0]
        r0_vec = rhs_exp[:, 0]
        for _ in range(30):
            f0 = v0[0] + a_quad0[0] * v0[0] * v0[0] - w_sw00[0] * v0[1] - r0_vec[0]
            f1 = v0[1] + a_quad0[1] * v0[1] * v0[1] - w_sw00[1] * v0[0] - r0_vec[1]
            if max(abs(f0), abs(f1)) < 1e-15:
                break
            j00 = 1.0 + 2.0 * a_quad0[0] * v0[0]
            j01 = -w_sw00[0]
            j10 = -w_sw00[1]
            j11 = 1.0 + 2.0 * a_quad0[1] * v0[1]
            det = j00 * j11 - j01 * j10
            dv0 = (j11 * f0 - j01 * f1) / det
            dv1 = (-j10 * f0 + j00 * f1) / det
            v0[0] -= dv0
            v0[1] -= dv1
        V[k, :, 0] = v0

        # 2. Vectorized closed-form positive root for all j >= 1
        rhs_j = rhs_exp[:, 1:] + W_sw0[:, 1:] * v0[::-1, None]
        aq = lam[:, None] * W_du0[:, 1:]
        disc = np.maximum(1.0 + 4.0 * aq * rhs_j, 0.0)
        V[k, :, 1:] = (2.0 * rhs_j) / (1.0 + np.sqrt(disc))

    return V, step_cache


def solve_volterra_D_edge(
    V: np.ndarray,
    step_cache: list[tuple[np.ndarray, ...]],
    x_grid: np.ndarray,
    k_start: int,
    k_end: int,
    D_end: np.ndarray,  # (2, Na)
    *,
    lam: np.ndarray,
) -> np.ndarray:
    """Propagate eq:semi_markov_D_int backward along an edge from grid index k_end to k_start."""
    na = len(x_grid)
    D = np.empty((k_end - k_start + 1, 2, na), dtype=np.float64)
    D[-1] = D_end

    for k in range(k_end - 1, k_start - 1, -1):
        E_s, W_sw0, W_sw1, W_du0, W_du1, x_next = step_cache[k]
        d_next = _interp_age_row(D[k + 1 - k_start], x_grid, x_next)
        v_next = _interp_age_row(V[k + 1], x_grid, x_next)
        d_next_sw = D[k + 1 - k_start, :, 0]

        rhs_exp = (
            E_s * d_next
            + W_sw1 * d_next_sw[::-1, None]
            - (2.0 * lam[:, None]) * W_du1 * v_next * d_next
        )
        diag_coef = 1.0 + (2.0 * lam[:, None]) * W_du0 * V[k]

        # 1. Exact closed-form 2x2 linear solve at a = 0 (j = 0)
        c00 = diag_coef[0, 0]
        c01 = -W_sw0[0, 0]
        c10 = -W_sw0[1, 0]
        c11 = diag_coef[1, 0]
        det = c00 * c11 - c01 * c10
        d0_0 = (c11 * rhs_exp[0, 0] - c01 * rhs_exp[1, 0]) / det
        d0_1 = (-c10 * rhs_exp[0, 0] + c00 * rhs_exp[1, 0]) / det
        D[k - k_start, 0, 0] = d0_0
        D[k - k_start, 1, 0] = d0_1

        # 2. Vectorized closed-form solve for all j >= 1
        d0_vec = np.array([d0_0, d0_1], dtype=np.float64)
        D[k - k_start, :, 1:] = (rhs_exp[:, 1:] + W_sw0[:, 1:] * d0_vec[::-1, None]) / diag_coef[:, 1:]

    return D


def volterra_unlabeled_density(
    event_times: np.ndarray,
    children: list[list[int]],
    *,
    r0: float,
    tau: float,
    rho: float,
    q0: float,
    r_speeds: tuple[float, float],
    k_w: float,
    pi0: tuple[float, float] = (0.5, 0.5),
    n_t_min: int = 160,
    n_a: int = 80,
) -> tuple[float, np.ndarray, list[np.ndarray]]:
    """Compute unconditioned unlabeled timetree density p_unc(theta, T) via 2D Volterra solver."""
    t_grid, a_grid, x_grid, node_idx = build_time_and_age_grids(
        event_times, k_w, n_t_min=n_t_min, n_a=n_a
    )
    V, step_cache = solve_volterra_V(
        t_grid, a_grid, x_grid, r0=r0, tau=tau, rho=rho, q0=q0, r_speeds=r_speeds, k_w=k_w
    )

    gam0 = 1.0 / tau
    r_arr = np.asarray(r_speeds, dtype=np.float64)
    lam = r0 * gam0 * r_arr
    psi = rho * gam0 * r_arr

    n_nodes = len(event_times)
    na = len(a_grid)
    d_node_end: list[np.ndarray] = [np.zeros((2, na), dtype=np.float64) for _ in range(n_nodes)]
    edge_arrays: list[np.ndarray] = []

    for v in range(n_nodes - 1, -1, -1):
        ch = children[v]
        if not ch:
            d_node_end[v][0, :] = psi[0]
            d_node_end[v][1, :] = psi[1]
        else:
            c1, c2 = ch[0], ch[1]
            D_e1 = solve_volterra_D_edge(
                V, step_cache, x_grid, node_idx[v], node_idx[c1], d_node_end[c1], lam=lam
            )
            D_e2 = solve_volterra_D_edge(
                V, step_cache, x_grid, node_idx[v], node_idx[c2], d_node_end[c2], lam=lam
            )
            edge_arrays.extend([D_e1, D_e2])
            d_node_end[v] = (2.0 * lam[:, None]) * D_e1[0] * D_e2[0]

    D_root = solve_volterra_D_edge(V, step_cache, x_grid, 0, node_idx[0], d_node_end[0], lam=lam)
    edge_arrays.append(D_root)
    p_unc = float(pi0[0] * D_root[0, 0, 0] + pi0[1] * D_root[0, 1, 0])
    return p_unc, V, edge_arrays


def markov_2state_ode_unlabeled_log_density(
    event_times: np.ndarray,
    children: list[list[int]],
    *,
    r0: float,
    tau: float,
    rho: float,
    q0: float,
    r_speeds: tuple[float, float],
    pi0: tuple[float, float] = (0.5, 0.5),
) -> float:
    """Exact 2-state DOP853 ODE unconditioned log-density at k_w = 1.0."""
    n_nodes = len(event_times)
    t_end = float(event_times[-1])
    u_times = t_end - np.asarray(event_times, dtype=np.float64)

    gam0 = 1.0 / tau
    r_arr = np.asarray(r_speeds, dtype=np.float64)
    lam = r0 * gam0 * r_arr
    gam = gam0 * r_arr
    psi = rho * gam
    mu = (1.0 - rho) * gam
    tot = lam + gam

    def rhs_p0(_u: float, y: np.ndarray) -> np.ndarray:
        p0, p1 = y[0], y[1]
        return np.array(
            [
                mu[0] - (tot[0] + q0) * p0 + lam[0] * p0 * p0 + q0 * p1,
                mu[1] - (tot[1] + q0) * p1 + lam[1] * p1 * p1 + q0 * p0,
            ],
            dtype=np.float64,
        )

    sol_p0 = solve_ivp(
        rhs_p0, (0.0, t_end), np.array([1.0, 1.0]), method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True
    )
    p0_fn = sol_p0.sol

    def prop(d_init: np.ndarray, u_a: float, u_b: float) -> np.ndarray:
        def rhs_d(u: float, y: np.ndarray) -> np.ndarray:
            pu = p0_fn(u)
            return np.array(
                [
                    (-(tot[0] + q0) + 2.0 * lam[0] * pu[0]) * y[0] + q0 * y[1],
                    (-(tot[1] + q0) + 2.0 * lam[1] * pu[1]) * y[1] + q0 * y[0],
                ],
                dtype=np.float64,
            )

        return solve_ivp(rhs_d, (u_a, u_b), d_init, method="DOP853", rtol=1e-13, atol=1e-15).y[:, -1]

    d_node = [np.zeros(2, dtype=np.float64) for _ in range(n_nodes)]
    for v in range(n_nodes - 1, -1, -1):
        ch = children[v]
        if not ch:
            d_node[v] = psi.copy()
        else:
            d1 = prop(d_node[ch[0]], u_times[ch[0]], u_times[v])
            d2 = prop(d_node[ch[1]], u_times[ch[1]], u_times[v])
            d_node[v] = 2.0 * lam * d1 * d2

    d_origin = prop(d_node[0], u_times[0], t_end)
    return math.log(float(pi0[0] * d_origin[0] + pi0[1] * d_origin[1]))


def _sample_weibull_rem(age: float, q0: float, k_w: float, rng: np.random.Generator) -> float:
    """Exact inverse-CDF remaining Weibull dwell time from current age a >= 0."""
    e_exp = -math.log(1.0 - float(rng.random()))
    eta = 1.0 / q0
    if abs(k_w - 1.0) < 1e-12:
        return eta * e_exp
    if abs(k_w - 2.0) < 1e-12:
        return math.sqrt(age * age + eta * eta * e_exp) - age
    return ((age**k_w) + (eta**k_w) * e_exp) ** (1.0 / k_w) - age


def simulate_semi_markov_hits_before_tm(
    *,
    s0: int,
    t_m: float,
    r0: float,
    tau: float,
    rho: float,
    q0: float,
    r_speeds: tuple[float, float],
    k_w: float,
    n_traj: int,
    rng: np.random.Generator,
) -> float:
    """Estimate V_{s0}(0, 0) = P(>=1 sample in (0, t_m]) via exact semi-Markov simulation."""
    gam0 = 1.0 / tau
    inv_bd = (1.0 / ((r0 + 1.0) * gam0 * r_speeds[0]), 1.0 / ((r0 + 1.0) * gam0 * r_speeds[1]))
    p_trans = r0 / (r0 + 1.0)
    eta = 1.0 / q0
    eta_k = eta**k_w
    inv_k = 1.0 / k_w
    heappush = heapq.heappush
    heappop = heapq.heappop
    _rand = rng.random
    _log = math.log

    hits = 0
    for _ in range(n_traj):
        # Heap items: (event_time, ev_type [0=sw, 1=bd], state, dwell_start)
        e_sw = -_log(1.0 - _rand())
        t_sw = eta * (e_sw**inv_k)
        t_bd = -_log(1.0 - _rand()) * inv_bd[s0]
        heap: list[tuple[float, int, int, float]] = []
        if t_sw < t_bd:
            if t_sw <= t_m:
                heappush(heap, (t_sw, 0, s0, 0.0))
        else:
            if t_bd <= t_m:
                heappush(heap, (t_bd, 1, s0, 0.0))

        while heap:
            t, ev_type, st, ds = heappop(heap)
            if ev_type == 0:
                new_s = 1 - st
                t_sw = t + eta * ((-_log(1.0 - _rand())) ** inv_k)
                t_bd = t - _log(1.0 - _rand()) * inv_bd[new_s]
                if t_sw < t_bd:
                    if t_sw <= t_m:
                        heappush(heap, (t_sw, 0, new_s, t))
                else:
                    if t_bd <= t_m:
                        heappush(heap, (t_bd, 1, new_s, t))
            else:
                if _rand() < p_trans:
                    age_k = (t - ds) ** k_w
                    ir = inv_bd[st]
                    for _d in range(2):
                        t_sw = ds + ((age_k + eta_k * (-_log(1.0 - _rand()))) ** inv_k)
                        t_bd = t - _log(1.0 - _rand()) * ir
                        if t_sw < t_bd:
                            if t_sw <= t_m:
                                heappush(heap, (t_sw, 0, st, ds))
                        else:
                            if t_bd <= t_m:
                                heappush(heap, (t_bd, 1, st, ds))
                else:
                    if _rand() < rho:
                        hits += 1
                        break
    return hits / float(n_traj)


def simulate_semi_markov_n2_truncated(
    *,
    t_max: float,
    r0: float,
    tau: float,
    rho: float,
    q0: float,
    r_speeds: tuple[float, float],
    k_w: float,
    n_traj: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate n_traj trajectories up to t_max; return indicators & (t0, t1, t2) for reach n=2 with t2 <= t_max."""
    gam0 = 1.0 / tau
    inv_bd = (1.0 / ((r0 + 1.0) * gam0 * r_speeds[0]), 1.0 / ((r0 + 1.0) * gam0 * r_speeds[1]))
    p_trans = r0 / (r0 + 1.0)
    eta = 1.0 / q0
    eta_k = eta**k_w
    inv_k = 1.0 / k_w
    heappush = heapq.heappush
    heappop = heapq.heappop
    _rand = rng.random
    _log = math.log

    hit = np.zeros(n_traj, dtype=np.float64)
    t0_arr = np.zeros(n_traj, dtype=np.float64)
    t1_arr = np.zeros(n_traj, dtype=np.float64)
    t2_arr = np.zeros(n_traj, dtype=np.float64)

    for tr in range(n_traj):
        s0 = 0 if _rand() < 0.5 else 1
        # Track parent & birth_time for MRCA calculation when 2 tips are sampled
        parent = [-1]
        node_time = [0.0]
        state = [s0]
        dwell_start = [0.0]

        t_sw = eta * ((-_log(1.0 - _rand())) ** inv_k)
        t_bd = -_log(1.0 - _rand()) * inv_bd[s0]
        heap: list[tuple[float, int, int]] = []
        if t_sw < t_bd:
            if t_sw <= t_max:
                heappush(heap, (t_sw, 0, 0))
        else:
            if t_bd <= t_max:
                heappush(heap, (t_bd, 1, 0))

        sampled_nodes: list[tuple[int, float]] = []
        while heap and len(sampled_nodes) < 2:
            t, ev_type, u = heappop(heap)
            if ev_type == 0:
                new_s = 1 - state[u]
                state[u] = new_s
                dwell_start[u] = t
                t_sw = t + eta * ((-_log(1.0 - _rand())) ** inv_k)
                t_bd = t - _log(1.0 - _rand()) * inv_bd[new_s]
                if t_sw < t_bd:
                    if t_sw <= t_max:
                        heappush(heap, (t_sw, 0, u))
                else:
                    if t_bd <= t_max:
                        heappush(heap, (t_bd, 1, u))
            else:
                node_time[u] = t
                if _rand() < p_trans:
                    st = state[u]
                    ds = dwell_start[u]
                    age_k = (t - ds) ** k_w
                    ir = inv_bd[st]
                    for _d in range(2):
                        c = len(parent)
                        parent.append(u)
                        node_time.append(t)
                        state.append(st)
                        dwell_start.append(ds)
                        t_sw = ds + ((age_k + eta_k * (-_log(1.0 - _rand()))) ** inv_k)
                        t_bd = t - _log(1.0 - _rand()) * ir
                        if t_sw < t_bd:
                            if t_sw <= t_max:
                                heappush(heap, (t_sw, 0, c))
                        else:
                            if t_bd <= t_max:
                                heappush(heap, (t_bd, 1, c))
                else:
                    if _rand() < rho:
                        sampled_nodes.append((u, t))

        if len(sampled_nodes) == 2:
            (u1, t1), (u2, t2) = sampled_nodes
            # Find MRCA of u1 and u2
            anc1: set[int] = set()
            cur = parent[u1]
            while cur != -1:
                anc1.add(cur)
                cur = parent[cur]
            cur = parent[u2]
            while cur not in anc1:
                cur = parent[cur]
            mrca_t = node_time[cur]
            hit[tr] = 1.0
            t0_arr[tr] = mrca_t
            t1_arr[tr] = t1
            t2_arr[tr] = t2

    return hit, t0_arr, t1_arr, t2_arr


# ======================================================================
# Proposition S5 tests
# ======================================================================


@pytest.mark.parametrize(
    "r0,tau,rho,q0",
    [
        (2.5, 5.0, 0.25, 0.50),  # supercritical (focal paper point)
        (1.0, 3.0, 0.40, 0.70),  # critical
        (0.7, 2.0, 0.35, 1.20),  # subcritical
    ],
)
def test_prop_s5_parameter_curve_algebra(r0: float, tau: float, rho: float, q0: float) -> None:
    """Verify Proposition S5 parameter-curve domain, monotonicity, rate relations, and P(reach n) scaling."""
    c_max = prop_s5_c_max(r0, rho)
    chi_max = 1.0 + (1.0 / c_max - 1.0) * r0
    assert abs(c_max * rho - chi_max) < 1e-13

    r_speeds = (1.0, 6.0)
    gam0 = 1.0 / tau
    lam = np.array([r0 * gam0 * rs for rs in r_speeds])
    gam = np.array([gam0 * rs for rs in r_speeds])
    psi = rho * gam

    c_grid = np.linspace(0.05 * c_max, c_max, 20)
    rho_ps = []
    for c in c_grid:
        chi = 1.0 + (1.0 / c - 1.0) * r0
        assert chi > 0.0
        r0_p, tau_p, rho_p, q0_p = prop_s5_congruent_params(r0, tau, rho, q0, float(c))
        assert q0_p == q0
        assert 0.0 < rho_p <= 1.0 + 1e-13
        rho_ps.append(rho_p)

        gam0_p = 1.0 / tau_p
        lam_p = np.array([r0_p * gam0_p * rs for rs in r_speeds])
        gam_p = np.array([gam0_p * rs for rs in r_speeds])
        psi_p = rho_p * gam_p
        mu_p = (1.0 - rho_p) * gam_p

        assert np.all(mu_p >= -1e-14)
        assert np.allclose(lam_p, lam / c, rtol=1e-13, atol=1e-14)
        assert np.allclose(psi_p, c * psi, rtol=1e-13, atol=1e-14)
        assert np.allclose(lam_p - gam_p, lam - gam, rtol=1e-13, atol=1e-14)

        # Exact P(reach n | theta'(c)) == c * P(reach n | theta) (main.tex:1360)
        for n_tips in (2, 3, 5):
            p_base = bd_prob_reach_n(r0, rho, n_tips)
            p_prime = bd_prob_reach_n(r0_p, min(1.0, rho_p), n_tips)
            assert abs(p_prime - c * p_base) < 1e-12 * max(1.0, c * p_base)

    # rho'(c) is strictly increasing and maps (0, c_max] onto (0, 1]
    assert np.all(np.diff(rho_ps) > 0.0)
    assert abs(rho_ps[-1] - 1.0) < 1e-13
    _, _, rho_tiny, _ = prop_s5_congruent_params(r0, tau, rho, q0, 1e-9)
    assert rho_tiny < 1e-8


@pytest.mark.parametrize("k_w", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("a", [0.0, 0.35, 1.4])
def test_prop_s5_barrier_telescoping_identity(k_w: float, a: float) -> None:
    """Verify barrier telescoping identity (main.tex:1336) to < 1e-10 including a = 0, k_w = 0.5."""
    q0 = 0.75
    lam_max = 1.8
    span = 1.3
    x_gl, w_gl = np.polynomial.legendre.leggauss(32)
    u_gl = 0.5 * (x_gl + 1.0)
    wt_gl = 0.5 * w_gl

    # When k_w < 1, change of variable w = (q0*(a+u))^k - (q0*a)^k makes u(w) smooth (exponent 1/k_w > 1).
    # When k_w >= 1, h_w(a+u) and S_a(u) are already smooth directly in u.
    if k_w < 1.0:
        qa_k = (q0 * a) ** k_w
        W_tot = ((q0 * (a + span)) ** k_w) - qa_k
        w_nodes = u_gl * W_tot
        u_of_w = (((qa_k + w_nodes) ** (1.0 / k_w)) / q0) - a
        du_dw = (1.0 / (k_w * q0)) * ((qa_k + w_nodes) ** (1.0 / k_w - 1.0))
        part1 = float(np.sum(wt_gl * W_tot * np.exp(-w_nodes) * np.exp(2.0 * lam_max * (span - u_of_w))))
        part2 = float(
            np.sum(wt_gl * W_tot * np.exp(-w_nodes) * (2.0 * lam_max) * np.exp(2.0 * lam_max * (span - u_of_w)) * du_dw)
        )
    else:
        u_nodes = u_gl * span
        S_u = _weibull_survival(np.array(a), u_nodes, q0, k_w)
        h_u = k_w * q0 * ((q0 * (a + u_nodes)) ** (k_w - 1.0))
        exp_term = np.exp(2.0 * lam_max * (span - u_nodes))
        part1 = float(np.sum(wt_gl * span * S_u * h_u * exp_term))
        part2 = float(np.sum(wt_gl * span * S_u * (2.0 * lam_max) * exp_term))

    lhs = part1 + part2
    rhs = math.exp(2.0 * lam_max * span) - float(_weibull_survival(np.array(a), np.array(span), q0, k_w))
    assert abs(lhs - rhs) < 1e-10 * max(1.0, abs(rhs))


def _sample_test_trees() -> list[tuple[np.ndarray, tuple[int, ...], list[list[int]]]]:
    """Return fixed n=3 and n=4 heterochronous trees (event_times, events, children)."""
    # n = 3 (5 nodes): 0 -> (1, 2), 1 -> (3, 4); events = (+1, -1, -1)
    t3 = np.array([0.45, 0.95, 1.40, 2.15, 2.70], dtype=np.float64)
    ev3 = (1, -1, -1)
    ch3 = [[1, 2], [3, 4], [], [], []]

    # n = 4 (7 nodes): 0 -> (1, 3), 1 -> (2, 5), 2 -> (4, 6); events = (+1, +1, -1, -1, -1)
    t4 = np.array([0.35, 0.80, 1.25, 1.65, 2.05, 2.45, 3.10], dtype=np.float64)
    ev4 = (1, 1, -1, -1, -1)
    ch4 = [[1, 3], [2, 5], [4, 6], [], [], [], []]
    return [(t3, ev3, ch3), (t4, ev4, ch4)]


def test_prop_s5_volterra_matches_markov_ode_and_stadler_at_k1() -> None:
    """Verify 2D Volterra solver agrees with Stadler BD (r=(1,1)) and 2-state DOP853 ODE (r=(1,6)) at k_w=1."""
    r0, tau, rho, q0 = 2.5, 5.0, 0.25, 0.50

    for event_times, events, children in _sample_test_trees():
        # 1. r = (1, 1): exact agreement with closed-form Stadler BD
        p_volt_11, _, _ = volterra_unlabeled_density(
            event_times,
            children,
            r0=r0,
            tau=tau,
            rho=rho,
            q0=q0,
            r_speeds=(1.0, 1.0),
            k_w=1.0,
            n_t_min=240,
            n_a=40,
        )
        lp_stadler = bd_unlabeled_timetree_log_density(
            event_times,
            events,
            lam=r0 / tau,
            gamma=1.0 / tau,
            sampling_proba=rho,
            condition_on_n=False,
        )
        assert abs(math.log(p_volt_11) - lp_stadler) < 1e-5

        # 2. r = (1, 6): exact agreement with 2-state DOP853 ODE
        p_volt_16, _, _ = volterra_unlabeled_density(
            event_times,
            children,
            r0=r0,
            tau=tau,
            rho=rho,
            q0=q0,
            r_speeds=(1.0, 6.0),
            k_w=1.0,
            n_t_min=1000,
            n_a=12,
        )
        lp_ode = markov_2state_ode_unlabeled_log_density(
            event_times,
            children,
            r0=r0,
            tau=tau,
            rho=rho,
            q0=q0,
            r_speeds=(1.0, 6.0),
        )
        assert abs(math.log(p_volt_16) - lp_ode) < 1e-5


@pytest.mark.parametrize("k_w", [0.5, 1.0, 2.0])
def test_prop_s5_exact_congruence_invariance_volterra(k_w: float) -> None:
    """Verify exact V' = c V, D' = c D, and p_unc' = c p_unc to < 1e-10 for k_w in {0.5, 1.0, 2.0}."""
    r0, tau, rho, q0 = 2.5, 5.0, 0.25, 0.50
    r_speeds = (1.0, 6.0)
    c_max = prop_s5_c_max(r0, rho)
    c_values = (0.55, 0.80, 1.35, 0.92 * c_max)

    for event_times, _events, children in _sample_test_trees():
        n_tips = (len(event_times) + 1) // 2
        p_base, V_base, edges_base = volterra_unlabeled_density(
            event_times,
            children,
            r0=r0,
            tau=tau,
            rho=rho,
            q0=q0,
            r_speeds=r_speeds,
            k_w=k_w,
            n_t_min=140,
            n_a=70,
        )
        assert p_base > 0.0
        p_reach_base = bd_prob_reach_n(r0, rho, n_tips)

        for c in c_values:
            r0_p, tau_p, rho_p, q0_p = prop_s5_congruent_params(r0, tau, rho, q0, c)
            p_prime, V_prime, edges_prime = volterra_unlabeled_density(
                event_times,
                children,
                r0=r0_p,
                tau=tau_p,
                rho=rho_p,
                q0=q0_p,
                r_speeds=r_speeds,
                k_w=k_w,
                n_t_min=140,
                n_a=70,
            )

            # V'_s(t, a) == c * V_s(t, a) across the full 2D grid
            v_rel_err = float(np.max(np.abs(V_prime - c * V_base)) / np.max(np.abs(c * V_base)))
            assert v_rel_err < 1e-10, f"k_w={k_w}, c={c}: V rel err = {v_rel_err:.3e}"

            # D'_{e,s}(t, a) == c * D_{e,s}(t, a) on every edge e
            for D_b, D_p in zip(edges_base, edges_prime, strict=True):
                d_rel_err = float(np.max(np.abs(D_p - c * D_b)) / np.max(np.abs(c * D_b)))
                assert d_rel_err < 1e-10, f"k_w={k_w}, c={c}: D rel err = {d_rel_err:.3e}"

            # p_unc(theta'(c), T) == c * p_unc(theta, T) and conditioned density invariant
            p_rel_err = abs(p_prime - c * p_base) / (c * p_base)
            assert p_rel_err < 1e-10, f"k_w={k_w}, c={c}: p_unc rel err = {p_rel_err:.3e}"

            p_cond_base = p_base / p_reach_base
            p_cond_prime = p_prime / bd_prob_reach_n(r0_p, rho_p, n_tips)
            assert abs(p_cond_prime - p_cond_base) / p_cond_base < 1e-10


@pytest.mark.parametrize("k_w", [0.5, 2.0])
def test_prop_s5_stochastic_simulator_bridge(k_w: float) -> None:
    """Bridge check comparing the 2D Volterra equations directly to exact semi-Markov Monte Carlo
    for both k_w = 0.5 (singular hazard at a=0) and k_w = 2.0:

    1. V_s(0, 0) = P(>=1 sample in (0, t_m]) matches MC within < 3.5 SE at both theta and theta'(c),
       and MC ratio V'_s(0, 0) / V_s(0, 0) matches c within < 3.5 SE.
    2. 3D Gauss-Legendre integral of Volterra p_unc(t0, t1, t2) on {0 < t0 < t1 < t2 <= T_max}
       matches MC probability P(reach n=2, t2 <= T_max) and all three marginal expectations
       E[t0 * 1], E[t1 * 1], E[t2 * 1] within < 3.5 SE!
    """
    r0, tau, rho, q0 = 1.6, 2.0, 0.30, 0.80
    r_speeds = (1.0, 4.0)
    t_m = 1.4
    c = 1.35
    r0_p, tau_p, rho_p, q0_p = prop_s5_congruent_params(r0, tau, rho, q0, c)

    # --- Bridge 1: V_s(0, 0) at theta and theta'(c) ---
    t_grid, a_grid, x_grid, _ = build_time_and_age_grids(
        np.array([t_m]), k_w, n_t_min=160, n_a=80
    )
    V_base, _ = solve_volterra_V(
        t_grid, a_grid, x_grid, r0=r0, tau=tau, rho=rho, q0=q0, r_speeds=r_speeds, k_w=k_w
    )
    V_prime, _ = solve_volterra_V(
        t_grid, a_grid, x_grid, r0=r0_p, tau=tau_p, rho=rho_p, q0=q0_p, r_speeds=r_speeds, k_w=k_w
    )

    n_traj_v = 20_000
    rng = np.random.default_rng(20260 + int(10 * k_w))

    for s0 in (0, 1):
        v_volt = float(V_base[0, s0, 0])
        vp_volt = float(V_prime[0, s0, 0])
        assert abs(vp_volt - c * v_volt) < 1e-10

        v_mc = simulate_semi_markov_hits_before_tm(
            s0=s0, t_m=t_m, r0=r0, tau=tau, rho=rho, q0=q0, r_speeds=r_speeds, k_w=k_w, n_traj=n_traj_v, rng=rng
        )
        vp_mc = simulate_semi_markov_hits_before_tm(
            s0=s0, t_m=t_m, r0=r0_p, tau=tau_p, rho=rho_p, q0=q0_p, r_speeds=r_speeds, k_w=k_w, n_traj=n_traj_v, rng=rng
        )

        se = math.sqrt(v_volt * (1.0 - v_volt) / n_traj_v)
        se_p = math.sqrt(vp_volt * (1.0 - vp_volt) / n_traj_v)
        assert abs(v_mc - v_volt) < 3.5 * se, f"k_w={k_w}, s0={s0}: MC={v_mc:.5f} vs Volt={v_volt:.5f} (SE={se:.5f})"
        assert abs(vp_mc - vp_volt) < 3.5 * se_p, (
            f"k_w={k_w}, s0={s0}: MC'={vp_mc:.5f} vs Volt'={vp_volt:.5f} (SE={se_p:.5f})"
        )

        ratio_mc = vp_mc / v_mc
        se_ratio = c * math.sqrt((se_p / vp_volt) ** 2 + (se / v_volt) ** 2)
        assert abs(ratio_mc - c) < 3.5 * se_ratio, (
            f"k_w={k_w}, s0={s0}: MC ratio={ratio_mc:.4f} vs c={c:.4f} (SE={se_ratio:.4f})"
        )

    # --- Bridge 2: D_{e,s} n=2 tree density integral vs Monte Carlo ---
    t_max = 1.6
    # 6x6x6 Gauss-Legendre quadrature on 0 < t0 < t1 < t2 <= t_max
    # Change of variables: t2 = t_max*u2, t1 = t2*u1, t0 = t1*u0, Jacobian = t_max^3 * u2^2 * u1
    x6, w6 = np.polynomial.legendre.leggauss(6)
    u6 = 0.5 * (x6 + 1.0)
    wu6 = 0.5 * w6

    gam0 = 1.0 / tau
    r_arr = np.asarray(r_speeds, dtype=np.float64)
    lam = r0 * gam0 * r_arr
    psi = rho * gam0 * r_arr

    int_p = 0.0
    int_t0 = 0.0
    int_t1 = 0.0
    int_t2 = 0.0

    # Reuse V_grid across all (u1, u0) for each of the 6 t2 slices!
    for i2 in range(6):
        u2 = float(u6[i2])
        t2 = t_max * u2
        # Build one time grid for this t2 containing all 6 t1 values and 36 t0 values?
        # Even simpler and exact: solve V once on [0, t2] with fine uniform grid, then
        # evaluate exact D_{e,s} using a small grid per (t0, t1, t2) — wait: for fixed t2,
        # build a single grid containing all 6*6 + 6 = 42 query times in (0, t2) so V is solved ONLY 6 times!
        # Deduplicate floating-point near-ties (e.g. u_a * u_b vs u_b * u_a differing by 1 ULP)
        t1_vals = [t2 * float(u6[i1]) for i1 in range(6)]
        t0_vals = [t1_vals[i1] * float(u6[i0]) for i1 in range(6) for i0 in range(6)]
        raw_stops = sorted(t1_vals + t0_vals + [t2])
        all_stops: list[float] = []
        for val in raw_stops:
            if not all_stops or val - all_stops[-1] > 1e-12:
                all_stops.append(val)
        all_stops_arr = np.asarray(all_stops, dtype=np.float64)
        t_grid_2, a_grid_2, x_grid_2, stop_idx = build_time_and_age_grids(
            all_stops_arr, k_w, n_t_min=80, n_a=50
        )

        def nearest_idx(t_val: float) -> int:
            pos = int(np.argmin(np.abs(all_stops_arr - t_val)))
            assert abs(all_stops_arr[pos] - t_val) < 1e-11
            return stop_idx[pos]

        V2, cache2 = solve_volterra_V(
            t_grid_2, a_grid_2, x_grid_2, r0=r0, tau=tau, rho=rho, q0=q0, r_speeds=r_speeds, k_w=k_w
        )
        na2 = len(a_grid_2)
        d_leaf = np.broadcast_to(psi[:, None], (2, na2)).copy()

        # Edge e2 runs from t2 down to 0 (gives D_{e2}(t0, a) for all t0 in ONE pass!)
        D_e2_full = solve_volterra_D_edge(
            V2, cache2, x_grid_2, 0, nearest_idx(t2), d_leaf, lam=lam
        )

        for i1 in range(6):
            u1 = float(u6[i1])
            t1 = t1_vals[i1]
            # Edge e1 runs from t1 down to 0 (gives D_{e1}(t0, a) for all t0 < t1 in ONE pass!)
            D_e1_full = solve_volterra_D_edge(
                V2, cache2, x_grid_2, 0, nearest_idx(t1), d_leaf, lam=lam
            )
            for i0 in range(6):
                u0 = float(u6[i0])
                t0 = t1 * u0
                k0 = nearest_idx(t0)
                d_mrca = (2.0 * lam[:, None]) * D_e1_full[k0] * D_e2_full[k0]
                D_root = solve_volterra_D_edge(V2, cache2, x_grid_2, 0, k0, d_mrca, lam=lam)
                p_unc = 0.5 * float(D_root[0, 0, 0] + D_root[0, 1, 0])

                jac_w = (t_max**3) * (u2 * u2) * u1 * float(wu6[i2] * wu6[i1] * wu6[i0])
                contrib = jac_w * p_unc
                int_p += contrib
                int_t0 += contrib * t0
                int_t1 += contrib * t1
                int_t2 += contrib * t2

    n_traj_n2 = 25_000
    hit, t0_mc, t1_mc, t2_mc = simulate_semi_markov_n2_truncated(
        t_max=t_max, r0=r0, tau=tau, rho=rho, q0=q0, r_speeds=r_speeds, k_w=k_w, n_traj=n_traj_n2, rng=rng
    )

    for label, volt_val, sample_vec in (
        ("P(reach 2, t2<=T)", int_p, hit),
        ("E[t0 * 1]", int_t0, t0_mc),
        ("E[t1 * 1]", int_t1, t1_mc),
        ("E[t2 * 1]", int_t2, t2_mc),
    ):
        mc_mean = float(np.mean(sample_vec))
        mc_se = float(np.std(sample_vec, ddof=1) / math.sqrt(n_traj_n2))
        assert abs(mc_mean - volt_val) < 3.5 * mc_se, (
            f"k_w={k_w} {label}: MC={mc_mean:.5f} vs Volterra={volt_val:.5f} (SE={mc_se:.5f})"
        )
