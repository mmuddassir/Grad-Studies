import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad


def source_term(x, t, I0=1.0, sigma=0.25, v=0.4):
    """1D moving Gaussian source term f(x, t)."""
    prefactor = I0 / np.sqrt(2.0 * np.pi * sigma**2)
    return prefactor * np.exp(-((x - v * t) ** 2) / (2.0 * sigma**2))


# ---------------------------------------------------------------------------
# 1. Eigenfunction (Cosine Series) Reference Solution on x in [-L, L]
# ---------------------------------------------------------------------------
def exact_mode_coeff_f(n, tau, L, I0, sigma, v, n_quad=200):
    """
    Compute the n-th cosine expansion coefficient f_n(tau) on [-L, L]
    using Gauss-Legendre quadrature on the spatial domain.
    """
    xi_gl, w_gl = np.polynomial.legendre.leggauss(n_quad)
    x_gl = L * xi_gl
    dx = L * w_gl

    f_vals = source_term(x_gl, tau, I0=I0, sigma=sigma, v=v)
    if n == 0:
        return np.sum(f_vals * dx) / (2.0 * L)
    basis_vals = np.cos(n * np.pi * (x_gl + L) / (2.0 * L))
    return np.sum(f_vals * basis_vals * dx) / L


def exact_solution_point(x, t, L, alpha, I0, sigma, v, n_modes=60):
    """
    Evaluate the eigenfunction expansion u(x, t) at array x and scalar time t.
    """
    x_arr = np.asarray(x, dtype=float)
    if t <= 0.0:
        return np.zeros_like(x_arr, dtype=float)

    a0, _ = quad(
        lambda tau: exact_mode_coeff_f(0, tau, L, I0, sigma, v),
        0.0,
        t,
        epsabs=1e-9,
        epsrel=1e-9,
    )
    u_val = np.full_like(x_arr, a0, dtype=float)

    for n in range(1, n_modes + 1):
        lam_n = (n * np.pi / (2.0 * L)) ** 2
        an, _ = quad(
            lambda tau: np.exp(-alpha * lam_n * (t - tau))
            * exact_mode_coeff_f(n, tau, L, I0, sigma, v),
            0.0,
            t,
            epsabs=1e-9,
            epsrel=1e-9,
        )
        u_val = u_val + an * np.cos(n * np.pi * (x_arr + L) / (2.0 * L))

    return u_val


# ---------------------------------------------------------------------------
# 2. Chebyshev-Gauss-Lobatto Spectral Collocation Solver
# ---------------------------------------------------------------------------
def chebyshev_diff_matrix(N):
    """
    Construct the (N+1) x (N+1) Chebyshev differentiation matrix D on
    Chebyshev-Gauss-Lobatto nodes xi_j = cos(j * pi / N), j = 0, ..., N.
    """
    if N == 0:
        return np.zeros((1, 1))

    j = np.arange(N + 1)
    xi = np.cos(np.pi * j / N)

    c = np.ones(N + 1)
    c[0] = 2.0
    c[N] = 2.0

    dxi = xi[:, None] - xi[None, :]
    sign_matrix = (-1.0) ** (j[:, None] + j[None, :])
    c_ratio = c[:, None] / c[None, :]

    with np.errstate(divide="ignore", invalid="ignore"):
        D = np.where(dxi != 0.0, c_ratio * sign_matrix / dxi, 0.0)

    D[np.diag_indices(N + 1)] = 0.0
    D[np.diag_indices(N + 1)] = -np.sum(D, axis=1)

    return D


def build_neumann_chebyshev_operator(N, L, alpha):
    """
    Build the interior evolution matrix A and extension matrix P such that:
      - u_full(t) = P @ u_int(t) enforces du/dx(-L, t) = du/dx(L, t) = 0
      - du_int/dt = A @ u_int(t) + f_int(t)
    """
    j = np.arange(N + 1)
    xi = np.cos(np.pi * j / N)
    x = L * xi

    D_xi = chebyshev_diff_matrix(N)
    D2_x = (D_xi @ D_xi) / (L**2)

    bdry = [0, N]
    interior = np.arange(1, N)

    D_bb = D_xi[np.ix_(bdry, bdry)]
    D_bi = D_xi[np.ix_(bdry, interior)]
    E = -np.linalg.solve(D_bb, D_bi)

    P = np.zeros((N + 1, N - 1))
    P[interior, :] = np.eye(N - 1)
    P[bdry, :] = E

    # Fixed indexing: use interior directly instead of np.ix_(interior, :)
    A = alpha * D2_x[interior, :] @ P

    return xi, x, interior, P, A


def solve_chebyshev_timestamps(N, L, alpha, I0, sigma, v, timestamps, dt=0.003):
    """
    Integrate du_int/dt = A @ u_int(t) + f_int(t) using Crank-Nicolson and
    return solutions at each requested timestamp in `timestamps`.
    """
    _, x, interior, P, A = build_neumann_chebyshev_operator(N, L, alpha)
    x_int = x[interior]
    m = len(interior)
    I_mat = np.eye(m)

    order = np.argsort(x)
    x_sorted = x[order]

    sorted_times = sorted(set(timestamps))
    results = {}

    u_int = np.zeros(m)
    t_curr = 0.0
    f_curr = source_term(x_int, t_curr, I0=I0, sigma=sigma, v=v)

    if 0.0 in sorted_times:
        results[0.0] = (P @ u_int)[order]

    for t_target in sorted_times:
        if t_target <= t_curr:
            continue

        n_steps = max(1, int(np.ceil((t_target - t_curr) / dt)))
        h = (t_target - t_curr) / n_steps

        lhs = I_mat - 0.5 * h * A
        rhs_mat = I_mat + 0.5 * h * A

        for _ in range(n_steps):
            t_next = t_curr + h
            f_next = source_term(x_int, t_next, I0=I0, sigma=sigma, v=v)

            rhs = rhs_mat @ u_int + 0.5 * h * (f_curr + f_next)
            u_int = np.linalg.solve(lhs, rhs)

            t_curr = t_next
            f_curr = f_next

        results[t_target] = (P @ u_int)[order]

    return x_sorted, results


# ---------------------------------------------------------------------------
# 3. Panel Visualization: Multiple Timestamps for N = 8, 16, 32 + Error vs. N
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    L = 2.0
    alpha = 0.15
    I0 = 1.0
    sigma = 0.25
    v = 0.4

    N_panel = [16, 32, 64]
    timestamps = [0.25, 0.75, 1.5]
    n_modes_ref = 60

    x_fine = np.linspace(-L, L, 250)
    exact_fine_by_t = {
        t_val: exact_solution_point(x_fine, t_val, L, alpha, I0, sigma, v, n_modes=n_modes_ref)
        for t_val in timestamps
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes_flat = axes.ravel()

    colors = ["C0", "C1", "C2"]

    # Subplots 0, 1, 2: Chebyshev vs. Exact across timestamps for N = 8, 16, 32
    for idx, N_val in enumerate(N_panel):
        ax = axes_flat[idx]
        x_cheb, cheb_by_t = solve_chebyshev_timestamps(
            N=N_val,
            L=L,
            alpha=alpha,
            I0=I0,
            sigma=sigma,
            v=v,
            timestamps=timestamps,
            dt=0.003,
        )

        for t_val, col in zip(timestamps, colors):
            ax.plot(
                x_fine,
                exact_fine_by_t[t_val],
                color=col,
                linestyle="-",
                linewidth=2.0,
                label=f"Exact (t={t_val})",
            )
            ax.plot(
                x_cheb,
                cheb_by_t[t_val],
                color=col,
                linestyle="--",
                marker="o",
                markersize=4,
                linewidth=1.3,
                label=f"Chebyshev (t={t_val})",
            )

        ax.set_title(f"Chebyshev vs. Exact (N = {N_val})")
        ax.set_xlabel("x")
        ax.set_ylabel("u(x, t)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)

    # Subplot 3: Max nodal error vs. N at t = 1.5
    t_err = 1.5
    N_convergence = [8, 12, 16, 24, 32, 40]
    max_errors = []

    for N_val in N_convergence:
        x_n, sol_n = solve_chebyshev_timestamps(
            N=N_val,
            L=L,
            alpha=alpha,
            I0=I0,
            sigma=sigma,
            v=v,
            timestamps=[t_err],
            dt=0.003,
        )
        u_exact_n = exact_solution_point(
            x_n, t_err, L, alpha, I0, sigma, v, n_modes=n_modes_ref
        )
        max_errors.append(np.max(np.abs(sol_n[t_err] - u_exact_n)))

    ax_err = axes_flat[3]
    ax_err.semilogy(N_convergence, max_errors, "d-", linewidth=1.8, markersize=6, color="C3")
    ax_err.set_title(f"Max Nodal Error vs. N (t = {t_err})")
    ax_err.set_xlabel("Polynomial Degree N")
    ax_err.set_ylabel("Max Nodal Error")
    ax_err.grid(True, alpha=0.3)

    plt.savefig("Math-Modelling\cheb_prob.pdf")