import matplotlib.pyplot as plt
import numpy as np


def source_term(x, t, I0=1.0, sigma=0.25, v=0.35):
    """1D moving Gaussian source term f(x, t)."""
    prefactor = I0 / np.sqrt(2.0 * np.pi * sigma**2)
    return prefactor * np.exp(-((x - v * t) ** 2) / (2.0 * sigma**2))


def chebyshev_diff_matrix(N):
    """Construct the (N+1) x (N+1) Chebyshev differentiation matrix on [-1, 1]."""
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
    """Build differentiation matrices, boundary extension P, and interior operator A."""
    j = np.arange(N + 1)
    xi = np.cos(np.pi * j / N)
    x = L * xi

    D_xi = chebyshev_diff_matrix(N)
    D1_x = D_xi / L
    D2_x = (D_xi @ D_xi) / (L**2)

    bdry = [0, N]
    interior = np.arange(1, N)

    D_bb = D_xi[np.ix_(bdry, bdry)]
    D_bi = D_xi[np.ix_(bdry, interior)]
    E = -np.linalg.solve(D_bb, D_bi)

    P = np.zeros((N + 1, N - 1))
    P[interior, :] = np.eye(N - 1)
    P[bdry, :] = E

    A = alpha * D2_x[interior, :] @ P
    return x, D1_x, interior, P, A


def run_boundary_demonstration(N=32, L=2.0, alpha=0.5, I0=1.0, sigma=0.25, v=0.35, t_final=4.0, dt=0.005):
    """Integrate in time and track both boundary values and boundary slopes."""
    x, D1_x, interior, P, A = build_neumann_chebyshev_operator(N, L, alpha)
    x_int = x[interior]
    m = len(interior)
    I_mat = np.eye(m)

    n_steps = int(np.ceil(t_final / dt))
    h = t_final / n_steps

    lhs = I_mat - 0.5 * h * A
    rhs_mat = I_mat + 0.5 * h * A

    # Sort indices from x = -L (left) to x = +L (right)
    order = np.argsort(x)
    x_sorted = x[order]

    times = np.linspace(0.0, t_final, n_steps + 1)
    u_history = np.zeros((n_steps + 1, N + 1))
    slope_left = np.zeros(n_steps + 1)
    slope_right = np.zeros(n_steps + 1)

    u_int = np.zeros(m)
    f_curr = source_term(x_int, 0.0, I0=I0, sigma=sigma, v=v)

    for step in range(n_steps):
        t_next = times[step + 1]
        f_next = source_term(x_int, t_next, I0=I0, sigma=sigma, v=v)

        rhs = rhs_mat @ u_int + 0.5 * h * (f_curr + f_next)
        u_int = np.linalg.solve(lhs, rhs)
        f_curr = f_next

        u_full = P @ u_int
        du_dx = D1_x @ u_full

        u_history[step + 1] = u_full[order]
        # Note: in original Chebyshev ordering, index N is x = -L and index 0 is x = +L
        slope_left[step + 1] = du_dx[N]
        slope_right[step + 1] = du_dx[0]

    return times, x_sorted, u_history, slope_left, slope_right


if __name__ == "__main__":
    L = 2.0
    times, x, u_hist, slope_left, slope_right = run_boundary_demonstration(
        N=32, L=L, alpha=0.5, I0=1.0, sigma=0.25, v=0.35, t_final=4.0, dt=0.005
    )

    sample_times = [0.5, 1.5, 2.5, 4.0]
    print(f"{'t':>6} | {'u(-L, t)':>12} | {'du/dx(-L, t)':>14} | {'u(+L, t)':>12} | {'du/dx(+L, t)':>14}")
    print("-" * 68)
    for t_val in sample_times:
        idx = np.argmin(np.abs(times - t_val))
        print(
            f"{times[idx]:6.2f} | "
            f"{u_hist[idx, 0]:12.6f} | "
            f"{slope_left[idx]:14.3e} | "
            f"{u_hist[idx, -1]:12.6f} | "
            f"{slope_right[idx]:14.3e}"
        )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    # Panel 1: Full spatial profiles across time
    for t_val in sample_times:
        idx = np.argmin(np.abs(times - t_val))
        axes[0].plot(x, u_hist[idx], "o-", markersize=3, linewidth=1.6, label=f"t = {times[idx]:.1f}")
    axes[0].set_title("Full Profile u(x, t)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("u(x, t)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Panel 2: Zoomed in near the right boundary x = +L
    mask_right = x >= 1.3
    for t_val in sample_times:
        idx = np.argmin(np.abs(times - t_val))
        axes[1].plot(x[mask_right], u_hist[idx, mask_right], "o-", markersize=4, linewidth=1.8, label=f"t = {times[idx]:.1f}")
    axes[1].axvline(L, color="k", linestyle=":", alpha=0.6, label="Wall x = +L")
    axes[1].set_title("Zoom Near Right Boundary (Flat Slope, Rising Value)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("u(x, t)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # Panel 3: Boundary values and slopes vs. time
    axes[2].plot(times, u_hist[:, 0], label="u(-L, t) [Left Value]", linewidth=2.0)
    axes[2].plot(times, u_hist[:, -1], label="u(+L, t) [Right Value]", linewidth=2.0)
    axes[2].plot(times, slope_right, "--", color="gray", label="du/dx(+L, t) [Right Slope]", linewidth=1.5)
    axes[2].set_title("Boundary Values vs. Boundary Slope Over Time")
    axes[2].set_xlabel("Time t")
    axes[2].set_ylabel("Value / Slope")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.savefig("Math-Modelling\cheb_zoom.png")