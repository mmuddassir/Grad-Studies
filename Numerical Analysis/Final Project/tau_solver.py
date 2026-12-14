
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import lu_factor, lu_solve
from cheb_solver import solve_pde as nodal_solve, bary_interp   # your nodal solver + interpolation


def solve_pde_tau(u0_fn, mu, N, dt, tf):
    # 1. Nodes, and matrices to switch between values and coefficients
    j = np.arange(N + 1)
    x = np.cos(np.pi * j / N)                           # Chebyshev nodes
    V = np.cos(np.pi * np.outer(j, j) / N)              # values = V @ coefficients
    Vinv = np.linalg.inv(V)                             # coefficients = Vinv @ values

    # 2. Derivative on coefficients: b_k = (2/c_k) * sum of m*a_m over m > k, m + k odd
    #    (c_0 = 2, c_k = 1 otherwise). The matrix is upper triangular.
    Dc = np.zeros((N + 1, N + 1))
    for k in range(N + 1):
        for m in range(k + 1, N + 1, 2):
            Dc[k, m] = 2 * m / (2 if k == 0 else 1)
    D2 = Dc @ Dc                                        # second derivative

    # 3. System matrix: PDE rows, then overwrite the last two rows with the boundary conditions
    A = np.eye(N + 1) - dt * D2
    A[N - 1, :] = 1.0                                   # sum a_k = u(1) = 0
    A[N, :] = (-1.0) ** j                               # sum (-1)^k a_k = u(-1) = 0
    lu = lu_factor(A)                                   # factor once, reuse every step

    # 4. Time stepping
    a = Vinv @ u0_fn(x)                                 # starting coefficients
    for _ in range(round(tf / dt)):
        u = V @ a                                       # coefficients -> values
        rhs = a + dt * mu * (Vinv @ np.sin(u))          # apply sin to values, convert back
        rhs[N - 1] = rhs[N] = 0.0                       # boundary equations have right side 0
        a = lu_solve(lu, rhs)
    return x, V @ a                                     # nodes and values of the solution


u0 = lambda x: 0.5 * np.cos(np.pi * x / 2)
mu, tf = 3.0, 1.0
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)


# ---- Plot 1: spatial convergence (tau vs nodal) -----------------------------
# Reference: tau with N = 80 and the same dt, so only the spatial error is left.
# The reference is evaluated at the nodes of each N with bary_interp.
dt = 0.01
x_ref, u_ref = solve_pde_tau(u0, mu, 80, dt, tf)
Ns = list(range(4, 61, 4))
err_tau, err_nodal = [], []
for N in Ns:
    x, u_tau = solve_pde_tau(u0, mu, N, dt, tf)
    _, u_nodal = nodal_solve(u0, mu, N, dt, tf)
    ref = bary_interp(x_ref, u_ref, x)
    err_tau.append(np.max(np.abs(u_tau - ref)))
    err_nodal.append(np.max(np.abs(u_nodal - ref)))

ax[0].semilogy(Ns, err_tau, "o-", label="tau (coefficient space)")
ax[0].semilogy(Ns, err_nodal, "s--", label="nodal collocation")
ax[0].set_xticks(Ns[::2])
ax[0].set_xlabel("N")
ax[0].set_ylabel("max error")
ax[0].set_title("Spatial convergence")
ax[0].legend(); ax[0].grid(alpha=0.4)


# ---- Plot 2: temporal convergence -------------------------------------------
# Same N for every run, so only the time-stepping error is left.
N = 24
_, u_ref = solve_pde_tau(u0, mu, N, tf / 25600, tf)     # reference: tiny dt
steps = 25 * 2 ** np.arange(5)                          # 25, 50, 100, 200, 400 steps
dts = tf / steps
errors = [np.max(np.abs(solve_pde_tau(u0, mu, N, dt, tf)[1] - u_ref)) for dt in dts]

ax[1].loglog(dts, errors, "o-", label="tau method")
ax[1].loglog(dts, errors[0] * dts / dts[0], "k:", label="slope 1")
ax[1].set_xticks(dts)
ax[1].set_xticklabels([f"{dt:g}" for dt in dts])
ax[1].minorticks_off()
ax[1].set_yticks([1e-3, 2e-3, 5e-3, 1e-2, 2e-2])
ax[1].set_yticklabels(["0.001", "0.002", "0.005", "0.01", "0.02"])
ax[1].set_xlabel(r"$\Delta t$")
ax[1].set_ylabel("max error")
ax[1].set_title("Temporal convergence")
ax[1].legend(); ax[1].grid(alpha=0.4)

fig.savefig(r"Numerical Analysis\Final Project\tau_solver.pdf", dpi=150)

