"""
Compare three ways of solving   u_t = u_xx + mu*sin(u),  u(+-1)=0
  1. Finite differences            (Assignment 2)
  2. Green's function quadrature   (mini project, trapezoid rule)
  3. Chebyshev spectral collocation (cheb_solver.py)

All three take the SAME time step:  (1 - dt d_xx) u_new = u + dt*mu*sin(u)
so any difference between them comes from how they treat space.

Figure: (a) error vs number of points, (b) error vs dt, (c) run time vs error.
"""
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import cholesky_banded, cho_solve_banded
from cheb_solver import solve_pde as cheb_solve, bary_interp

mu, tf = 3.0, 1.0
u0 = lambda x: 0.5 * np.cos(np.pi * x / 2)



# Method 1: finite differences.  (I - dt*D2) is tridiagonal, so factor it once.

def fd_solve(n, dt):
    h = 2.0 / n
    x = np.linspace(-1, 1, n + 1)
    r = dt / h ** 2
    ab = np.zeros((2, n - 1))                  # banded storage of tridiag(-r, 1+2r, -r)
    ab[0] = 1 + 2 * r
    ab[1, :-1] = -r
    factor = cholesky_banded(ab, lower=True)   # done once
    u = u0(x)[1:-1]
    for _ in range(int(round(tf / dt))):
        u = cho_solve_banded((factor, True), u + dt * mu * np.sin(u))
    out = np.zeros(n + 1)
    out[1:-1] = u
    return x, out



# Method 2: Green's function + trapezoid rule.  u_new = (G W) p, matrix built once.

def gf_solve(n, dt):
    x = np.linspace(-1, 1, n + 1)
    h = 2.0 / n
    w = np.full(n + 1, h)
    w[0] = w[-1] = h / 2                       # trapezoid weights
    k = 1 / np.sqrt(dt)
    X, Y = np.meshgrid(x, x, indexing="ij")    # X[i,j] = x_i,  Y[i,j] = y_j
    G = np.where(X < Y,
                 np.sinh(k * (X + 1)) * np.sinh(k * (1 - Y)),
                 np.sinh(k * (Y + 1)) * np.sinh(k * (1 - X))) / (np.sqrt(dt) * np.sinh(2 * k))
    A = G * w[None, :]                         # A = G W
    u = u0(x)
    u[0] = u[-1] = 0
    for _ in range(int(round(tf / dt))):
        u = A @ (u + dt * mu * np.sin(u))
        u[0] = u[-1] = 0
    return x, u



# Method 3: Chebyshev collocation = cheb_solver.solve_pde(u0, mu, N, dt, tf)

def cheb_run(N, dt):
    return cheb_solve(u0, mu, N, dt, tf)



# Helpers: reference solution, error, timing

def error_vs_reference(x, u, ref):
    """max |u - reference|, with the reference (Chebyshev nodes) evaluated at x."""
    xr, ur = ref
    return np.max(np.abs(u - bary_interp(xr, ur, x)))


def timed(solver, size, dt, repeats=3):
    """Run the solver a few times and keep the fastest time (reduces timing noise)."""
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        x, u = solver(size, dt)
        best = min(best, time.perf_counter() - t0)
    return x, u, best


if __name__ == "__main__":
    methods = {
        "Finite difference": (fd_solve, [25, 50, 100, 200, 400, 800, 1600], "o-"),
        "Green's fn (trapezoid)": (gf_solve, [25, 50, 100, 200, 400, 800, 1600], "s-"),
        "Chebyshev": (cheb_run, [4, 8, 12, 16, 20, 24, 32, 40, 48, 60], "^-"),
    }
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)

    # ---- (a) error vs number of points, fixed dt ---------------------------
    # Reference: Chebyshev with N=80 and the SAME dt, so only space error remains.
    dt = 0.01
    ref = cheb_run(80, dt)
    print(f"(a) spatial error, dt = {dt}")
    results = {}
    for name, (solver, sizes, style) in methods.items():
        errs, times = [], []
        for s in sizes:
            x, u, t = timed(solver, s, dt)
            errs.append(error_vs_reference(x, u, ref))
            times.append(t)
            print(f"   {name:24s} size={s:5d}  error={errs[-1]:.2e}  time={t:.3f}s")
        results[name] = (sizes, errs, times)
        ax[0].loglog(sizes, errs, style, label=name)
    ax[0].set_xlabel("number of grid points"); ax[0].set_ylabel("max error at $t_f$")
    ax[0].set_title(rf"(a) Space convergence ($\Delta t={dt}$)")
    ax[0].grid(alpha=0.4); ax[0].legend()

    # ---- (b) error vs dt, each method on a fixed fine grid -----------------
    # Reference: Chebyshev N=32 with a tiny dt (so both space and time error are tiny).
    ref_t = cheb_run(32, tf / 16000)
    fixed = {"Finite difference": 400, "Green's fn (trapezoid)": 400, "Chebyshev": 32}
    dts = [0.04, 0.02, 0.01, 0.005]
    print("\n(b) time error, fixed grids", fixed)
    for name, (solver, _, style) in methods.items():
        errs = []
        for d in dts:
            x, u = solver(fixed[name], d)
            errs.append(error_vs_reference(x, u, ref_t))
        print(f"   {name:24s}", ["%.2e" % e for e in errs])
        ax[1].loglog(dts, errs, style, label=f"{name} (grid {fixed[name]})")
    ax[1].invert_xaxis()
    ax[1].set_xticks(dts)                                  # one labelled tick per dt used
    ax[1].set_xticklabels([f"{d:g}" for d in dts])
    ax[1].set_yticks([3e-3, 5e-3, 1e-2, 2e-2, 5e-2])
    ax[1].set_yticklabels(["0.003", "0.005", "0.01", "0.02", "0.05"])
    ax[1].minorticks_off()
    ax[1].set_xlabel(r"$\Delta t$ (decreasing $\rightarrow$)"); ax[1].set_ylabel("max error at $t_f$")
    ax[1].set_title("(b) Time-step convergence"); ax[1].grid(alpha=0.4); ax[1].legend()

    # ---- (c) cost: run time vs error achieved (from the runs in (a)) -------
    for (name, (sizes, errs, times)), (_, _, style) in zip(results.items(), methods.values()):
        ax[2].loglog(times, errs, style, label=name)
    ax[2].set_xlabel("run time (seconds)"); ax[2].set_ylabel("max error at $t_f$")
    ax[2].set_title("(c) Cost vs accuracy"); ax[2].grid(alpha=0.4); ax[2].legend()

    fig.savefig(r"Numerical Analysis\Final Project\compare_methods.pdf", dpi=150)
    plt.show()
