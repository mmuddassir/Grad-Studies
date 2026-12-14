"""
Parameter study for  u_t = u_xx + mu*sin(u),  u(-1) = u(1) = 0,
using the Chebyshev solver in cheb_solver.py.   Three plots:
  1. steady-state height vs mu
  2. spatial convergence for different mu
  3. temporal convergence for different mu
"""
import numpy as np
import matplotlib.pyplot as plt
from cheb_solver import solve_pde

u0 = lambda x: 0.5 * np.cos(np.pi * x / 2)      # initial condition
mu_c = np.pi ** 2 / 4                           # critical mu (from linear stability)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)


# ---- Plot 1: steady-state height vs mu --------------------------------------
# "Steady state" = run for a long time until the solution stops changing.
mus = np.array([2.5, 2.6, 2.8, 3, 4, 6, 10, 20, 40])
height = []
for mu in mus:
    x, u = solve_pde(u0, mu, N=24, dt=0.02, tf=200)
    height.append(u.max())

theory = 4 * np.sqrt(2) / np.pi * np.sqrt(mus - mu_c)     # valid just above mu_c
ax[0].semilogx(mus - mu_c, height, "o-", label="numerical")
ax[0].semilogx(mus - mu_c, theory, "r--", label="theory")
ax[0].axhline(np.pi, color="k", ls=":", label=r"$u=\pi$")
ax[0].set_ylim(0, 4)
ax[0].set_xlabel(r"$\mu-\mu_c$")
ax[0].set_ylabel("max u at steady state")
ax[0].set_title("Steady-state height")
ax[0].legend(); ax[0].grid(alpha=0.4)


# ---- Plot 2: spatial convergence --------------------------------------------
# Compare each N with a reference N = 96. Chebyshev grids are nested (the nodes
# of N appear in the nodes of 96), so every (96/N)-th reference point matches.
N_ref = 96
Ns = [8, 12, 16, 24, 32, 48]
for mu in [3, 10, 40]:
    _, u_ref = solve_pde(u0, mu, N_ref, dt=0.02, tf=200)
    errors = []
    for N in Ns:
        _, u = solve_pde(u0, mu, N, dt=0.02, tf=200)
        errors.append(np.max(np.abs(u - u_ref[::N_ref // N])))
    ax[1].semilogy(Ns, errors, "o-", label=rf"$\mu={mu}$")
ax[1].set_xlabel("N")
ax[1].set_ylabel("max error")
ax[1].set_title("Spatial convergence")
ax[1].legend(); ax[1].grid(alpha=0.4)


# ---- Plot 3: temporal convergence -------------------------------------------
# Same N for every run, so only the time-stepping error is left.
# Stop at tf = 2/mu so the solution is still changing (not yet steady).
steps_per_run = 5 * 2 ** np.arange(6)                  # 5, 10, 20, 40, 80, 160 steps
for mu in [3, 10, 40]:
    tf = 2 / mu
    _, u_ref = solve_pde(u0, mu, 24, dt=tf / 2560, tf=tf)      # reference: tiny dt
    errors = []
    for steps in steps_per_run:
        _, u = solve_pde(u0, mu, 24, dt=tf / steps, tf=tf)
        errors.append(np.max(np.abs(u - u_ref)))
    mu_dt = mu * tf / steps_per_run                   # plot against mu*dt
    ax[2].loglog(mu_dt, errors, "o-", label=rf"$\mu={mu}$")
ticks = 2 / steps_per_run                              # same mu*dt values for every mu
ax[2].set_xticks(ticks)
ax[2].set_xticklabels([f"{t:g}" for t in ticks])
ax[2].minorticks_off()
ax[2].set_xlabel(r"$\mu\,\Delta t$")
ax[2].set_ylabel("max error")
ax[2].set_title("Temporal convergence")
ax[2].legend(); ax[2].grid(alpha=0.4)

fig.savefig(r"Numerical Analysis\Final Project\param_study_simple.pdf", dpi=150)

