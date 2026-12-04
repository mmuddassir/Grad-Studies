import numpy as np
import matplotlib.pyplot as plt

import Assignment2 as fd                    # finite-difference solver
import greenfuncsolver as gf                # Green's-function solver
import compare_solvers                      # importing it patches gf.build_matrix with the fast vectorised version

mu, tf = 3.0, 10.0
u_fn = lambda x: 0.5 * np.cos(np.pi * x / 2)

def difference(n, dt):
    """max_x |u_GF - u_FD| at t_f (same quantity as converge_method, no printing)."""
    x = np.linspace(-1, 1, n + 1)
    _, _, _, u_fd = fd.solve_pde(u_fn(x).copy(), mu, n, dt, tf)
    _, _, hist = gf.solve_pde(u_fn(x).copy(), mu, n, dt, tf, gf.green_func)
    return np.max(np.abs(hist[-1] - u_fd))

def fd_solution(n, dt):
    x = np.linspace(-1, 1, n + 1)
    return fd.solve_pde(u_fn(x).copy(), mu, n, dt, tf)[3]

if __name__ == "__main__":
    dts = [0.04, 0.02, 0.01, 0.005]
    ns  = np.array([100, 200, 400, 800, 1600, 3200])
    h2  = (2.0 / ns) ** 2

    # Full grid of differences: D[dt][i] for n = ns[i]
    D = {dt: np.array([difference(n, dt) for n in ns]) for dt in dts}

    # FD's own spatial error at dt = 0.01, measured against an n = 6400 FD solution
    n_ref = 6400
    u_ref = fd_solution(n_ref, 0.01)
    fd_err = np.array([np.max(np.abs(fd_solution(n, 0.01) - u_ref[::n_ref // n]))
                       for n in ns[:-1]])

    sci = lambda v: rf"${v / 10**np.floor(np.log10(v)):.1f}\times10^{{{int(np.floor(np.log10(v)))}}}$"
    cols = plt.cm.viridis(np.linspace(0, 0.85, len(dts)))
    fig, ax = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)

    # Left: D vs dx^2 for each dt
    for c, dt in zip(cols, dts):
        ax[0].loglog(h2, D[dt], "o-", color=c, label=rf"$\Delta t={dt}$")
    ax[0].loglog(h2[:-1], fd_err, "k^--", label=r"FD alone ($\Delta t=0.01$)")
    ax[0].loglog(h2, 0.4 * D[0.04][2] / h2[2] * h2, "k:", label="slope 1 guide")
    ax[0].set_xticks(h2); ax[0].set_xticklabels([sci(v) for v in h2], rotation=35)
    ax[0].minorticks_off(); ax[0].invert_xaxis()
    ax[0].set_xlabel(r"$\Delta x^2$  (refinement $\rightarrow$)")
    ax[0].set_ylabel(r"$D=\max_x|u_{GF}-u_{FD}|$ at $t_f$")
    ax[0].set_title(r"$D$ vs $\Delta x^2$"); ax[0].grid(True, alpha=0.4); ax[0].legend(fontsize=8)

    # Middle: D vs dt for each n
    for i, n in enumerate(ns):
        ax[1].loglog(dts, [D[dt][i] for dt in dts], "o-", label=rf"$n={n}$")
    ax[1].set_xticks(dts); ax[1].set_xticklabels([f"{d:g}" for d in dts])
    ax[1].minorticks_off(); ax[1].invert_xaxis()
    ax[1].set_xlabel(r"$\Delta t$  (decreasing $\rightarrow$)"); ax[1].set_ylabel(r"$D$")
    ax[1].set_title(r"$D$ vs $\Delta t$: grows as $\Delta t\downarrow$ at fixed $n$")
    ax[1].grid(True, alpha=0.4); ax[1].legend(fontsize=8)

    # Right: collapse D * dt^2 / h^2
    for c, dt in zip(cols, dts):
        ax[2].semilogx(h2, D[dt] * dt**2 / h2, "o-", color=c, label=rf"$\Delta t={dt}$")
    ax[2].set_xticks(h2); ax[2].set_xticklabels([sci(v) for v in h2], rotation=35)
    ax[2].minorticks_off(); ax[2].invert_xaxis()
    ax[2].set_xlabel(r"$\Delta x^2$  (refinement $\rightarrow$)"); ax[2].set_ylabel(r"$D\,\Delta t^2/h^2$")
    ax[2].set_title(r"Collapse: $D\approx C\,h^2/\Delta t^2$"); ax[2].grid(True, alpha=0.4); ax[2].legend(fontsize=8)

    fig.savefig(r"Numerical Analysis\Mini-Project-Part2\fig_convergence_fixed_dt_grid.pdf", dpi=150)
    plt.show()