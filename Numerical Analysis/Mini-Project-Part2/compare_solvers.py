
import numpy as np
import matplotlib.pyplot as plt

import Assignment2 as fd           # finite-difference solver
import greenfuncsolver as gf       # Green's-function solver


# ADDED: vectorised build_matrix -------------------------------------------
# gf.build_matrix fills G with a double Python loop (n^2 calls), which is far
# too slow for n >= 1000. This builds the same A = G W in one shot, then
# replaces gf.build_matrix so gf.solve_pde uses it. No other change to gf.
def fast_build_matrix(x, dt, green_func):
    h = x[1] - x[0]
    weights = np.full(len(x), h)
    weights[0] = weights[-1] = h / 2
    X, Y = np.meshgrid(x, x, indexing="ij")      # X[i,j] = x_i, Y[i,j] = y_j
    return green_func(X, Y, d=dt) * weights[np.newaxis, :]

gf.build_matrix = fast_build_matrix


def converge_method(n,dt,tf):
    mu = 3.0
    u_fn = lambda x: 0.5 * np.cos(np.pi * x / 2)      # initial condition


    x = np.linspace(-1, 1, n + 1)


    #Finite Diff solver
    x_fd, t_fd, max_u_fd, u_fd = fd.solve_pde(u_fn(x).copy(), mu, n, dt, tf)

    # Green's-function solver
    x_gf, t_gf, hist_gf = gf.solve_pde(u_fn(x).copy(), mu, n, dt, tf, gf.green_func)
    u_gf = hist_gf[-1]

    diff = u_gf - u_fd
    print(f"mu = {mu}, n = {n}, dt = {dt}, tf = {tf}")
    print(f"max u_FD = {np.max(np.abs(u_fd)):.8f}")
    print(f"max u_Greens = {np.max(np.abs(u_gf)):.8f}")
    print(f"max u_greens - u_fd = {np.max(np.abs(diff)):.3e}")

    return np.max(np.abs(diff))


# CHANGED: the sweep and plot are now under __main__ (so importing this file
# no longer launches a run), and dt / n are chosen so h shrinks faster than dt
# (n x4 each time dt is halved). dt = 0.01 is the last value; tf / dt must be an
# integer. Extend the lists only if you can afford n = 6400 (a 6401 x 6401
# dense matrix, ~330 MB, and a slow time loop).
if __name__ == "__main__":
    tf  = 10
    dts = np.array([0.08, 0.04, 0.02, 0.01])
    ns  = np.array([50, 200, 800, 3200])
    hs  = 2.0 / ns

    diffs = np.array([converge_method(n=n, dt=dt, tf=tf) for n, dt in zip(ns, dts)])

    # Observed orders from the successive error ratios (dt halves each step)
    print("\nObserved order in dt (and in h^2/dt^2 scaling):")
    for k in range(1, len(diffs)):
        print(f"dt {dts[k-1]} -> {dts[k]}: order = {np.log2(diffs[k-1] / diffs[k]):.2f}")

    # ADDED: plot -----------------------------------------------------------
    # x-ticks sit exactly at the values used and are labelled with them.
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)

    # Left: error vs dt (tick labels also show the n used with that dt)
    ax[0].loglog(dts, diffs, "o-", label=r"$\max_x|u_{GF}-u_{FD}|$")
    ax[0].loglog(dts, diffs[0] * (dts / dts[0])**2, "k:", label=r"slope 2 guide")
    ax[0].set_xticks(dts)
    ax[0].set_xticklabels([f"{dt:g}\n($n={n}$)" for dt, n in zip(dts, ns)])
    ax[0].minorticks_off()
    ax[0].invert_xaxis()                      # refinement runs left -> right
    ax[0].set_xlabel(r"$\Delta t$   (with grid size $n$)")
    ax[0].set_ylabel(r"$\max_x\,|u_{GF}-u_{FD}|$ at $t_f$")
    ax[0].set_title(r"Difference vs $\Delta t$")
    ax[0].grid(True, which="major", alpha=0.5)
    ax[0].legend()

    # Right: the same data against dx^2
    h2 = hs**2
    ax[1].loglog(h2, diffs, "o-", label=r"$\max_x|u_{GF}-u_{FD}|$")
    ax[1].set_xticks(h2)
    ax[1].set_xticklabels([rf"${v/10**np.floor(np.log10(v)):.1f}\times10^{{{int(np.floor(np.log10(v)))}}}$"
                           for v in h2])
    ax[1].minorticks_off()
    ax[1].invert_xaxis()
    ax[1].set_xlabel(r"$\Delta x^2$")
    ax[1].set_ylabel(r"$\max_x\,|u_{GF}-u_{FD}|$ at $t_f$")
    ax[1].set_title(r"Difference vs $\Delta x^2$  ($\Delta t$ halved each step)")
    ax[1].grid(True, which="major", alpha=0.5)
    ax[1].legend()

    fig.savefig("relative_convergence_compare.png", dpi=150)
    plt.show()
