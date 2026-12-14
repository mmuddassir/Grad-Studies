import numpy as np
import matplotlib.pyplot as plt


def chebyshev_nodes(N):
    """Chebyshev-Gauss-Lobatto nodes on [-1, 1] for degree N."""
    j = np.arange(N + 1)
    return np.cos(np.pi * j / N)


def compute_spectral_coeffs(y_nodes):
    """Compute Chebyshev spectral coefficients a_k from nodal values."""
    N = len(y_nodes) - 1
    j = np.arange(N + 1)
    k = np.arange(N + 1)[:, None]

    weights = np.ones(N + 1, dtype=float)
    weights[0] = 0.5
    weights[-1] = 0.5

    cos_matrix = np.cos(k * j * np.pi / N)
    coeffs = (2.0 / N) * (cos_matrix @ (weights * y_nodes))
    return coeffs


def reconstruct_interpolant(xi_eval, coeffs):
    """Reconstruct degree-N Chebyshev interpolant at xi_eval in [-1, 1]."""
    N = len(coeffs) - 1
    xi_clipped = np.clip(xi_eval, -1.0, 1.0)
    theta = np.arccos(xi_clipped)

    interp = np.zeros_like(xi_eval, dtype=float)
    for k in range(N + 1):
        tk = np.cos(k * theta)
        if k == 0 or k == N:
            interp = interp + 0.5 * coeffs[k] * tk
        else:
            interp = interp + coeffs[k] * tk

    return interp


def to_interval(xi, a, b):
    """Map xi in [-1, 1] to x in [a, b]."""
    return 0.5 * (a + b) + 0.5 * (b - a) * xi


def to_reference(x, a, b):
    """Map x in [a, b] to xi in [-1, 1]."""
    return (2.0 * x - (a + b)) / (b - a)


# --- 1. Step function on [0, 2*pi) ---
def f_step(x):
    return np.where(x < np.pi, 1.0, 0.0)


a_f, b_f = 0.0, 2.0 * np.pi
x_fine_f = np.linspace(a_f, b_f, 120)
xi_fine_f = to_reference(x_fine_f, a_f, b_f)

plt.figure(figsize=(7, 4))
plt.scatter(x_fine_f, f_step(x_fine_f), linewidth=1.8, label="Exact $f(x)$",marker=".",color='black')

for N in [3, 15, 51]:
    xi_nodes = chebyshev_nodes(N)
    x_nodes = to_interval(xi_nodes, a_f, b_f)
    y_nodes = f_step(x_nodes)
    coeffs = compute_spectral_coeffs(y_nodes)
    y_interp = reconstruct_interpolant(xi_fine_f, coeffs)
    plt.plot(x_fine_f, y_interp, linewidth=1.3, label=f"Chebyshev $N={N}$")

plt.title("Chebyshev Spectral Interpolant: Step Function $f(x)$")
plt.xlabel("$x$")
plt.ylabel("$f(x)$")
plt.ylim(-0.25, 1.25)
plt.legend()
plt.tight_layout()
plt.savefig("Math-Modelling\cheb_1.pdf")


# --- 2. Runge function on [-1, 1] ---
def g_runge(x):
    return 1.0 / (1.0 + 16.0 * x**2)


a_g, b_g = -1.0, 1.0
x_fine_g = np.linspace(a_g, b_g, 100)
xi_fine_g = to_reference(x_fine_g, a_g, b_g)

plt.figure(figsize=(7, 4))
plt.scatter(x_fine_g, g_runge(x_fine_g), marker='.',color='black', linewidth=1.8, label="Exact $g(x)$")

for N in [6, 12, 20]:
    xi_nodes = chebyshev_nodes(N)
    x_nodes = to_interval(xi_nodes, a_g, b_g)
    y_nodes = g_runge(x_nodes)
    coeffs = compute_spectral_coeffs(y_nodes)
    y_interp = reconstruct_interpolant(xi_fine_g, coeffs)
    plt.plot(x_fine_g, y_interp, linewidth=1.3, label=f"Chebyshev $N={N}$")

plt.title("Chebyshev Spectral Interpolant: Runge Function $g(x)$")
plt.xlabel("$x$")
plt.ylabel("$g(x)$")
plt.legend()
plt.tight_layout()
plt.savefig("Math-Modelling\cheb_2.pdf")