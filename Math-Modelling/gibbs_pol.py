import numpy as np
import matplotlib.pyplot as plt


def step_function(x):
    """Exact piecewise step function on [0, 2*pi)."""
    return np.where(x < np.pi, 1.0, 0.0)


def chebyshev_nodes_interval(n, a=0.0, b=2.0 * np.pi):
    """n+1 Chebyshev-Gauss-Lobatto nodes mapped from [-1, 1] to [a, b]."""
    j = np.arange(n + 1)
    xi = np.cos(np.pi * j / n)
    return 0.5 * (a + b) + 0.5 * (b - a) * xi


def barycentric_weights(nodes):
    """Compute barycentric weights w_j = 1 / prod_{k != j} (x_j - x_k)."""
    n = len(nodes)
    w = np.ones(n)
    for j in range(n):
        diff = nodes[j] - np.delete(nodes, j)
        w[j] = 1.0 / np.prod(diff)
    return w


def lagrange_eval(x_eval, nodes, values, weights):
    """Evaluate the Lagrange interpolating polynomial at points x_eval."""
    result = np.zeros_like(x_eval, dtype=float)
    for idx, x in enumerate(x_eval):
        # Check if x hits an interpolation node directly
        exact_match = np.isclose(x, nodes, atol=1e-14)
        if np.any(exact_match):
            result[idx] = values[exact_match][0]
        else:
            terms = weights / (x - nodes)
            result[idx] = np.sum(terms * values) / np.sum(terms)
    return result


# Fine grid for plotting
x_fine = np.linspace(0.0, 2.0 * np.pi, 1500)
f_exact = step_function(x_fine)

degrees = [10, 30, 80]

plt.figure(figsize=(8, 4.5))
plt.plot(x_fine, f_exact, "k--", linewidth=1.8, label="Exact $f(x)$")

for n in degrees:
    nodes = chebyshev_nodes_interval(n, 0.0, 2.0 * np.pi)
    values = step_function(nodes)
    weights = barycentric_weights(nodes)
    p_n = lagrange_eval(x_fine, nodes, values, weights)

    overshoot = (np.max(p_n) - 1.0) * 100.0
    print(f"Degree n = {n:2d} | Peak overshoot = {overshoot:.2f}%")
    plt.plot(x_fine, p_n, linewidth=1.3, label=f"Lagrange $p_{{{n}}}(x)$ (Chebyshev)")

plt.axvline(np.pi, color="gray", linestyle=":", alpha=0.7)
plt.title("Polynomial Gibbs Phenomenon: Lagrange Interpolation of Step Function")
plt.xlabel("$x$")
plt.ylabel("$p_n(x)$")
plt.ylim(-0.25, 1.25)
plt.legend(loc="upper right")

plt.tight_layout()
plt.show()