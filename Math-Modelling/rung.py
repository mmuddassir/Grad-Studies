import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import barycentric_interpolate


def g_exact(x):
    """Runge test function: g(x) = 1 / (1 + 16*x^2)."""
    return 1.0 / (1.0 + 16.0 * x**2)


# Dense evaluation grid on [-1, 1]
x_fine = np.linspace(-1.0, 1.0, 1000)
y_fine = g_exact(x_fine)

# Polynomial degrees n (using n + 1 equally spaced nodes)
degrees = [6, 12, 20]

plt.figure(figsize=(8, 5))
plt.plot(x_fine, y_fine, label="Exact g(x)", color="black", linewidth=2)

for n in degrees:
    # Equally spaced nodes: x_i = -1 + 2*i/n for i = 0, ..., n
    x_nodes = np.linspace(-1.0, 1.0, n + 1)
    y_nodes = g_exact(x_nodes)

    # Built-in barycentric Lagrange interpolation
    p_fine = barycentric_interpolate(x_nodes, y_nodes, x_fine)
    plt.plot(x_fine, p_fine, label=f"Degree n = {n}")

plt.title("Runge Phenomenon on Equally Spaced Nodes")
plt.xlabel("x")
plt.ylabel("g(x)")
plt.xlim(-1.0, 1.0)
plt.ylim(-0.5, 1.3)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(r"Math-Modelling\runge.pdf")