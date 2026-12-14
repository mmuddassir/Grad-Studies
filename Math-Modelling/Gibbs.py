import matplotlib.pyplot as plt
import numpy as np


def f_exact(x):
    """Step function: 1 on [0, pi) and 0 on [pi, 2*pi)."""
    values = np.zeros_like(x, dtype=float)
    values[x < np.pi] = 1.0
    return values


def fourier_approx(x, num_terms):
    """
    Truncated Fourier series for f(x):
    S(x) = 1/2 + (2/pi) * sum_{m=0}^{num_terms-1} sin((2m+1)*x) / (2m+1)
    """
    approx = 0.5 * np.ones_like(x, dtype=float)
    for m in range(num_terms):
        k = 2 * m + 1
        approx = approx + (2.0 / np.pi) * np.sin(k * x) / k
    return approx


# Grid on [0, 2*pi)
x = np.linspace(0.0, 2.0 * np.pi, 2000, endpoint=False)
y_exact = f_exact(x)

# Compare different numbers of sine terms
term_counts = [3, 15, 51]

plt.figure(figsize=(8, 5))
plt.step(x, y_exact, where="post", label="Exact f(x)", color="black", linewidth=2,zorder=3)

for count in term_counts:
    y_approx = fourier_approx(x, count)
    plt.plot(x, y_approx, label=f"{count} odd-harmonic terms")

plt.title("Gibbs Phenomenon with Truncated Fourier Series")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.xlim(0.0, 2.0 * np.pi)
plt.ylim(-0.25, 1.35)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("Math-Modelling\gibbs.pdf")