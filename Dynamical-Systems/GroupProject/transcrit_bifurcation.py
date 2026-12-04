import numpy as np
import matplotlib.pyplot as plt

# Normal form: zdot = g*z + z**2
# Equilibria: z = 0 and z = -g
# Stability: slope g + 2z  (negative = stable, positive = unstable)

plt.figure(figsize=(12, 6.5))


plt.subplot(1, 2, 1)
g_neg = np.linspace(-1, 0, 100)
g_pos = np.linspace(0, 1, 100)

plt.plot(g_neg, 0 * g_neg, "b-",  label="stable")
plt.plot(g_pos, 0 * g_pos, "r--", label="unstable")
plt.plot(g_neg, -g_neg,    "r--")
plt.plot(g_pos, -g_pos,    "b-")

plt.xlabel("g")
plt.ylabel("z (equilibria)")
plt.title("Transcritical bifurcation")
plt.legend()


z = np.linspace(-1, 1, 200)
g_values = [-0.5, 0, 0.5]
positions = [2, 4, 6]            

for g, pos in zip(g_values, positions):
    plt.subplot(3, 2, pos)
    plt.plot(z, g * z + z**2, "k")
    plt.axhline(0, color="gray")

    for z_eq in [0, -g]:
        slope = g + 2 * z_eq
        if slope < 0:
            plt.plot(z_eq, 0, "bo")                          
        else:
            plt.plot(z_eq, 0, "o", color="r", mfc="white")   

    plt.title(f"g = {g}", fontsize=10)
    plt.ylabel("zdot")
    plt.xlabel("z")
plt.tight_layout()
plt.show()
