import numpy as np
import matplotlib.pyplot as plt

f = np.array([400, 500, 600, 700, 800, 900, 1000, 10000, 20000, 100000])
L = np.array([0.20, 0.30, 0.40, 0.40, 0.40, 0.50, 0.50, 0.51, 0.48, 0.45])

fig, ax = plt.subplots()

ax.semilogx(
    f, L,
    linestyle="none",
    marker="x",
    markersize=7,
    label="Induktivitätsbelag L"
)

ax.set_xlabel(r"$f$ / Hz")
ax.set_ylabel(r"$L$ / $\mu\mathrm{H}$")
ax.set_xlim(left=350)
ax.grid(True, which="both")
ax.legend()
fig.tight_layout()

plt.savefig("induktivitaetsbelag.png", dpi=300, bbox_inches="tight")
plt.show()