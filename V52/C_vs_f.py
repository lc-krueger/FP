import numpy as np
import matplotlib.pyplot as plt

f = np.array([400, 500, 600, 700, 800, 900, 1000, 10000, 20000, 100000])
C = np.array([153.66, 153.68, 153.66, 153.67, 153.67,
              153.65, 154.14, 154.07, 153.58, 153.97])

fig, ax = plt.subplots()

ax.semilogx(
    f, C,
    linestyle="none",
    marker="x",
    markersize=7,
    label="Kapazitätsbelag C"
)

ax.set_xlabel(r"$f$ / Hz")
ax.set_ylabel(r"$C$ / pF")
ax.set_xlim(left=350)
ax.grid(True, which="both")
ax.legend()
fig.tight_layout()

plt.savefig("kapazitaetsbelag.png", dpi=300, bbox_inches="tight")
plt.show()