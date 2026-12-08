import numpy as np
import matplotlib.pyplot as plt

f = np.array([60, 400, 500, 600, 700, 800, 900, 1000,
              10000, 20000, 100000])
R = np.array([0.1505, 0.1361, 0.1360, 0.1692, 0.1733, 0.1730,
              0.1623, 0.1513, 0.1454, 0.1607, 0.1822])

fig, ax = plt.subplots()

ax.semilogx(
    f, R,
    linestyle="none",
    marker="x",
    markersize=7,
    label="Widerstandsbelag R"
)

ax.set_xlabel(r"$f$ / Hz")
ax.set_ylabel(r"$R$ / $\Omega$")
ax.set_xlim(left=50)
ax.grid(True, which="both")
ax.legend()
fig.tight_layout()
plt.savefig("widerstandsbelag.png", dpi=300, bbox_inches="tight")
plt.show()