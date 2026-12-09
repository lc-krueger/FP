import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
from scipy.signal import find_peaks # type: ignore

a_refl, I_refl = np.genfromtxt("data/reflektivitaet.uxd", unpack=True, comments=";")
a_diff, I_diff = np.genfromtxt("data/diffuser_scan.uxd", unpack=True, comments=";")

# Werte aus Aufgabe a) und c) hier eintragen
I_max = 9.7e5
alpha_g = 0.6876
lam = 1.5406e-10

# Wahre Reflektivität & Geometriefaktor
R_true = (I_refl - I_diff) / (5 * I_max)
G = np.ones_like(a_refl)
mask_g = (a_refl > 0) & (a_refl < alpha_g)
G[mask_g] = np.sin(np.deg2rad(a_refl[mask_g])) / np.sin(np.deg2rad(alpha_g))
R_corr = np.where(a_refl > 0, R_true / G, R_true)

# Kiessig-Minima im gewählten Winkelbereich suchen (bei Bedarf anpassen)
mask_k = (a_refl >= 0.30) & (a_refl <= 1.05) & (R_corr > 0)
a_k = a_refl[mask_k]
R_k = R_corr[mask_k]

idx, _ = find_peaks(-np.log10(R_k), prominence=0.03, distance=4)
min_a = a_k[idx]
min_R = R_k[idx]

# Mittlerer Abstand und Schichtdicke berechnen
diffs = np.diff(min_a)
da = np.mean(diffs)
dda = np.std(diffs, ddof=1) / np.sqrt(len(diffs))

d = lam / (2 * np.deg2rad(da))
dd = d * (dda / da)

print(f"Anzahl Minima = {len(min_a)}")
print(f"Delta alpha   = ({da:.5f} +- {dda:.5f}) deg")
print(f"Schichtdicke  = ({d*1e9:.2f} +- {dd*1e9:.2f}) nm")

# Plot
plt.semilogy(a_refl[R_corr > 0], R_corr[R_corr > 0], "-", color="blue", label="Geometriekorrigierte Reflektivität")
plt.semilogy(min_a, min_R, "x", color="crimson", label="Minima")
plt.xlim(0.15, 1.4)
plt.ylim(1e-6, 2)
plt.xlabel(r"$\alpha_i$ / $^\circ$")
plt.ylabel(r"$R$")
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig("plots/kiessig_minima.pdf")