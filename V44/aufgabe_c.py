import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore

z, I_z = np.genfromtxt("data/z_scan_1.uxd", unpack=True, comments=";")
a_rock, I_rock = np.genfromtxt("data/rockingscan_0.uxd", unpack=True, comments=";")
a_refl, I_refl = np.genfromtxt("data/reflektivitaet.uxd", unpack=True, comments=";")
a_diff, I_diff = np.genfromtxt("data/diffuser_scan.uxd", unpack=True, comments=";")

# Parameter aus Aufgabe a) & Labor (im Labor anpassen!)
I_max = 9.7e5
D = 20.0  # Probenlänge in mm

# 1. Z-Scan -> Strahlbreite d0 (nach erstem Plot ggf. Grenzen anpassen)
z_start = -0.10
z_end = 0.14
d0 = abs(z_end - z_start)

# 2. Rockingscan -> Geometriewinkel alpha_g (nach erstem Plot ggf. anpassen)
alpha_g_mess = 0.68
alpha_g_theo = np.rad2deg(np.arcsin(d0 / D))
rel_abw = abs(alpha_g_mess - alpha_g_theo) / alpha_g_theo * 100

print(f"Strahlbreite d0      = {d0:.3f} mm")
print(f"alpha_g (Rocking)    = {alpha_g_mess:.3f} deg")
print(f"alpha_g (Theorie)    = {alpha_g_theo:.4f} deg")
print(f"Relative Abweichung  = {rel_abw:.2f} %")

# 3. Geometriefaktor G und Korrektur
R_true = (I_refl - I_diff) / (5 * I_max)

G = np.ones_like(a_refl)
mask = (a_refl > 0) & (a_refl < alpha_g_theo)
G[mask] = np.sin(np.deg2rad(a_refl[mask])) / np.sin(np.deg2rad(alpha_g_theo))
R_corr = np.where(a_refl > 0, R_true / G, R_true)

# Plot 1: Z-Scan
plt.figure()
plt.plot(z, I_z, "x", color="crimson", label="Messdaten")
plt.axvline(z_start, color="blue", linestyle="--", label="Strahlgrenzen")
plt.axvline(z_end, color="blue", linestyle="--")
plt.xlabel(r"$z$ / mm")
plt.ylabel(r"$I$ / Hits/s")
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig("plots/z_scan.pdf")

# Plot 2: Rockingscan
plt.figure()
plt.plot(a_rock, I_rock, "x", color="crimson", label="Messdaten")
plt.axvline(-alpha_g_mess, color="blue", linestyle="--", label="Geometriewinkel")
plt.axvline(alpha_g_mess, color="blue", linestyle="--")
plt.xlabel(r"$\alpha_i$ / $^\circ$")
plt.ylabel(r"$I$ / Hits/s")
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig("plots/rockingscan.pdf")

# Plot 3: Geometriekorrigierte Reflektivität
plt.figure()
plt.semilogy(a_refl, R_true, "-", color="gray", label="Unkorrigiert")
plt.semilogy(a_refl, R_corr, "-", color="blue", label="Geometriekorrigiert")
plt.axvline(alpha_g_theo, color="crimson", linestyle="--", label=r"$\alpha_g$")
plt.xlabel(r"$\alpha_i$ / $^\circ$")
plt.ylabel(r"$R$")
plt.ylim(1e-8, 5)
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig("plots/reflektivitaet_geometrie.pdf")