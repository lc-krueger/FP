import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore

alpha_refl, I_refl = np.genfromtxt("data/reflektivitaet.uxd", unpack=True, comments=";")
alpha_diff, I_diff = np.genfromtxt("data/diffuser_scan.uxd", unpack=True, comments=";")

# I_max aus Aufgabe a) hier eintragen (Faktor 5 wegen 5s vs 1s Messzeit)
I_max = 9.7e5
norm = 5 * I_max

R_refl = I_refl / norm
R_diff = I_diff / norm
R_true = R_refl - R_diff

# Exakte Fresnel-Reflektivität für ideal glattes Silizium (keine Näherung)
lam = 1.5406e-10
k0 = 2 * np.pi / lam
n1 = 1.0
n2 = 1.0 - 7.6e-6 + 1.73e-7j

a_rad = np.deg2rad(np.maximum(alpha_refl, 1e-9))
kz1 = k0 * np.sqrt(n1**2 - np.cos(a_rad)**2 + 0j)
kz2 = k0 * np.sqrt(n2**2 - np.cos(a_rad)**2 + 0j)
R_fresnel = np.abs((kz1 - kz2) / (kz1 + kz2)) ** 2

# Plot 1: Reflektivitätsscan und diffuser Scan
plt.figure()
plt.semilogy(alpha_refl, R_refl, "-", color="blue", label="Reflektivitätsscan")
plt.semilogy(alpha_diff, R_diff, "-", color="crimson", label="Diffuser Scan")
plt.xlabel(r"$\alpha_i$ / $^\circ$")
plt.ylabel(r"$R$")
plt.ylim(1e-8, 5)
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig("plots/reflektivitaet_roh_diff.pdf")

# Plot 2: Wahre Reflektivität und exakte Fresnel-Kurve (Si)
plt.figure()
plt.semilogy(alpha_refl, R_true, "-", color="blue", label="Wahre Reflektivität")
plt.semilogy(alpha_refl, R_fresnel, "--", color="crimson", label="Fresnel-Reflektivität (Si)")
plt.xlabel(r"$\alpha_i$ / $^\circ$")
plt.ylabel(r"$R$")
plt.ylim(1e-8, 5)
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig("plots/reflektivitaet_fresnel.pdf")