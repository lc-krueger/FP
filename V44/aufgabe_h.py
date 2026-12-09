import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
from scipy.special import erf # type: ignore

# Fit-Parameter aus Aufgabe g) hier eintragen
delta_ps = 3.5e-6
delta_si = 7.6e-6
sigma_ps = 0.6e-9   # [m]
sigma_si = 0.5e-9   # [m]
d_ps = 86.0e-9      # [m]

lam = 1.5406e-10
beta_ps = 5.0e-9
beta_si = 1.73e-7

def parratt(a_deg, dps, dsi, sps, ssi, d):
    a = np.deg2rad(np.maximum(a_deg, 1e-9))
    k0 = 2 * np.pi / lam
    n1 = 1.0
    n2 = 1.0 - dps + 1j * beta_ps
    n3 = 1.0 - dsi + 1j * beta_si

    kz1 = k0 * np.sqrt(n1**2 - np.cos(a)**2 + 0j)
    kz2 = k0 * np.sqrt(n2**2 - np.cos(a)**2 + 0j)
    kz3 = k0 * np.sqrt(n3**2 - np.cos(a)**2 + 0j)

    r12 = (kz1 - kz2) / (kz1 + kz2) * np.exp(-2 * kz1 * kz2 * sps**2)
    r23 = (kz2 - kz3) / (kz2 + kz3) * np.exp(-2 * kz2 * kz3 * ssi**2)

    X2 = r23 * np.exp(2j * kz2 * d)
    X1 = (r12 + X2) / (1 + r12 * X2)
    return np.abs(X1)**2

def profil(z_nm, dps, dsi, s1_nm, s2_nm, d_nm):
    s1 = max(s1_nm, 1e-6)
    s2 = max(s2_nm, 1e-6)
    step1 = 0.5 * (1 + erf(z_nm / (np.sqrt(2) * s1)))
    step2 = 0.5 * (1 + erf((z_nm - d_nm) / (np.sqrt(2) * s2)))
    return dps * step1 + (dsi - dps) * step2

alpha = np.linspace(0.05, 2.0, 800)
base = [delta_ps, delta_si, sigma_ps, sigma_si, d_ps]
R_base = parratt(alpha, *base)

# 1. Sensitivität (+10 % Änderung jedes Parameters)
namen = ["delta_PS", "delta_Si", "sigma_PS", "sigma_Si", "d_PS"]
for i, name in enumerate(namen):
    p = list(base)
    p[i] *= 1.1
    diff = np.log10(np.maximum(parratt(alpha, *p), 1e-15)) - np.log10(np.maximum(R_base, 1e-15))
    print(f"{name:10s}: RMS Delta(log10 R) = {np.sqrt(np.mean(diff**2)):.4f}")

# 2. Plot 1: 2x2-Sensitivitätsplot
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)

# Schichtdicke d_PS
axes[0, 0].semilogy(alpha, parratt(alpha, delta_ps, delta_si, sigma_ps, sigma_si, 0.85 * d_ps), color="gray", label=r"$0.85\,d$")
axes[0, 0].semilogy(alpha, R_base, color="blue", label=r"$1.0\,d$ (Fit)")
axes[0, 0].semilogy(alpha, parratt(alpha, delta_ps, delta_si, sigma_ps, sigma_si, 1.15 * d_ps), color="crimson", label=r"$1.15\,d$")
axes[0, 0].set_title(r"Schichtdicke $d_{\mathrm{PS}}$")

# Dispersion delta_PS
axes[0, 1].semilogy(alpha, parratt(alpha, 0.6 * delta_ps, delta_si, sigma_ps, sigma_si, d_ps), color="gray", label=r"$0.6\,\delta_{\mathrm{PS}}$")
axes[0, 1].semilogy(alpha, R_base, color="blue", label=r"$1.0\,\delta_{\mathrm{PS}}$ (Fit)")
axes[0, 1].semilogy(alpha, parratt(alpha, 1.4 * delta_ps, delta_si, sigma_ps, sigma_si, d_ps), color="crimson", label=r"$1.4\,\delta_{\mathrm{PS}}$")
axes[0, 1].set_title(r"Dispersion $\delta_{\mathrm{PS}}$")

# Rauigkeit Luft/PS
axes[1, 0].semilogy(alpha, parratt(alpha, delta_ps, delta_si, 0.0, sigma_si, d_ps), color="gray", label="0 nm")
axes[1, 0].semilogy(alpha, R_base, color="blue", label=r"$1.0\,\sigma_{\mathrm{PS}}$ (Fit)")
axes[1, 0].semilogy(alpha, parratt(alpha, delta_ps, delta_si, 2.5 * sigma_ps, sigma_si, d_ps), color="crimson", label=r"$2.5\,\sigma_{\mathrm{PS}}$")
axes[1, 0].set_title(r"Rauigkeit Luft/PS $\sigma_{\mathrm{PS}}$")

# Rauigkeit PS/Si
axes[1, 1].semilogy(alpha, parratt(alpha, delta_ps, delta_si, sigma_ps, 0.0, d_ps), color="gray", label="0 nm")
axes[1, 1].semilogy(alpha, R_base, color="blue", label=r"$1.0\,\sigma_{\mathrm{Si}}$ (Fit)")
axes[1, 1].semilogy(alpha, parratt(alpha, delta_ps, delta_si, sigma_ps, 2.5 * sigma_si, d_ps), color="crimson", label=r"$2.5\,\sigma_{\mathrm{Si}}$")
axes[1, 1].set_title(r"Rauigkeit PS/Si $\sigma_{\mathrm{Si}}$")

for ax in axes.flat:
    ax.set_ylim(1e-8, 2)
    ax.grid()
    ax.legend(fontsize=8)

axes[1, 0].set_xlabel(r"$\alpha_i$ / $^\circ$")
axes[1, 1].set_xlabel(r"$\alpha_i$ / $^\circ$")
axes[0, 0].set_ylabel(r"$R$")
axes[1, 0].set_ylabel(r"$R$")
plt.tight_layout()
plt.savefig("plots/parratt_sensitivitaet.pdf")

# 3. Plot 2: Dispersionsprofil delta(z)
d_nm = d_ps * 1e9
s1_nm = sigma_ps * 1e9
s2_nm = sigma_si * 1e9
z = np.linspace(-10, d_nm + 20, 1000)

plt.figure()
plt.plot(z, profil(z, delta_ps, delta_si, 0, 0, d_nm) * 1e6, "--", color="gray", label="Ideal glatt")
plt.plot(z, profil(z, delta_ps, delta_si, s1_nm, s2_nm, d_nm) * 1e6, "-", color="blue", label="Parratt-Fit")
plt.plot(z, profil(z, delta_ps, delta_si, 4 * s1_nm, 4 * s2_nm, d_nm) * 1e6, ":", color="crimson", label="Erhöhte Rauigkeit")
plt.xlabel(r"$z$ / nm")
plt.ylabel(r"$\delta(z)$ / $10^{-6}$")
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig("plots/dispersionsprofil.pdf")