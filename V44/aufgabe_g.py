import numpy as np  # type: ignore
import matplotlib.pyplot as plt  # type: ignore
from scipy.optimize import curve_fit  # type: ignore

a_refl, I_refl = np.genfromtxt("data/reflektivitaet.uxd", unpack=True, skip_header=56)
a_diff, I_diff = np.genfromtxt("data/diffuser_scan.uxd", unpack=True, skip_header=56)

# Werte aus Aufgabe a), c) und d)
I_max = 2.846e5
alpha_g = 0.4584
d_kiessig = 60.88e-9   # [m]

lam = 1.5406e-10
beta_ps = 5.0e-9
beta_si = 1.73e-7

R_true = (I_refl - I_diff) / (5 * I_max)
G = np.ones_like(a_refl)
mask_g = (a_refl > 0) & (a_refl < alpha_g)
G[mask_g] = np.sin(np.deg2rad(a_refl[mask_g])) / np.sin(np.deg2rad(alpha_g))
R_corr = np.where(a_refl > 0, R_true / G, R_true)


def parratt(a_deg, d_ps_e6, d_si_e6, s_ps_nm, s_si_nm, thick_nm):
    delta_ps = d_ps_e6 * 1e-6
    delta_si = d_si_e6 * 1e-6
    sigma_ps = s_ps_nm * 1e-9
    sigma_si = s_si_nm * 1e-9
    d_ps = thick_nm * 1e-9

    a = np.deg2rad(np.maximum(a_deg, 1e-9))
    k0 = 2 * np.pi / lam
    n1 = 1.0
    n2 = 1.0 - delta_ps + 1j * beta_ps
    n3 = 1.0 - delta_si + 1j * beta_si

    kz1 = k0 * np.sqrt(n1**2 - np.cos(a)**2 + 0j)
    kz2 = k0 * np.sqrt(n2**2 - np.cos(a)**2 + 0j)
    kz3 = k0 * np.sqrt(n3**2 - np.cos(a)**2 + 0j)

    r12 = (kz1 - kz2) / (kz1 + kz2) * np.exp(-2 * kz1 * kz2 * sigma_ps**2)
    r23 = (kz2 - kz3) / (kz2 + kz3) * np.exp(-2 * kz2 * kz3 * sigma_si**2)

    X2 = r23 * np.exp(2j * kz2 * d_ps)
    X1 = (r12 + X2) / (1 + r12 * X2)
    return np.abs(X1)**2


def log_parratt(a_deg, d_ps_e6, d_si_e6, s_ps_nm, s_si_nm, thick_nm):
    return np.log10(np.maximum(parratt(a_deg, d_ps_e6, d_si_e6, s_ps_nm, s_si_nm, thick_nm), 1e-15))


mask_fit = (a_refl >= 0.12) & (a_refl <= 2.0) & (R_corr > 0)

p0 = [3.5, 7.6, 0.6, 0.5, d_kiessig * 1e9]
bounds = ([0.5, 3.0, 0.0, 0.0, 10.0], [10.0, 15.0, 5.0, 5.0, 200.0])

params, cov = curve_fit(log_parratt, a_refl[mask_fit], np.log10(R_corr[mask_fit]),
                        p0=p0, bounds=bounds, maxfev=20000)
err = np.sqrt(np.diag(cov))

delta_ps, delta_si = params[0] * 1e-6, params[1] * 1e-6
sigma_ps, sigma_si = params[2], params[3]   # in nm
d_parratt = params[4]                       # in nm

ac_ps = np.rad2deg(np.sqrt(2 * delta_ps))
ac_si = np.rad2deg(np.sqrt(2 * delta_si))

print(f"delta_PS   = ({params[0]:.3f} +- {err[0]:.3f})e-6")
print(f"delta_Si   = ({params[1]:.3f} +- {err[1]:.3f})e-6")
print(f"sigma_PS   = ({sigma_ps:.3f} +- {err[2]:.3f}) nm")
print(f"sigma_Si   = ({sigma_si:.3f} +- {err[3]:.3f}) nm")
print(f"d_Parratt  = ({d_parratt:.2f} +- {err[4]:.2f}) nm  (Kiessig: {d_kiessig*1e9:.2f} nm)")
print(f"alpha_c,PS = {ac_ps:.4f} deg   |   alpha_c,Si = {ac_si:.4f} deg")

R_fit = parratt(a_refl, *params)
plt.figure(figsize=(8, 4.8))
plt.semilogy(a_refl[R_corr > 0], R_corr[R_corr > 0], "x", color="crimson", ms=2.5, label="Messdaten")
plt.semilogy(a_refl, R_fit, "-", color="blue", label="Parratt-Fit")
plt.axvline(ac_ps, color="gray", linestyle=":", linewidth=0.8, alpha=0.8, zorder=1,
            label=rf"$\alpha_{{c,\mathrm{{PS}}}} = {ac_ps:.3f}^\circ$")
plt.axvline(ac_si, color="black", linestyle="--", linewidth=0.8, alpha=0.8, zorder=1,
            label=rf"$\alpha_{{c,\mathrm{{Si}}}} = {ac_si:.3f}^\circ$")
plt.xlabel(r"$\alpha_i$ / $^\circ$")
plt.ylabel(r"$R$")
plt.xlim(0, 2.5)
plt.ylim(1e-8, 5)
plt.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
plt.legend()
plt.tight_layout()
plt.savefig("plots/parratt_fit.pdf")
plt.close()

fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
axes = axes.flatten()

variationen = [
    (4, [0.9, 1.0, 1.1], r"Schichtdicke $d$",
     lambda f: rf"$d = {f * d_parratt:.1f}\,\mathrm{{nm}}$"),
    (0, [0.7, 1.0, 1.3], r"Dispersion $\delta_{\mathrm{PS}}$",
     lambda f: rf"$\delta_{{\mathrm{{PS}}}} = {f * params[0]:.2f}\cdot 10^{{-6}}$"),
    (2, [0.5, 1.0, 1.5], r"Rauigkeit $\sigma_{\mathrm{PS}}$",
     lambda f: rf"$\sigma_{{\mathrm{{PS}}}} = {f * sigma_ps:.2f}\,\mathrm{{nm}}$"),
    (3, [0.5, 1.0, 1.5], r"Rauigkeit $\sigma_{\mathrm{Si}}$",
     lambda f: rf"$\sigma_{{\mathrm{{Si}}}} = {f * sigma_si:.2f}\,\mathrm{{nm}}$"),
]

farben = ["tab:orange", "blue", "tab:green"]

for ax, (idx, faktoren, titel, label_fn) in zip(axes, variationen):
    for f, farbe in zip(faktoren, farben):
        p_var = params.copy()
        p_var[idx] *= f
        lw = 1.5 if f == 1.0 else 1.1
        ls = "-" if f == 1.0 else "--"
        ax.semilogy(a_refl, parratt(a_refl, *p_var), color=farbe,
                    linestyle=ls, linewidth=lw, label=label_fn(f))
    ax.set_title(titel)
    ax.set_xlabel(r"$\alpha_i$ / $^\circ$")
    ax.set_ylabel(r"$R$")
    ax.set_xlim(0, 2.0)
    ax.set_ylim(1e-8, 5)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("plots/parratt_sensitivitaet.pdf")
plt.close()