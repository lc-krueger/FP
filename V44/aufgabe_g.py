import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
from scipy.optimize import curve_fit # type: ignore

a_refl, I_refl = np.genfromtxt("data/reflektivitaet.uxd", unpack=True, comments=";")
a_diff, I_diff = np.genfromtxt("data/diffuser_scan.uxd", unpack=True, comments=";")

# Werte aus Aufgabe a), c) und d) hier eintragen
I_max = 9.7e5
alpha_g = 0.6876
d_kiessig = 87e-9   # [m]

lam = 1.5406e-10
beta_ps = 5.0e-9
beta_si = 1.73e-7

# Wahre Reflektivität & Geometriefaktor
R_true = (I_refl - I_diff) / (5 * I_max)
G = np.ones_like(a_refl)
mask_g = (a_refl > 0) & (a_refl < alpha_g)
G[mask_g] = np.sin(np.deg2rad(a_refl[mask_g])) / np.sin(np.deg2rad(alpha_g))
R_corr = np.where(a_refl > 0, R_true / G, R_true)

# Parratt-Algorithmus (Luft / Polystyrol / Silizium) mit Rauigkeit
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

# Fit-Bereich (Rauschen am Ende ggf. abschneiden)
mask_fit = (a_refl >= 0.12) & (a_refl <= 2.0) & (R_corr > 0)

# Startwerte: [delta_ps*1e6, delta_si*1e6, sigma_ps [nm], sigma_si [nm], d_ps [nm]]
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

print(f"delta_PS  = ({params[0]:.3f} +- {err[0]:.3f})e-6")
print(f"delta_Si  = ({params[1]:.3f} +- {err[1]:.3f})e-6")
print(f"sigma_PS  = ({sigma_ps:.3f} +- {err[2]:.3f}) nm")
print(f"sigma_Si  = ({sigma_si:.3f} +- {err[3]:.3f}) nm")
print(f"d_Parratt = ({d_parratt:.2f} +- {err[4]:.2f}) nm  (Kiessig: {d_kiessig*1e9:.2f} nm)")
print(f"alpha_c,PS = {ac_ps:.4f} deg   |   alpha_c,Si = {ac_si:.4f} deg")

# Plot
R_fit = parratt(a_refl, *params)
plt.semilogy(a_refl[R_corr > 0], R_corr[R_corr > 0], "x", color="crimson", ms=2.5, label="Messdaten (korrigiert)")
plt.semilogy(a_refl, R_fit, "-", color="blue", label="Parratt-Fit")
plt.axvline(ac_ps, color="gray", linestyle=":", label=rf"$\alpha_{{c,\mathrm{{PS}}}} = {ac_ps:.3f}^\circ$")
plt.axvline(ac_si, color="black", linestyle="--", label=rf"$\alpha_{{c,\mathrm{{Si}}}} = {ac_si:.3f}^\circ$")

plt.xlabel(r"$\alpha_i$ / $^\circ$")
plt.ylabel(r"$R$")
plt.ylim(1e-8, 5)
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig("plots/parratt_fit.pdf")