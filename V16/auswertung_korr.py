import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy import constants

# 1. STRAHLUNGSPROFIL UND WINKELKALIBRIERUNG
theta_prof = np.array([-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5,
                       2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0])
N_prof = np.array([1157, 1119, 1192, 1114, 1110, 1113, 1145, 1113, 1120,
                   1123, 1135, 1186, 1132, 1152, 1117, 1125, 1118, 1163])
t_prof = np.array([1000, 210, 140, 103, 81, 69, 63, 62, 60,
                   60, 66, 65, 69, 75, 90, 120, 275, 2080])

R_prof = N_prof / t_prof
dR_prof = np.sqrt(N_prof) / t_prof

idx_max = np.argmax(R_prof)  # bei Theta = 2.0 deg
R0 = R_prof[idx_max]
dR0 = dR_prof[idx_max]

def gauss(x, A, mu, sigma):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

popt_g, pcov_g = curve_fit(gauss, theta_prof, R_prof, p0=[19.0, 2.0, 2.0],
                           sigma=dR_prof, absolute_sigma=True)
perr_g = np.sqrt(np.diag(pcov_g))
A_fit, mu_fit, sigma_fit = popt_g
dA_fit, dmu_fit, dsigma_fit = perr_g

print("1. STRAHLUNGSPROFIL (GAUSS-FIT)")
print(f"A         = ({A_fit:.3f} +/- {dA_fit:.3f}) 1/s")
print(f"Theta_max = ({mu_fit:.3f} +/- {dmu_fit:.3f}) deg")
print(f"sigma     = ({sigma_fit:.3f} +/- {dsigma_fit:.3f}) deg")
print(f"R0 (max)  = ({R0:.3f} +/- {dR0:.3f}) 1/s\n")

x_plot = np.linspace(-3.5, 7.5, 500)
plt.figure(figsize=(8, 5))
plt.errorbar(theta_prof, R_prof, yerr=dR_prof, fmt='o', markersize=4,
             color='tab:blue', ecolor='tab:blue', capsize=2.5, label='Messwerte')
plt.plot(x_plot, gauss(x_plot, *popt_g), '-', color='tab:orange', linewidth=1.8, label='Gauß-Fit')
plt.xlabel(r'Winkel $\Theta$ / $^\circ$')
plt.ylabel(r'Zählrate $R$ / $\mathrm{s}^{-1}$')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('strahlungsprofil.png', dpi=300)
plt.close()

# 2. AKTIVITÄT DER AM-241-QUELLE (ZERFALLSGESETZ)
A0_kBq = 330.0                     # Referenzaktivität Oktober 1994
lam = 5.077e-11                    # 1/s (Zerfallskonstante Am-241)
t_jahre = 32.0                     # Oktober 1994 bis Oktober 2026
t_sec = t_jahre * 365.25 * 24 * 3600

A_t_kBq = A0_kBq * np.exp(-lam * t_sec)

print("2. AKTIVITÄT (ZERFALLSGESETZ)")
print(f"t    = {t_sec:.3e} s ({t_jahre:.0f} Jahre)")
print(f"A(t) = {A_t_kBq:.1f} kBq\n")

# 3. BESTIMMUNG DER FOLIENDICKE (BETHE-BLOCH)
p_ohne = np.array([10.7, 21.3, 33.1, 43.6, 71.2, 104.5, 137.2, 179.3, 206.1, 263.2, 320.2])
U_ohne = np.array([11.4, 11.0, 10.6, 10.6, 9.6, 8.8, 7.6, 6.8, 6.6, 6.4, 6.4])

p_mit = np.array([10.2, 14.9, 34.9, 47.7, 66.4, 90.1, 125.9, 307.8, 716.4])
U_mit = np.array([7.2, 7.0, 7.0, 6.8, 6.8, 6.6, 6.6, 6.4, 6.4])

def linear(p, a, b):
    return a * p + b

popt_o, pcov_o = curve_fit(linear, p_ohne, U_ohne)
perr_o = np.sqrt(np.diag(pcov_o))
a_o, b_o = popt_o
da_o, db_o = perr_o

popt_m, pcov_m = curve_fit(linear, p_mit, U_mit)
perr_m = np.sqrt(np.diag(pcov_m))
a_m, b_m = popt_m
da_m, db_m = perr_m

E_alpha_MeV = 5.486
E_alpha_J = E_alpha_MeV * 1e6 * constants.e

dE_MeV = E_alpha_MeV * (1.0 - b_m / b_o)
ddE_MeV = E_alpha_MeV * np.sqrt((db_m / b_o)**2 + (b_m * db_o / b_o**2)**2)
dE_J = dE_MeV * 1e6 * constants.e
ddE_J = ddE_MeV * 1e6 * constants.e

m_alpha = 6.64e-27                 # kg
m_0 = constants.m_e                # kg (9.109e-31)
e_charge = constants.e
eps_0 = constants.epsilon_0
z_alpha = 2
Z_Au = 79
rho_Au = 19.282e3                  # kg/m^3
M_Au = 196.967e-3                  # kg/mol
N_Au = (rho_Au / M_Au) * constants.N_A
I_Au = 16.0 * (Z_Au ** 0.9) * e_charge  # J

v_alpha = np.sqrt(2.0 * E_alpha_J / m_alpha)

dEdx = (4.0 * np.pi * e_charge**4 * z_alpha**2 * N_Au * Z_Au) / \
       (m_0 * v_alpha**2 * (4.0 * np.pi * eps_0)**2) * \
       np.log(2.0 * m_0 * v_alpha**2 / I_Au)

dx = dE_J / dEdx
ddx = ddE_J / dEdx

print("3. FOLIENDICKE")
print(f"a_ohne = ({a_o:.4f} +/- {da_o:.4f}) V/mbar,  b_ohne = ({b_o:.2f} +/- {db_o:.2f}) V")
print(f"a_mit  = ({a_m:.5f} +/- {da_m:.5f}) V/mbar,  b_mit  = ({b_m:.2f} +/- {db_m:.2f}) V")
print(f"dE     = ({dE_MeV:.2f} +/- {ddE_MeV:.2f}) MeV")
print(f"N_Au   = {N_Au:.3e} 1/m^3")
print(f"dx     = ({dx*1e6:.2f} +/- {ddx*1e6:.2f}) um\n")

plt.figure(figsize=(8, 5))
plt.plot(p_ohne, U_ohne, 'o', markersize=4, color='tab:blue', label='Ohne Folie')
plt.plot(p_ohne, linear(p_ohne, *popt_o), '-', color='tab:blue', linewidth=1.8, label='Fit ohne Folie')
plt.plot(p_mit, U_mit, 'o', markersize=4, color='tab:orange', label='Mit Folie')
plt.plot(p_mit, linear(p_mit, *popt_m), '-', color='tab:orange', linewidth=1.8, label='Fit mit Folie')
plt.xlabel(r'Kammerdruck $p$ / mbar')
plt.ylabel(r'Spannungsimpuls $U$ / V')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('druck_spannung_mit_ohne_folie.png', dpi=300)
plt.close()

# 4. RUTHERFORD-STREUUNG (MIT EXAKTEM RAUMWINKEL)
theta_ruth = np.array([20.0, 15.0, 14.0, 10.0, 9.0, 8.0, 7.0, 6.0])
N_ruth = np.array([72, 136, 120, 1111, 529, 1112, 1107, 1165])
t_ruth = np.array([900, 900, 900, 1810, 630, 750, 550, 400])

R_ruth = N_ruth / t_ruth
dR_ruth = np.sqrt(N_ruth) / t_ruth

d_det = 1.0e-2    # m (Durchmesser)
r_FD = 4.1e-2     # m (Folie zu Detektor)

omega_det = 2.0 * np.pi * (1.0 - r_FD / np.sqrt(r_FD**2 + (d_det / 2.0)**2))

dsigma_exp = R_ruth / (R0 * N_Au * dx * omega_det)
ddsigma_exp = dsigma_exp * np.sqrt((dR_ruth / R_ruth)**2 + (dR0 / R0)**2 + (ddx / dx)**2)

dsigma_exp_barn = dsigma_exp * 1e28
ddsigma_exp_barn = ddsigma_exp * 1e28

def rutherford_theo(theta_deg):
    theta_rad = np.deg2rad(theta_deg)
    prefactor = (1.0 / (4.0 * np.pi * eps_0)**2) * (z_alpha * Z_Au * e_charge**2 / (4.0 * E_alpha_J))**2
    return (prefactor / np.sin(theta_rad / 2.0)**4) * 1e28  # in barn/sr

dsigma_theo_barn = rutherford_theo(theta_ruth)
abweichung_pct = (dsigma_exp_barn - dsigma_theo_barn) / dsigma_theo_barn * 100.0

print("4. RUTHERFORD-STREUUNG (MIT EXAKTEM RAUMWINKEL)")
print(f"Omega_det = {omega_det:.4e} sr")
print(f"{'Theta':>6} | {'Exp (b/sr)':>22} | {'Theo (b/sr)':>12} | {'Abw (%)':>8}")
print("-" * 58)
for th, exp_v, dexp_v, theo_v, abw in zip(theta_ruth, dsigma_exp_barn, ddsigma_exp_barn, dsigma_theo_barn, abweichung_pct):
    print(f"{th:6.1f} | {exp_v:9.2e} +/- {dexp_v:8.2e} | {theo_v:12.2e} | {abw:8.2f}")

th_plot = np.linspace(5.5, 21.0, 500)
plt.figure(figsize=(8, 5))
plt.errorbar(theta_ruth, dsigma_exp_barn, yerr=ddsigma_exp_barn, fmt='o', markersize=4,
             color='tab:blue', ecolor='tab:blue', capsize=2.5, label='Experimentell')
plt.plot(th_plot, rutherford_theo(th_plot), '-', color='tab:orange', linewidth=1.8, label='Theorie (Rutherford)')
plt.yscale('log')
plt.xlabel(r'Streuwinkel $\Theta$ / $^\circ$')
plt.ylabel(r'$\frac{\mathrm{d}\sigma}{\mathrm{d}\Omega}$ / $\mathrm{b\,sr^{-1}}$')
plt.legend()
plt.grid(True, which='both', alpha=0.3)
plt.tight_layout()
plt.savefig('wirkungsquerschnitt_rutherford.png', dpi=300)
plt.close()