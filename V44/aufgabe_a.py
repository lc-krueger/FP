import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
from scipy.optimize import curve_fit # type: ignore

alpha, I = np.genfromtxt("data/detektorscan.uxd", unpack=True, skip_header=56)
def gauss(x, A, mu, sigma, b):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + b

params, cov = curve_fit(gauss, alpha, I, p0=[max(I), 0, 0.05, min(I)])
err = np.sqrt(np.diag(cov))

A, mu, sigma, b = params
sigma = abs(sigma)

I_max = A + b
dI_max = np.sqrt(err[0]**2 + err[3]**2)
fwhm = 2 * np.sqrt(2 * np.log(2)) * sigma
dfwhm = 2 * np.sqrt(2 * np.log(2)) * err[2]

print(f"A     = {A:.3e} +- {err[0]:.2e}")
print(f"mu    = {mu:.5f} +- {err[1]:.5f}")
print(f"sigma = {sigma:.5f} +- {err[2]:.5f}")
print(f"b     = {b:.3e} +- {err[3]:.2e}")
print(f"I_max = {I_max:.3e} +- {dI_max:.2e}")
print(f"FWHM  = {fwhm:.5f} +- {dfwhm:.5f}")

x = np.linspace(min(alpha), max(alpha), 500)
plt.plot(alpha, I, "x", color="crimson", label="Messdaten")
plt.plot(x, gauss(x, *params), "-", color="blue", label="Gauß-Fit")
plt.axvline(mu - fwhm / 2, color="gray", linestyle="--", label="FWHM")
plt.axvline(mu + fwhm / 2, color="gray", linestyle="--")

plt.xlabel(r"$\alpha$ / $^\circ$")
plt.ylabel(r"$I$ / $\mathrm{s}^{-1}$")
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig("plots/detektorscan.pdf")