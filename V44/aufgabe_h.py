import json
import os 
import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
from scipy.special import erf # type: ignore

 # 1. KONFIGURATION
 
RES_G_JSON = os.path.join("results", "aufgabe_g.json")
PLOT_SENS = os.path.join("plots", "parratt_sensitivitaet.pdf")
PLOT_PROF = os.path.join("plots", "dispersionsprofil.pdf")

LAMBDA = 1.5406e-10  # Cu K_alpha1 Wellenlänge [m]

# Winkelbereich für den Sensitivitätsvergleich [Grad]
ALPHA_MIN = 0.05
ALPHA_MAX = 2.00
N_POINTS = 800


def parratt_2layer(alpha_deg, delta_ps, delta_si, sigma_ps, sigma_si, d_ps,
                   beta_ps, beta_si, wavelength=LAMBDA):
    """Parratt-Algorithmus (Luft / PS / Si) mit Névot-Croce-Rauigkeit."""
    alpha = np.deg2rad(np.maximum(alpha_deg, 1e-9))
    k0 = 2.0 * np.pi / wavelength

    n1 = 1.0 + 0.0j
    n2 = 1.0 - delta_ps + 1j * beta_ps
    n3 = 1.0 - delta_si + 1j * beta_si

    cos2 = np.cos(alpha) ** 2
    kz1 = k0 * np.sqrt(n1**2 - cos2 + 0j)
    kz2 = k0 * np.sqrt(n2**2 - cos2 + 0j)
    kz3 = k0 * np.sqrt(n3**2 - cos2 + 0j)

    r12 = ((kz1 - kz2) / (kz1 + kz2)) * np.exp(-2.0 * kz1 * kz2 * sigma_ps**2)
    r23 = ((kz2 - kz3) / (kz2 + kz3)) * np.exp(-2.0 * kz2 * kz3 * sigma_si**2)

    X2 = r23 * np.exp(2j * kz2 * d_ps)
    X1 = (r12 + X2) / (1.0 + r12 * X2)
    return np.abs(X1) ** 2


def dispersion_profile(z_nm, delta_ps, delta_si, sigma_ps_nm, sigma_si_nm, d_ps_nm):
    """
    Tiefenprofil der Dispersion delta(z) für:
      - Luft (z < 0, delta = 0)
      - Polystyrol (0 <= z <= d_ps, delta = delta_ps)
      - Silizium (z > d_ps, delta = delta_si)
    Grenzflächen bei z = 0 und z = d_ps sind gaußverteilt mit Breite sigma (erf-Übergang).
    """
    s1 = max(sigma_ps_nm, 1e-6)
    s2 = max(sigma_si_nm, 1e-6)
    step1 = 0.5 * (1.0 + erf(z_nm / (np.sqrt(2.0) * s1)))
    step2 = 0.5 * (1.0 + erf((z_nm - d_ps_nm) / (np.sqrt(2.0) * s2)))
    return delta_ps * step1 + (delta_si - delta_ps) * step2


 # 3. HAUPTPROGRAMM
 
def main():
    os.makedirs(os.path.dirname(PLOT_SENS) or ".", exist_ok=True)

    # Fit-Ergebnisse aus Aufgabe (g) laden
    if not os.path.exists(RES_G_JSON):
        raise FileNotFoundError(
            f"'{RES_G_JSON}' nicht gefunden. Bitte zuerst 'aufgabe_g.py' ausführen."
        )
    with open(RES_G_JSON, "r", encoding="utf-8") as f:
        res_g = json.load(f)

    delta_ps = float(res_g["delta_ps"])
    delta_si = float(res_g["delta_si"])
    sigma_ps = float(res_g["sigma_ps_m"])
    sigma_si = float(res_g["sigma_si_m"])
    d_ps = float(res_g["d_ps_m"])
    beta_ps = float(res_g["beta_ps"])
    beta_si = float(res_g["beta_si"])

    alpha = np.linspace(ALPHA_MIN, ALPHA_MAX, N_POINTS)
    base = [delta_ps, delta_si, sigma_ps, sigma_si, d_ps]
    R_base = parratt_2layer(alpha, *base, beta_ps=beta_ps, beta_si=beta_si)
    logR_base = np.log10(np.maximum(R_base, 1e-15))

    # -------------------------------------------------------------------------
    # 1. Quantitative Sensitivitätsanalyse (+10 % Variation jedes Parameters)
    # -------------------------------------------------------------------------
    param_names = [
        ("delta_PS (Dispersion PS)", 0),
        ("delta_Si (Dispersion Si)", 1),
        ("sigma_PS (Rauigkeit Luft/PS)", 2),
        ("sigma_Si (Rauigkeit PS/Si)", 3),
        ("d_PS     (Schichtdicke PS)", 4),
    ]

    print("=" * 72)
    print("AUFGABE (h): QUANTITATIVE SENSITIVITÄT (+10 % PARAMETERÄNDERUNG)")
    print("=" * 72)
    print(f"  {'Parameter':<30} | {'RMS Delta(log10 R)':>18} | {'Max |Delta(log10 R)|':>20}")
    print("-" * 72)

    for label, idx in param_names:
        varied = list(base)
        varied[idx] = base[idx] * 1.10
        R_var = parratt_2layer(alpha, *varied, beta_ps=beta_ps, beta_si=beta_si)
        diff = np.log10(np.maximum(R_var, 1e-15)) - logR_base
        rms_diff = float(np.sqrt(np.mean(diff**2)))
        max_diff = float(np.max(np.abs(diff)))
        print(f"  {label:<30} | {rms_diff:>18.4f} | {max_diff:>20.4f}")
    print("=" * 72)

    # -------------------------------------------------------------------------
    # 2. Plot 1: 2x2-Sensitivitätsplot der Reflektivitätskurve
    # -------------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.35,
    })

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True, sharey=True)
    variations = [
        (
            axes[0, 0],
            r"Variation der Schichtdicke $d_{\mathrm{PS}}$",
            [(0.85, r"$0{,}85\,d_{\mathrm{PS}}$"), (1.0, r"$1{,}0\,d_{\mathrm{PS}}$ (Fit)"), (1.15, r"$1{,}15\,d_{\mathrm{PS}}$")],
            4,
        ),
        (
            axes[0, 1],
            r"Variation der Dispersion $\delta_{\mathrm{PS}}$",
            [(0.6, r"$0{,}6\,\delta_{\mathrm{PS}}$"), (1.0, r"$1{,}0\,\delta_{\mathrm{PS}}$ (Fit)"), (1.4, r"$1{,}4\,\delta_{\mathrm{PS}}$")],
            0,
        ),
        (
            axes[1, 0],
            r"Variation der Rauigkeit Luft/PS $\sigma_{\mathrm{PS}}$",
            [(0.0, r"$0\,\mathrm{nm}$ (glatt)"), (1.0, r"$1{,}0\,\sigma_{\mathrm{PS}}$ (Fit)"), (2.5, r"$2{,}5\,\sigma_{\mathrm{PS}}$")],
            2,
        ),
        (
            axes[1, 1],
            r"Variation der Rauigkeit PS/Si $\sigma_{\mathrm{Si}}$",
            [(0.0, r"$0\,\mathrm{nm}$ (glatt)"), (1.0, r"$1{,}0\,\sigma_{\mathrm{Si}}$ (Fit)"), (2.5, r"$2{,}5\,\sigma_{\mathrm{Si}}$")],
            3,
        ),
    ]
    colors = ["#2980b9", "#1b2631", "#c0392b"]

    for ax, title, factors, idx in variations:
        for (fac, lbl), col in zip(factors, colors):
            params = list(base)
            params[idx] = base[idx] * fac
            R_var = parratt_2layer(alpha, *params, beta_ps=beta_ps, beta_si=beta_si)
            lw = 1.6 if fac == 1.0 else 1.1
            ax.semilogy(alpha, R_var, color=col, lw=lw, label=lbl)
        ax.set_title(title)
        ax.set_ylim(1e-8, 2.0)
        ax.legend(fontsize=8.5, loc="upper right")

    for ax in axes[1, :]:
        ax.set_xlabel(r"Einfallswinkel $\alpha_i$ / $^\circ$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Reflektivität $R$")

    fig.suptitle("Sensitivität der Parratt-Reflektivität gegenüber den Fit-Parametern", y=0.98)
    fig.tight_layout()
    fig.savefig(PLOT_SENS, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 3. Plot 2: Dispersionsprofil delta(z) (Tiefenprofil der Probe)
    # -------------------------------------------------------------------------
    d_nm = d_ps * 1e9
    s1_nm = sigma_ps * 1e9
    s2_nm = sigma_si * 1e9

    z_nm = np.linspace(-10.0, d_nm + 20.0, 1000)
    prof_fit = dispersion_profile(z_nm, delta_ps, delta_si, s1_nm, s2_nm, d_nm)
    prof_smooth = dispersion_profile(z_nm, delta_ps, delta_si, 0.0, 0.0, d_nm)
    prof_rough = dispersion_profile(z_nm, delta_ps, delta_si, max(s1_nm * 4.0, 2.5), max(s2_nm * 4.0, 2.5), d_nm)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(z_nm, prof_smooth * 1e6, "--", color="#7f8c8d", lw=1.2, label="Ideal glatt ($\\sigma = 0$)")
    ax.plot(z_nm, prof_fit * 1e6, "-", color="#1f4e79", lw=2.0,
            label=rf"Parratt-Fit ($d={d_nm:.1f}\,\mathrm{{nm}}$, $\sigma_{{\mathrm{{PS}}}}={s1_nm:.2f}\,\mathrm{{nm}}$, $\sigma_{{\mathrm{{Si}}}}={s2_nm:.2f}\,\mathrm{{nm}}$)")
    ax.plot(z_nm, prof_rough * 1e6, ":", color="#c0392b", lw=1.5, label="Erhöhte Rauigkeit (Veranschaulichung)")

    ax.axvline(0.0, color="#27ae60", ls=":", lw=1.0, alpha=0.8)
    ax.axvline(d_nm, color="#27ae60", ls=":", lw=1.0, alpha=0.8)
    ax.text(-5.0, delta_si * 1e6 * 0.5, "Luft", ha="center", color="#555555")
    ax.text(d_nm * 0.5, delta_ps * 1e6 * 0.5, "Polystyrol", ha="center", color="#1f4e79")
    ax.text(d_nm + 10.0, delta_si * 1e6 * 0.5, "Silizium", ha="center", color="#1b2631")

    ax.set_xlabel(r"Tiefe $z$ / nm")
    ax.set_ylabel(r"Dispersion $\delta(z)$ / $10^{-6}$")
    ax.set_title("Rekonstruiertes Dispersionsprofil der Probe")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(PLOT_PROF, bbox_inches="tight")
    plt.close(fig)

    print(f"  Plot 1 gespeichert: {PLOT_SENS}")
    print(f"  Plot 2 gespeichert: {PLOT_PROF}")


if __name__ == "__main__":
    main()