import json
import os
import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
from scipy.optimize import curve_fit # type: ignore

 # 1. KONFIGURATION (IM LABOR ANPASSEN)
 
RES_C_NPZ = os.path.join("results", "aufgabe_c.npz")
RES_D_JSON = os.path.join("results", "aufgabe_d.json")
RES_G_JSON = os.path.join("results", "aufgabe_g.json")
PLOT_FILE = os.path.join("plots", "parratt_fit.pdf")

# Naturkonstanten & Röntgenwellenlänge (Cu K_alpha1)
LAMBDA = 1.5406e-10       # [m]
R_E = 2.8179403262e-15    # Klassischer Elektronenradius [m]
N_A = 6.02214076e23       # Avogadro-Konstante [1/mol]

# Fit-Modus:
#   True  -> automatischer nichtlinearer Fit auf log10(R)
#   False -> nutzt exakt die Werte aus PARRATT_INIT (zum manuellen Feintuning)
USE_AUTO_FIT = True
FIT_RANGE = (0.12, 2.00)  # Winkelbereich [Grad] für den Fit (Rausch-Ende ggf. abschneiden!)

# Startwerte (oder manuelle Werte, falls USE_AUTO_FIT = False)
PARRATT_INIT = {
    "delta_ps": 3.5e-6,   # Dispersion Polystyrol
    "delta_si": 7.6e-6,   # Dispersion Silizium
    "sigma_ps": 0.6e-9,   # RMS-Rauigkeit Luft/PS [m]
    "sigma_si": 0.5e-9,   # RMS-Rauigkeit PS/Si [m]
    "d_ps":     85.0e-9,  # Schichtdicke PS [m] (wird ggf. durch d_Kiessig überschrieben)
}
USE_KIESSIG_AS_START_D = True

# Literaturdaten zur Berechnung von delta_lit und alpha_c,lit (Aufgaben e & f)
# Polystyrol-Monomer: C8H8 (M = 104.15 g/mol, Z = 56, rho ~ 1.05 g/cm^3)
# Silizium:           Si   (M = 28.085 g/mol, Z = 14, rho = 2.329 g/cm^3)
LIT_MATERIALS = {
    "PS": {
        "name":     "Polystyrol (C8H8)",
        "rho_mass": 1.05e6,    # [g/m^3]
        "M":        104.15,    # [g/mol]
        "Z":        56,        # Elektronen pro Formeleinheit
        "beta":     5.0e-9,    # Absorption bei Cu K_alpha (alternativ delta_ps / 200)
    },
    "Si": {
        "name":     "Silizium (Si)",
        "rho_mass": 2.329e6,   # [g/m^3]
        "M":        28.085,    # [g/mol]
        "Z":        14,        # Elektronen pro Atom
        "beta":     1.73e-7,   # Absorption bei Cu K_alpha (Henke-Tabellen)
    },
}

 # 2. PHYSIKALISCHE FUNKTIONEN
 
def calc_literature_values():
    """Berechnet Elektronendichte, Dispersion delta und kritischen Winkel alpha_c."""
    lit = {}
    for key, p in LIT_MATERIALS.items():
        rho_e = (p["rho_mass"] * N_A / p["M"]) * p["Z"]
        delta = (LAMBDA**2 * R_E * rho_e) / (2.0 * np.pi)
        alpha_c_deg = float(np.rad2deg(np.sqrt(2.0 * delta)))
        lit[key] = {
            "name": p["name"],
            "rho_e": float(rho_e),
            "delta": float(delta),
            "beta": float(p["beta"]),
            "alpha_c_deg": alpha_c_deg,
        }
    return lit


def parratt_2layer(alpha_deg, delta_ps, delta_si, sigma_ps, sigma_si, d_ps,
                   beta_ps, beta_si, wavelength=LAMBDA):
    """
    Parratt-Algorithmus für Luft (1) / Polystyrol (2) / Silizium-Substrat (3)
    mit Névot-Croce-modifizierten Fresnel-Koeffizienten für raue Grenzflächen.

    Vorzeichenkonvention:
      Wellengleichung ~ exp(i*(k*z - omega*t)) mit z in die Probe hinein:
      - n = 1 - delta + i*beta  =>  Im(k_z) >= 0 (Hauptzweig von np.sqrt)
      - Phasenfaktor für Hin- und Rücklauf in Schicht 2: exp(+2i * k_{z,2} * d_ps),
        sodass exp(-2 * Im(k_{z,2}) * d_ps) <= 1 (physikalische Dämpfung!).
    """
    alpha = np.deg2rad(np.maximum(alpha_deg, 1e-9))
    k0 = 2.0 * np.pi / wavelength

    n1 = 1.0 + 0.0j
    n2 = 1.0 - delta_ps + 1j * beta_ps
    n3 = 1.0 - delta_si + 1j * beta_si

    cos2 = np.cos(alpha) ** 2
    kz1 = k0 * np.sqrt(n1**2 - cos2 + 0j)
    kz2 = k0 * np.sqrt(n2**2 - cos2 + 0j)
    kz3 = k0 * np.sqrt(n3**2 - cos2 + 0j)

    # Modifizierte Fresnel-Reflexionskoeffizienten (Névot-Croce)
    r12 = ((kz1 - kz2) / (kz1 + kz2)) * np.exp(-2.0 * kz1 * kz2 * sigma_ps**2)
    r23 = ((kz2 - kz3) / (kz2 + kz3)) * np.exp(-2.0 * kz2 * kz3 * sigma_si**2)

    # Rekursion von unten nach oben (Startwert X3 = 0 im unendlich dicken Substrat)
    X2 = r23 * np.exp(2j * kz2 * d_ps)
    X1 = (r12 + X2) / (1.0 + r12 * X2)

    return np.abs(X1) ** 2


 # 3. HAUPTPROGRAMM
 
def main():
    os.makedirs(os.path.dirname(PLOT_FILE) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(RES_G_JSON) or ".", exist_ok=True)

    # Daten aus Aufgabe (c) laden
    if not os.path.exists(RES_C_NPZ):
        raise FileNotFoundError(
            f"'{RES_C_NPZ}' nicht gefunden. Bitte zuerst 'aufgabe_c.py' ausführen."
        )
    data_c = np.load(RES_C_NPZ)
    alpha_deg = data_c["alpha_deg"]
    R_corr = data_c["R_corr"]
    R_fresnel_si = data_c["R_fresnel_si"]

    # Optional d_Kiessig aus Aufgabe (d) laden
    d_kiessig_m, dd_kiessig_m = None, None
    if os.path.exists(RES_D_JSON):
        with open(RES_D_JSON, "r", encoding="utf-8") as f:
            res_d = json.load(f)
            d_kiessig_m = res_d.get("d_kiessig_m")
            dd_kiessig_m = res_d.get("dd_kiessig_m")

    lit = calc_literature_values()
    beta_ps = lit["PS"]["beta"]
    beta_si = lit["Si"]["beta"]

    # Startdicke festlegen
    d_start = d_kiessig_m if (USE_KIESSIG_AS_START_D and d_kiessig_m is not None) else PARRATT_INIT["d_ps"]

    # Skalierte Parameter für numerisch stabilen Fit:
    # [delta_ps * 1e6, delta_si * 1e6, sigma_ps * 1e9, sigma_si * 1e9, d_ps * 1e9]
    p0_scaled = [
        PARRATT_INIT["delta_ps"] * 1e6,
        PARRATT_INIT["delta_si"] * 1e6,
        PARRATT_INIT["sigma_ps"] * 1e9,
        PARRATT_INIT["sigma_si"] * 1e9,
        d_start * 1e9,
    ]

    def log_parratt_model(a_deg, d_ps_e6, d_si_e6, s_ps_nm, s_si_nm, thick_nm):
        R_mod = parratt_2layer(
            a_deg,
            delta_ps=d_ps_e6 * 1e-6,
            delta_si=d_si_e6 * 1e-6,
            sigma_ps=s_ps_nm * 1e-9,
            sigma_si=s_si_nm * 1e-9,
            d_ps=thick_nm * 1e-9,
            beta_ps=beta_ps,
            beta_si=beta_si,
        )
        return np.log10(np.maximum(R_mod, 1e-15))

    mask_fit = (alpha_deg >= FIT_RANGE[0]) & (alpha_deg <= FIT_RANGE[1]) & (R_corr > 0.0)

    if USE_AUTO_FIT:
        bounds_lo = [0.5,  3.0, 0.0, 0.0, max(5.0, d_start * 1e9 * 0.7)]
        bounds_hi = [10.0, 15.0, 5.0, 5.0, d_start * 1e9 * 1.3]
        popt, pcov = curve_fit(
            log_parratt_model,
            alpha_deg[mask_fit],
            np.log10(R_corr[mask_fit]),
            p0=p0_scaled,
            bounds=(bounds_lo, bounds_hi),
            maxfev=20000,
        )
        perr = np.sqrt(np.diag(pcov))
    else:
        popt = np.array(p0_scaled, dtype=float)
        perr = np.zeros_like(popt)

    # Zurück in SI-Einheiten
    delta_ps, ddelta_ps = float(popt[0] * 1e-6), float(perr[0] * 1e-6)
    delta_si, ddelta_si = float(popt[1] * 1e-6), float(perr[1] * 1e-6)
    sigma_ps, dsigma_ps = float(popt[2] * 1e-9), float(perr[2] * 1e-9)
    sigma_si, dsigma_si = float(popt[3] * 1e-9), float(perr[3] * 1e-9)
    d_ps, dd_ps = float(popt[4] * 1e-9), float(perr[4] * 1e-9)

    # Kritische Winkel aus den gefitteten Dispersionen (inkl. Fehlerfortpflanzung)
    ac_ps_deg = float(np.rad2deg(np.sqrt(2.0 * delta_ps)))
    dac_ps_deg = float(np.rad2deg(ddelta_ps / np.sqrt(2.0 * delta_ps))) if delta_ps > 0 else 0.0
    ac_si_deg = float(np.rad2deg(np.sqrt(2.0 * delta_si)))
    dac_si_deg = float(np.rad2deg(ddelta_si / np.sqrt(2.0 * delta_si))) if delta_si > 0 else 0.0

    # Relative Abweichungen zu Literaturwerten
    rel_dps = abs(delta_ps - lit["PS"]["delta"]) / lit["PS"]["delta"] * 100.0
    rel_dsi = abs(delta_si - lit["Si"]["delta"]) / lit["Si"]["delta"] * 100.0
    rel_ac_ps = abs(ac_ps_deg - lit["PS"]["alpha_c_deg"]) / lit["PS"]["alpha_c_deg"] * 100.0
    rel_ac_si = abs(ac_si_deg - lit["Si"]["alpha_c_deg"]) / lit["Si"]["alpha_c_deg"] * 100.0

    # Modellkurve über gesamten Winkelbereich
    R_parratt = parratt_2layer(
        alpha_deg, delta_ps, delta_si, sigma_ps, sigma_si, d_ps, beta_ps, beta_si
    )

    # Ausgabe
    print("=" * 72)
    print("AUFGABEN (e), (f), (g) & (i): LITERATURWERTE & PARRATT-ALGORITHMUS")
    print("=" * 72)
    print("Literaturwerte (Cu K_alpha1, lambda = 1.5406 Å):")
    for key in ("PS", "Si"):
        v = lit[key]
        print(f"  {v['name']:<18}: rho_e = {v['rho_e']:.3e} m^-3, "
              f"delta_lit = {v['delta']:.3e}, alpha_c,lit = {v['alpha_c_deg']:.4f}°")
    print("-" * 72)
    modus = f"Auto-Fit ({FIT_RANGE[0]}° bis {FIT_RANGE[1]}°)" if USE_AUTO_FIT else "Manuelle Parameter"
    print(f"Parratt-Ergebnisse ({modus}):")
    print(f"  delta_PS      = ({delta_ps:.3e} +- {ddelta_ps:.2e})   [Abw. zu Lit: {rel_dps:5.1f} %]")
    print(f"  delta_Si      = ({delta_si:.3e} +- {ddelta_si:.2e})   [Abw. zu Lit: {rel_dsi:5.1f} %]")
    print(f"  sigma_Luft/PS = ({sigma_ps*1e9:.3f} +- {dsigma_ps*1e9:.3f}) nm")
    print(f"  sigma_PS/Si   = ({sigma_si*1e9:.3f} +- {dsigma_si*1e9:.3f}) nm")
    print(f"  d_PS (Parratt)= ({d_ps*1e9:.2f} +- {dd_ps*1e9:.2f}) nm")
    print(f"  alpha_c,PS    = ({ac_ps_deg:.4f} +- {dac_ps_deg:.4f})°   [Abw. zu Lit: {rel_ac_ps:5.1f} %]")
    print(f"  alpha_c,Si    = ({ac_si_deg:.4f} +- {dac_si_deg:.4f})°   [Abw. zu Lit: {rel_ac_si:5.1f} %]")
    if d_kiessig_m is not None:
        rel_d = abs(d_ps - d_kiessig_m) / d_ps * 100.0
        print("-" * 72)
        print("Vergleich Schichtdicke (Aufgabe i):")
        print(f"  d_Kiessig     = ({d_kiessig_m*1e9:.2f} +- {(dd_kiessig_m or 0)*1e9:.2f}) nm")
        print(f"  d_Parratt     = ({d_ps*1e9:.2f} +- {dd_ps*1e9:.2f}) nm  (Abweichung: {rel_d:.2f} %)")
    print("=" * 72)

    # Ergebnisse für aufgabe_h.py speichern
    with open(RES_G_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "delta_ps": delta_ps,
                "ddelta_ps": ddelta_ps,
                "delta_si": delta_si,
                "ddelta_si": ddelta_si,
                "sigma_ps_m": sigma_ps,
                "dsigma_ps_m": dsigma_ps,
                "sigma_si_m": sigma_si,
                "dsigma_si_m": dsigma_si,
                "d_ps_m": d_ps,
                "dd_ps_m": dd_ps,
                "beta_ps": beta_ps,
                "beta_si": beta_si,
                "alpha_c_ps_deg": ac_ps_deg,
                "alpha_c_si_deg": ac_si_deg,
                "literature": lit,
            },
            f,
            indent=2,
        )
    print(f"  Ergebnisse gespeichert: {RES_G_JSON}")

    # Plot erstellen
    plt.rcParams.update({
        "figure.figsize": (7.5, 4.8),
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.35,
    })

    fig, ax = plt.subplots()
    mask_pos = R_corr > 0.0
    ax.semilogy(alpha_deg[mask_pos], R_corr[mask_pos], "-", lw=1.1,
                color="#e67e22", alpha=0.85, label="Gemessene Reflektivität (geometriekorrigiert)")
    ax.semilogy(alpha_deg, R_parratt, "-", lw=1.6,
                color="#1f4e79", label="Parratt-Anpassung (mit Rauigkeit)")
    ax.semilogy(alpha_deg, R_fresnel_si, "--", lw=1.2,
                color="#1b2631", label="Exakte Fresnel-Reflektivität (Si, ideal glatt)")
    ax.axvline(ac_ps_deg, color="#27ae60", ls=":", lw=1.4,
               label=rf"$\alpha_{{c,\mathrm{{PS}}}} = {ac_ps_deg:.3f}^\circ$")
    ax.axvline(ac_si_deg, color="#8e44ad", ls=":", lw=1.4,
               label=rf"$\alpha_{{c,\mathrm{{Si}}}} = {ac_si_deg:.3f}^\circ$")

    ax.set_xlabel(r"Einfallswinkel $\alpha_i$ / $^\circ$")
    ax.set_ylabel(r"Reflektivität $R$")
    ax.set_ylim(1e-8, 5.0)
    ax.set_title("Parratt-Algorithmus: Anpassung an die gemessene Röntgenreflektivität")
    ax.legend(fontsize=8.8, loc="upper right")
    fig.tight_layout()
    fig.savefig(PLOT_FILE, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot gespeichert:       {PLOT_FILE}")


if __name__ == "__main__":
    main()