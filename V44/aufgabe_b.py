
import json
import os
import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore

# 1. KONFIGURATION (IM LABOR ANPASSEN)

REFL_FILE = os.path.join("data", "reflektivitaet.uxd")
DIFF_FILE = os.path.join("data", "diffuser_scan.uxd")
RES_A_FILE = os.path.join("results", "aufgabe_a.json")

PLOT_RAW_DIFF = os.path.join("plots", "reflektivitaet_roh_diff.pdf")
PLOT_FRESNEL = os.path.join("plots", "reflektivitaet_fresnel.pdf")
RES_B_FILE = os.path.join("results", "aufgabe_b.npz")

# Messzeiten pro Messpunkt [s] (für korrekte Normierung)
T_DET = 1.0
T_REFL = 5.0

# Literaturwerte für ideal glattes Silizium bei Cu K_alpha1 (lambda = 1.5406 Å)
# (Dispersion nach Tolan: 7.6e-6; Absorption nach Henke: 1.73e-7)
LAMBDA = 1.5406e-10   # [m]
DELTA_SI = 7.6e-6
BETA_SI = 1.73e-7

 # 2. HILFSFUNKTIONEN
 
def load_uxd(filepath):
    """Liest eine Bruker .uxd-Datei (oder 2-Spalten-Textdatei) robust ein."""
    x_vals, y_vals = [], []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith((";", "#", "_")):
                continue
            parts = s.replace(",", ".").split()
            if len(parts) < 2:
                continue
            try:
                x_vals.append(float(parts[0]))
                y_vals.append(float(parts[1]))
            except ValueError:
                continue
    if not x_vals:
        raise ValueError(f"Keine numerischen Daten in '{filepath}' gefunden.")
    return np.array(x_vals), np.array(y_vals)


def exact_fresnel_reflectivity(alpha_deg, delta, beta, wavelength=LAMBDA):
    """
    Exakte Fresnel-Reflektivität R_F = |r|^2 einer ideal glatten Grenzfläche
    Luft (n1 = 1) -> Substrat (n2 = 1 - delta + i*beta), ohne Kleinwinkelnäherung.
    """
    alpha = np.deg2rad(np.maximum(alpha_deg, 1e-9))
    k0 = 2.0 * np.pi / wavelength
    n1 = 1.0 + 0.0j
    n2 = 1.0 - delta + 1j * beta

    cos2 = np.cos(alpha) ** 2
    kz1 = k0 * np.sqrt(n1**2 - cos2 + 0j)
    kz2 = k0 * np.sqrt(n2**2 - cos2 + 0j)

    r12 = (kz1 - kz2) / (kz1 + kz2)
    return np.abs(r12) ** 2


 # 3. HAUPTPROGRAMM
 
def main():
    os.makedirs(os.path.dirname(PLOT_RAW_DIFF) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(RES_B_FILE) or ".", exist_ok=True)

    # I_max aus Aufgabe (a) laden
    if not os.path.exists(RES_A_FILE):
        raise FileNotFoundError(
            f"'{RES_A_FILE}' nicht gefunden. Bitte zuerst 'aufgabe_a.py' ausführen."
        )
    with open(RES_A_FILE, "r", encoding="utf-8") as f:
        I_max = json.load(f)["I_max"]

    # Messdaten laden
    for fp in (REFL_FILE, DIFF_FILE):
        if not os.path.exists(fp):
            raise FileNotFoundError(
                f"Messdatei nicht gefunden: '{fp}'. Bitte .uxd-Datei in 'data/' ablegen."
            )

    alpha_refl, I_refl = load_uxd(REFL_FILE)
    alpha_diff, I_diff = load_uxd(DIFF_FILE)

    # Falls Winkelgitter minimal abweichen, diffusen Scan auf Reflektivitäts-Winkel interpolieren
    if len(alpha_refl) != len(alpha_diff) or not np.allclose(alpha_refl, alpha_diff):
        I_diff_aligned = np.interp(alpha_refl, alpha_diff, I_diff)
    else:
        I_diff_aligned = I_diff

    # Normierung auf Reflektivität R
    norm = (T_REFL / T_DET) * I_max
    R_refl = I_refl / norm
    R_diff = I_diff_aligned / norm
    R_true = R_refl - R_diff

    # Exakte Fresnel-Reflektivität von ideal glattem Silizium
    R_fresnel_si = exact_fresnel_reflectivity(alpha_refl, DELTA_SI, BETA_SI)

    # Ergebnisse für Folgeskripte (aufgabe_c.py etc.) speichern
    np.savez(
        RES_B_FILE,
        alpha_deg=alpha_refl,
        R_refl=R_refl,
        R_diff=R_diff,
        R_true=R_true,
        R_fresnel_si=R_fresnel_si,
        I_max=I_max,
    )

    print("=" * 64)
    print("AUFGABE (b): REFLEKTIVITÄTSSCAN & DIFFUSER SCAN")
    print("=" * 64)
    print(f"  Verwendetes I_max = {I_max:.4e} Counts/s (Normierung: {T_REFL/T_DET:.1f} * I_max)")
    print(f"  Messpunkte        = {len(alpha_refl)} ({alpha_refl.min():.3f}° bis {alpha_refl.max():.3f}°)")
    print(f"  Daten gespeichert : {RES_B_FILE}")

    plt.rcParams.update({
        "figure.figsize": (7.2, 4.5),
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.35,
    })

    # Plot 1: Reflektivitätsscan & diffuser Scan
    fig, ax = plt.subplots()
    ax.semilogy(alpha_refl[R_refl > 0], R_refl[R_refl > 0], "-", lw=1.3,
                color="#1f4e79", label="Reflektivitätsscan (spekulär)")
    ax.semilogy(alpha_refl[R_diff > 0], R_diff[R_diff > 0], "-", lw=1.2,
                color="#c0392b", alpha=0.85, label=r"Diffuser Scan ($\Delta\alpha_f = 0{,}1^\circ$)")
    ax.set_xlabel(r"Einfallswinkel $\alpha_i$ / $^\circ$")
    ax.set_ylabel(r"Reflektivität $R$")
    ax.set_ylim(1e-8, 5.0)
    ax.set_title("Gemessener Reflektivitätsscan und diffuser Untergrund")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_RAW_DIFF, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Differenz (wahre Reflektivität) & exakte Fresnel-Reflektivität (Si)
    fig, ax = plt.subplots()
    mask_pos = R_true > 0
    ax.semilogy(alpha_refl[mask_pos], R_true[mask_pos], "-", lw=1.3,
                color="#1f4e79", label=r"Wahre Reflektivität ($R_{\mathrm{refl}} - R_{\mathrm{diff}}$)")
    ax.semilogy(alpha_refl, R_fresnel_si, "--", lw=1.6,
                color="#c0392b", label="Exakte Fresnel-Reflektivität (Si, ideal glatt)")
    ax.set_xlabel(r"Einfallswinkel $\alpha_i$ / $^\circ$")
    ax.set_ylabel(r"Reflektivität $R$")
    ax.set_ylim(1e-8, 5.0)
    ax.set_title("Wahre Reflektivität und exakte Fresnel-Reflektivität von Silizium")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_FRESNEL, bbox_inches="tight")
    plt.close(fig)

    print(f"  Plot 1 gespeichert: {PLOT_RAW_DIFF}")
    print(f"  Plot 2 gespeichert: {PLOT_FRESNEL}")
    print("=" * 64)


if __name__ == "__main__":
    main()