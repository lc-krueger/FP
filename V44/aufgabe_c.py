
import json
import os
import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
from scipy.optimize import curve_fit # type: ignore
from scipy.special import erfc # type: ignore

 # 1. KONFIGURATION (IM LABOR ANPASSEN)
 
Z_SCAN_FILE = os.path.join("data", "z_scan_1.uxd")
ROCKING_FILE = os.path.join("data", "rockingscan_0.uxd")
RES_B_FILE = os.path.join("results", "aufgabe_b.npz")

PLOT_Z = os.path.join("plots", "z_scan.pdf")
PLOT_ROCK = os.path.join("plots", "rockingscan.pdf")
PLOT_GEOM = os.path.join("plots", "reflektivitaet_geometrie.pdf")

RES_C_NPZ = os.path.join("results", "aufgabe_c.npz")
RES_C_JSON = os.path.join("results", "aufgabe_c.json")

# Probenlänge D in mm (im Labor prüfen / nachmessen!)
SAMPLE_LENGTH_MM = 20.0

# Manuelle Grenzen (None = automatische Bestimmung)
# Tipp: Erst einmal mit None laufen lassen, Plots anschauen und bei Bedarf hier feinjustieren.
Z_BEAM_BOUNDS = None      # z.B. (-0.10, 0.14) in mm -> d0 = abs(z_end - z_start)
ALPHA_G_MANUAL = None     # z.B. 0.68 in Grad (aus Rockingscan abgelesen)

# Welcher Geometriewinkel soll für die Korrektur G genutzt werden?
# True  -> theoretischer Winkel alpha_g = arcsin(d0 / D)
# False -> abgelesener Winkel aus dem Rockingscan
USE_THEO_ALPHA_G = True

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


def erfc_edge(z, I_max, z0, sigma_z, b):
    """Komplementäre Fehlerfunktion für den Intensitätsabfall im Z-Scan."""
    return 0.5 * I_max * erfc((z - z0) / (np.sqrt(2.0) * sigma_z)) + b


 # 3. HAUPTPROGRAMM
 
def main():
    os.makedirs(os.path.dirname(PLOT_Z) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(RES_C_NPZ) or ".", exist_ok=True)

    # Daten aus Aufgabe (b) laden
    if not os.path.exists(RES_B_FILE):
        raise FileNotFoundError(
            f"'{RES_B_FILE}' nicht gefunden. Bitte zuerst 'aufgabe_b.py' ausführen."
        )
    data_b = np.load(RES_B_FILE)
    alpha_refl = data_b["alpha_deg"]
    R_true = data_b["R_true"]
    R_fresnel_si = data_b["R_fresnel_si"]

    # Justagescans laden
    for fp in (Z_SCAN_FILE, ROCKING_FILE):
        if not os.path.exists(fp):
            raise FileNotFoundError(
                f"Messdatei nicht gefunden: '{fp}'. Bitte .uxd-Datei in 'data/' ablegen."
            )

    z_arr, I_z = load_uxd(Z_SCAN_FILE)
    a_rock, I_rock = load_uxd(ROCKING_FILE)

    # -------------------------------------------------------------------------
    # 1. Z-Scan -> Strahlbreite d0 bestimmen
    # -------------------------------------------------------------------------
    z_fit_x, z_fit_y = None, None
    if Z_BEAM_BOUNDS is not None:
        z_start, z_end = Z_BEAM_BOUNDS
        d0_mm = abs(z_end - z_start)
    else:
        b0 = float(np.percentile(I_z, 10))
        I0 = float(np.max(I_z) - b0)
        z0_guess = float(z_arr[np.argmin(np.abs(I_z - (b0 + 0.5 * I0)))])
        try:
            popt_z, _ = curve_fit(
                erfc_edge, z_arr, I_z,
                p0=[I0, z0_guess, 0.06, b0],
                maxfev=10000,
            )
            z0_fit, sig_z_fit = popt_z[1], abs(popt_z[2])
            # 4*sigma_z umfasst ~95,4% der Gauß-Strahlbreite
            z_start = z0_fit - 2.0 * sig_z_fit
            z_end = z0_fit + 2.0 * sig_z_fit
            d0_mm = 4.0 * sig_z_fit
            z_fit_x = np.linspace(z_arr.min(), z_arr.max(), 400)
            z_fit_y = erfc_edge(z_fit_x, *popt_z)
        except Exception:
            idx_hi = np.where(I_z > 0.95 * np.max(I_z))[0][-1]
            idx_lo = np.where(I_z < 0.05 * np.max(I_z))[0][0]
            z_start, z_end = float(z_arr[idx_hi]), float(z_arr[idx_lo])
            d0_mm = abs(z_end - z_start)

    # -------------------------------------------------------------------------
    # 2. Rockingscan (2Theta = 0°) -> Geometriewinkel alpha_g ablesen
    # -------------------------------------------------------------------------
    a_peak = float(a_rock[np.argmax(I_rock)])
    if ALPHA_G_MANUAL is not None:
        alpha_g_mess = float(ALPHA_G_MANUAL)
    else:
        # Basisbreite dort, wo Intensität oberhalb von 3% des Maximums liegt
        above = a_rock[I_rock > 0.03 * np.max(I_rock)]
        if len(above) > 2:
            alpha_g_mess = float(0.5 * (above.max() - above.min()))
        else:
            raise ValueError("Konnte alpha_g nicht automatisch bestimmen. Bitte ALPHA_G_MANUAL setzen.")

    # Theoretischer Geometriewinkel aus Strahlbreite d0 und Probenlänge D
    ratio = min(d0_mm / SAMPLE_LENGTH_MM, 1.0)
    alpha_g_theo = float(np.rad2deg(np.arcsin(ratio)))
    rel_diff_pct = abs(alpha_g_mess - alpha_g_theo) / alpha_g_theo * 100.0

    # -------------------------------------------------------------------------
    # 3. Geometriefaktor G berechnen & Reflektivität korrigieren
    # -------------------------------------------------------------------------
    alpha_g_use = alpha_g_theo if USE_THEO_ALPHA_G else alpha_g_mess
    G = np.ones_like(alpha_refl, dtype=float)
    mask_g = (alpha_refl > 0.0) & (alpha_refl < alpha_g_use)
    G[mask_g] = np.sin(np.deg2rad(alpha_refl[mask_g])) / np.sin(np.deg2rad(alpha_g_use))

    # Bei alpha_i == 0 ist G = 0 -> nicht durch 0 teilen
    R_corr = np.where(alpha_refl > 0.0, R_true / G, R_true)

    # Ergebnisse speichern
    np.savez(
        RES_C_NPZ,
        alpha_deg=alpha_refl,
        R_true=R_true,
        R_corr=R_corr,
        R_fresnel_si=R_fresnel_si,
        G=G,
        alpha_g_use=alpha_g_use,
    )
    with open(RES_C_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "d0_mm": float(d0_mm),
                "sample_length_mm": float(SAMPLE_LENGTH_MM),
                "alpha_g_mess_deg": float(alpha_g_mess),
                "alpha_g_theo_deg": float(alpha_g_theo),
                "rel_diff_pct": float(rel_diff_pct),
                "alpha_g_used_deg": float(alpha_g_use),
            },
            f,
            indent=2,
        )

    print("=" * 68)
    print("AUFGABE (c): Z-SCAN, ROCKINGSCAN & GEOMETRIEKORREKTUR")
    print("=" * 68)
    print(f"  Strahlbreite d0 (Z-Scan)     = {d0_mm:.4f} mm  (Grenzen: {z_start:.3f} bis {z_end:.3f} mm)")
    print(f"  Probenlänge D                = {SAMPLE_LENGTH_MM:.2f} mm")
    print(f"  alpha_g (Rockingscan)        = {alpha_g_mess:.4f} deg")
    print(f"  alpha_g (Theorie arcsin d0/D)= {alpha_g_theo:.4f} deg")
    print(f"  Relative Abweichung          = {rel_diff_pct:.2f} %")
    print(f"  Für Korrektur genutzt        = {alpha_g_use:.4f} deg")
    print("-" * 68)
    print(f"  Daten gespeichert : {RES_C_NPZ}, {RES_C_JSON}")

    # -------------------------------------------------------------------------
    # 4. Plots erstellen
    # -------------------------------------------------------------------------
    plt.rcParams.update({
        "figure.figsize": (7.2, 4.5),
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.35,
    })

    # Plot 1: Z-Scan
    fig, ax = plt.subplots()
    ax.plot(z_arr, I_z, "x", color="#1f4e79", ms=5.5, label="Messdaten (1. Z-Scan)")
    if z_fit_x is not None:
        ax.plot(z_fit_x, z_fit_y, "-", color="#e67e22", lw=1.5, label="erfc-Anpassung")
    ax.axvline(z_start, color="#c0392b", ls="--", lw=1.3,
               label=rf"Strahlgrenzen ($d_0 \approx {d0_mm:.3f}\,\mathrm{{mm}}$)")
    ax.axvline(z_end, color="#c0392b", ls="--", lw=1.3)
    ax.set_xlabel(r"Probenhöhe $z$ / mm")
    ax.set_ylabel(r"Intensität $I$ / (Counts/s)")
    ax.set_title(r"1. Z-Scan zur Bestimmung der Strahlbreite $d_0$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_Z, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Rockingscan
    fig, ax = plt.subplots()
    ax.plot(a_rock, I_rock, "x", color="#1f4e79", ms=5.5,
            label=r"Messdaten (Rockingscan $2\Theta = 0^\circ$)")
    ax.axvline(a_peak - alpha_g_mess, color="#c0392b", ls="--", lw=1.3,
               label=rf"$\alpha_{{g,\mathrm{{mess}}}} \approx {alpha_g_mess:.3f}^\circ$")
    ax.axvline(a_peak + alpha_g_mess, color="#c0392b", ls="--", lw=1.3)
    ax.set_xlabel(r"Winkel $\alpha_i$ / $^\circ$")
    ax.set_ylabel(r"Intensität $I$ / (Counts/s)")
    ax.set_title(r"1. Rockingscan ($2\Theta = 0^\circ$) zur Bestimmung von $\alpha_g$")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_ROCK, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Geometriekorrigierte Reflektivität
    fig, ax = plt.subplots()
    ax.semilogy(alpha_refl[R_true > 0], R_true[R_true > 0], "-", lw=1.1, alpha=0.75,
                color="#2980b9", label="Wahre Reflektivität (unkorrigiert)")
    ax.semilogy(alpha_refl[R_corr > 0], R_corr[R_corr > 0], "-", lw=1.4,
                color="#c0392b", label=r"Geometriekorrigierte Reflektivität ($R / G$)")
    ax.semilogy(alpha_refl, R_fresnel_si, "--", lw=1.4,
                color="#1b2631", label="Exakte Fresnel-Reflektivität (Si, ideal glatt)")
    ax.axvline(alpha_g_use, color="#27ae60", ls=":", lw=1.3,
               label=rf"Geometriewinkel $\alpha_g = {alpha_g_use:.3f}^\circ$")
    ax.set_xlabel(r"Einfallswinkel $\alpha_i$ / $^\circ$")
    ax.set_ylabel(r"Reflektivität $R$")
    ax.set_ylim(1e-8, 5.0)
    ax.set_title("Korrektur der Reflektivitätskurve durch den Geometriefaktor $G$")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOT_GEOM, bbox_inches="tight")
    plt.close(fig)

    print(f"  Plot 1 gespeichert: {PLOT_Z}")
    print(f"  Plot 2 gespeichert: {PLOT_ROCK}")
    print(f"  Plot 3 gespeichert: {PLOT_GEOM}")
    print("=" * 68)


if __name__ == "__main__":
    main()