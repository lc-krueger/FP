import json
import os
import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
from scipy.signal import find_peaks # type: ignore

# 1. KONFIGURATION (IM LABOR ANPASSEN)

RES_C_NPZ = os.path.join("results", "aufgabe_c.npz")
PLOT_FILE = os.path.join("plots", "kiessig_minima.pdf")
RES_D_JSON = os.path.join("results", "aufgabe_d.json")

# Wellenlänge Cu K_alpha1 [m]
LAMBDA = 1.5406e-10

# Winkelbereich [Grad], in dem die Kiessig-Oszillationen sauber sichtbar sind
KIESSIG_RANGE = (0.30, 1.05)

# Parameter für die automatische Minimum-Suche auf -log10(R_corr)
# Tipp: Plot prüfen! Werden zu viele Rausch-Minima gefunden -> PROMINENCE erhöhen.
# Werden echte Minima übersehen -> PROMINENCE verringern oder DISTANCE verkleinern.
PROMINENCE = 0.03
DISTANCE = 4  # Mindestabstand in Messpunkten (bei 0.005°/Schritt entsprechen 4 Punkte 0.02°)

# Optional: Falls die automatische Suche nicht passt, Minima-Winkel [Grad] manuell eintragen,
# z.B. MANUAL_MINIMA_DEG = [0.34, 0.39, 0.44, ...] oder None für Automatik
MANUAL_MINIMA_DEG = None

 # 2. HAUPTPROGRAMM
 
def main():
    os.makedirs(os.path.dirname(PLOT_FILE) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(RES_D_JSON) or ".", exist_ok=True)

    # Daten aus Aufgabe (c) laden
    if not os.path.exists(RES_C_NPZ):
        raise FileNotFoundError(
            f"'{RES_C_NPZ}' nicht gefunden. Bitte zuerst 'aufgabe_c.py' ausführen."
        )
    data_c = np.load(RES_C_NPZ)
    alpha_deg = data_c["alpha_deg"]
    R_corr = data_c["R_corr"]

    # Suchbereich eingrenzen (nur positive Reflektivitäten für log10)
    mask_k = (
        (alpha_deg >= KIESSIG_RANGE[0])
        & (alpha_deg <= KIESSIG_RANGE[1])
        & (R_corr > 0.0)
    )
    a_k = alpha_deg[mask_k]
    R_k = R_corr[mask_k]

    if len(a_k) < 5:
        raise ValueError("Zu wenige gültige Datenpunkte in KIESSIG_RANGE.")

    # Minima bestimmen
    if MANUAL_MINIMA_DEG is not None:
        min_angles = np.sort(np.array(MANUAL_MINIMA_DEG, dtype=float))
        min_R = np.interp(min_angles, alpha_deg[R_corr > 0], R_corr[R_corr > 0])
    else:
        logR_k = np.log10(R_k)
        peaks_idx, _ = find_peaks(-logR_k, prominence=PROMINENCE, distance=DISTANCE)
        min_angles = a_k[peaks_idx]
        min_R = R_k[peaks_idx]

    if len(min_angles) < 2:
        raise ValueError(
            f"Nur {len(min_angles)} Minima gefunden! "
            f"Bitte KIESSIG_RANGE, PROMINENCE oder DISTANCE oben anpassen."
        )

    # Winkelabstände benachbarter Minima
    diffs_deg = np.diff(min_angles)
    n_diffs = len(diffs_deg)
    da_deg = float(np.mean(diffs_deg))
    dda_deg = float(np.std(diffs_deg, ddof=1) / np.sqrt(n_diffs)) if n_diffs > 1 else 0.0

    # Umrechnung ins Bogenmaß -> Schichtdicke d = lambda / (2 * Delta_alpha)
    da_rad = np.deg2rad(da_deg)
    dda_rad = np.deg2rad(dda_deg)

    d_kiessig_m = float(LAMBDA / (2.0 * da_rad))
    dd_kiessig_m = float(d_kiessig_m * (dda_rad / da_rad)) if da_rad > 0 else 0.0

    # Ergebnisse ausgeben
    print("=" * 68)
    print("AUFGABE (d): SCHICHTDICKE AUS KIESSIG-OSZILLATIONEN")
    print("=" * 68)
    print(f"  Suchbereich                 = {KIESSIG_RANGE[0]:.2f}° bis {KIESSIG_RANGE[1]:.2f}°")
    print(f"  Gefundene Minima            = {len(min_angles)} Stück")
    print("  Minima-Positionen [deg]     =", np.round(min_angles, 4).tolist())
    print("  Abstände Delta_alpha [deg]  =", np.round(diffs_deg, 4).tolist())
    print("-" * 68)
    print(f"  Mittlerer Abstand           = ({da_deg:.5f} +- {dda_deg:.5f}) deg")
    print(f"                              = ({da_rad:.5e} +- {dda_rad:.2e}) rad")
    print(f"  Schichtdicke d_Kiessig      = ({d_kiessig_m*1e9:.2f} +- {dd_kiessig_m*1e9:.2f}) nm")
    print(f"                              = ({d_kiessig_m:.3e} +- {dd_kiessig_m:.2e}) m")
    print("=" * 68)

    # Ergebnisse für aufgabe_g.py (Startwert & Vergleich in Aufgabe i) speichern
    with open(RES_D_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "kiessig_range_deg": list(KIESSIG_RANGE),
                "n_minima": int(len(min_angles)),
                "minima_deg": [float(x) for x in min_angles],
                "delta_alpha_deg": da_deg,
                "ddelta_alpha_deg": dda_deg,
                "delta_alpha_rad": float(da_rad),
                "ddelta_alpha_rad": float(dda_rad),
                "d_kiessig_m": d_kiessig_m,
                "dd_kiessig_m": dd_kiessig_m,
                "d_kiessig_nm": float(d_kiessig_m * 1e9),
                "dd_kiessig_nm": float(dd_kiessig_m * 1e9),
            },
            f,
            indent=2,
        )
    print(f"  Ergebnisse gespeichert: {RES_D_JSON}")

    # Plot erstellen
    plt.rcParams.update({
        "figure.figsize": (7.2, 4.5),
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.35,
    })

    fig, ax = plt.subplots()
    mask_pos = R_corr > 0.0
    ax.semilogy(alpha_deg[mask_pos], R_corr[mask_pos], "-", lw=1.2,
                color="#1f4e79", label="Geometriekorrigierte Reflektivität")
    ax.semilogy(min_angles, min_R, "o", ms=5.5, color="#c0392b",
                label=rf"Kiessig-Minima ($n={len(min_angles)}$)")
    ax.axvspan(KIESSIG_RANGE[0], KIESSIG_RANGE[1], color="#2980b9", alpha=0.08,
               label="Auswertebereich")

    ax.set_xlim(max(0.10, KIESSIG_RANGE[0] - 0.15), min(alpha_deg.max(), KIESSIG_RANGE[1] + 0.35))
    ax.set_ylim(max(1e-7, float(np.min(R_k)) * 0.2), 2.0)
    ax.set_xlabel(r"Einfallswinkel $\alpha_i$ / $^\circ$")
    ax.set_ylabel(r"Reflektivität $R$")
    ax.set_title(
        rf"Kiessig-Oszillationen ($d_{{\mathrm{{Kiessig}}}} = ({d_kiessig_m*1e9:.1f} \pm {dd_kiessig_m*1e9:.1f})\,\mathrm{{nm}}$)"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_FILE, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot gespeichert:       {PLOT_FILE}")


if __name__ == "__main__":
    main()