import json
import os
import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
from scipy.optimize import curve_fit # type: ignore


DATA_FILE = os.path.join("data", "detektorscan.uxd")
PLOT_FILE = os.path.join("plots", "detektorscan.pdf")
RESULT_FILE = os.path.join("results", "aufgabe_a.json")

# Optional: Fit-Bereich einschränken, z.B. (-0.3, 0.3) in Grad, oder None für alle Daten
FIT_RANGE = None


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


def gaussian(alpha, A, mu, sigma, b):
    """Gaußfunktion mit konstantem Untergrund b."""
    return A * np.exp(-0.5 * ((alpha - mu) / sigma) ** 2) + b



def main():
    os.makedirs(os.path.dirname(PLOT_FILE) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(RESULT_FILE) or ".", exist_ok=True)

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"Messdatei nicht gefunden: '{DATA_FILE}'. "
            f"Bitte .uxd-Datei in den Ordner 'data/' legen."
        )

    alpha, intensity = load_uxd(DATA_FILE)

    # Optionalen Fit-Bereich anwenden
    if FIT_RANGE is not None:
        mask = (alpha >= FIT_RANGE[0]) & (alpha <= FIT_RANGE[1])
        a_fit, I_fit = alpha[mask], intensity[mask]
    else:
        a_fit, I_fit = alpha, intensity

    # Startwerte für den Gauß-Fit automatisch schätzen
    b0 = float(np.percentile(I_fit, 10))
    A0 = float(np.max(I_fit) - b0)
    mu0 = float(a_fit[np.argmax(I_fit)])
    above_half = a_fit[I_fit > b0 + 0.5 * A0]
    sigma0 = float((above_half.max() - above_half.min()) / 2.355) if len(above_half) > 1 else 0.05
    sigma0 = max(sigma0, 1e-3)

    popt, pcov = curve_fit(
        gaussian,
        a_fit,
        I_fit,
        p0=[A0, mu0, sigma0, b0],
        maxfev=10000,
    )
    perr = np.sqrt(np.diag(pcov))

    A, mu, sigma, b = popt
    sigma = abs(sigma)
    dA, dmu, dsigma, db = perr

    # Maximale Intensität inkl. Kovarianz zwischen A und b
    I_max = A + b
    dI_max = float(np.sqrt(pcov[0, 0] + pcov[3, 3] + 2.0 * pcov[0, 3]))

    # Halbwertsbreite (FWHM = 2 * sqrt(2 * ln(2)) * sigma)
    fwhm_factor = 2.0 * np.sqrt(2.0 * np.log(2.0))
    fwhm = fwhm_factor * sigma
    dfwhm = fwhm_factor * dsigma

    # Fläche a = A * sqrt(2*pi) * sigma
    area_a = A * np.sqrt(2.0 * np.pi) * sigma

    # Ergebnisse ausgeben
    print("=" * 64)
    print("AUFGABE (a): DETEKTORSCAN (GAUSS-FIT)")
    print("=" * 64)
    print(f"  Amplitude A   = ({A:.4e} +- {dA:.2e}) Counts/s")
    print(f"  Untergrund b  = ({b:.4e} +- {db:.2e}) Counts/s")
    print(f"  Zentrum mu    = ({mu:.5f} +- {dmu:.5f}) deg")
    print(f"  Breite sigma  = ({sigma:.5f} +- {dsigma:.5f}) deg")
    print(f"  Fläche a      = {area_a:.4e} Counts*deg/s")
    print("-" * 64)
    print(f"  I_max         = ({I_max:.4e} +- {dI_max:.2e}) Counts/s")
    print(f"  FWHM          = ({fwhm:.5f} +- {dfwhm:.5f}) deg")
    print("=" * 64)

    # Ergebnisse für nachfolgende Skripte speichern
    results = {
        "I_max": float(I_max),
        "dI_max": float(dI_max),
        "fwhm_deg": float(fwhm),
        "dfwhm_deg": float(dfwhm),
        "A": float(A),
        "dA": float(dA),
        "mu_deg": float(mu),
        "dmu_deg": float(dmu),
        "sigma_deg": float(sigma),
        "dsigma_deg": float(dsigma),
        "b": float(b),
        "db": float(db),
    }
    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Ergebnisse gespeichert in: {RESULT_FILE}")

    # Plot erstellen
    plt.rcParams.update({
        "figure.figsize": (7.2, 4.5),
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.35,
    })

    alpha_fine = np.linspace(alpha.min(), alpha.max(), 600)
    I_model = gaussian(alpha_fine, A, mu, sigma, b)
    half_height = b + 0.5 * A

    fig, ax = plt.subplots()
    ax.plot(alpha, intensity, "x", color="#1f4e79", ms=5.5, label="Messdaten")
    ax.plot(alpha_fine, I_model, "-", color="#c0392b", lw=1.8, label="Gauß-Anpassung")
    ax.axvline(mu - fwhm / 2.0, color="#27ae60", ls="--", lw=1.2,
               label=rf"$\mathrm{{FWHM}} = ({fwhm:.4f} \pm {dfwhm:.4f})^\circ$")
    ax.axvline(mu + fwhm / 2.0, color="#27ae60", ls="--", lw=1.2)
    ax.hlines(half_height, mu - fwhm / 2.0, mu + fwhm / 2.0,
              colors="#27ae60", lw=1.5)

    ax.set_xlabel(r"Detektorwinkel $\alpha$ / $^\circ$")
    ax.set_ylabel(r"Intensität $I$ / (Counts/s)")
    ax.set_title("Detektorscan mit Gauß-Anpassung")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_FILE, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot gespeichert in:       {PLOT_FILE}")

if __name__ == "__main__":
    main()