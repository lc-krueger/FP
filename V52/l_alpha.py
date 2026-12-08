import math
from scipy.constants import c

epsilon_r = 2.25

# Messwerte
delta_t_ns = [16, 32, 118]
delta_t_fehler_ns = [2, 2, 2]

U_ein_mV = [960, 1010, 904]
U_ein_fehler_mV = [40, 40, 40]

U_refl_mV = [376, 552, 200]
U_refl_fehler_mV = [40, 40, 40]


def latex_sci(wert):
    """Formatiert eine Zahl mit drei signifikanten Stellen als LaTeX-Zehnerpotenz."""
    mantisse, exponent = f"{wert:.2e}".split("e")
    return rf"{mantisse}\cdot 10^{{{int(exponent)}}}"


zeilen = []

for i in range(3):
    # Messzeit und Fehler von ns in s umrechnen
    dt = delta_t_ns[i] * 1e-9
    sigma_dt = delta_t_fehler_ns[i] * 1e-9

    # Leitungslänge und Fehler
    laenge = c * dt / (2 * math.sqrt(epsilon_r))
    sigma_laenge = c * sigma_dt / (2 * math.sqrt(epsilon_r))

    # Spannungen und Fehler in mV
    Ue = U_ein_mV[i]
    sigma_Ue = U_ein_fehler_mV[i]
    Ur = U_refl_mV[i]
    sigma_Ur = U_refl_fehler_mV[i]

    # Dämpfungskonstante
    logarithmus = math.log(Ue / Ur)
    alpha = logarithmus / (2 * laenge)

    # Gaußsche Fehlerfortpflanzung für alpha
    sigma_alpha = (1 / (2 * laenge)) * math.sqrt(
        (sigma_Ue / Ue) ** 2
        + (sigma_Ur / Ur) ** 2
        + (logarithmus * sigma_laenge / laenge) ** 2
    )

    zeile = (
        rf"{i + 1}"
        rf" & ${delta_t_ns[i]} \pm {delta_t_fehler_ns[i]}$"
        rf" & ${U_ein_mV[i]} \pm {U_ein_fehler_mV[i]}$"
        rf" & ${U_refl_mV[i]} \pm {U_refl_fehler_mV[i]}$"
        rf" & ${latex_sci(laenge)} \pm {latex_sci(sigma_laenge)}$"
        rf" & ${latex_sci(alpha)} \pm {latex_sci(sigma_alpha)}$"
        + r" \\"
    )
    zeilen.append(zeile)


latex_tabelle = [
    r"\begin{table}[H]",
    r"    \centering",
    r"    \begin{tabular}{cccccc}",
    r"        \toprule",
    r"        \# & $\Delta t$ / ns & $U_{\mathrm{ein}}$ / mV "
    r"& $U_{\mathrm{refl}}$ / mV & $l$ / m "
    r"& $\alpha$ / $\mathrm{m}^{-1}$ \\",
    r"        \midrule",
    *zeilen,
    r"        \bottomrule",
    r"    \end{tabular}",
    r"    \caption{Messwerte und berechnete Leitungslängen sowie Dämpfungskonstanten.}",
    r"    \label{tab:daempfung}",
    r"\end{table}",
]

print("\n".join(latex_tabelle))