"""
kinovea.py
==========
Analyse de données d'équilibre à partir de fichiers Kinovea (analyse vidéo de mouvement).

Kinovea exporte les angles en degrés depuis la verticale (référence 90°).
Ce script convertit ces angles en inclinaison corporelle et évalue
si un test d'équilibre a été réussi.

Usage Google Colab :
    from kinovea import analyze_file
    from google.colab import files
    uploaded = files.upload()
    for i, filename in enumerate(uploaded):
        analyze_file(filename, output_filename=f"results_{i+1}")
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from google.colab import files as colab_files
    _IN_COLAB = True
except ImportError:
    _IN_COLAB = False

# ─── Constantes ────────────────────────────────────────────────────────────────

KINOVEA_SKIP_ROWS: int = 4          # lignes de métadonnées à ignorer en début de fichier
KINOVEA_REFERENCE_DEG: float = 90.0 # référence Kinovea (angle vertical = 90°)
EQUILIBRIUM_MAX_DEG: float = 40.0   # seuil d'inclinaison pour considérer l'équilibre (°)
EQUILIBRIUM_WINDOW: int = 30        # nb de points consécutifs en équilibre requis
EQUILIBRIUM_DURATION_S: float = 30.0  # durée minimale pour "Réussi" (secondes)
INCLINATION_RANGE: tuple[float, float] = (0.0, 90.0)  # plage d'inclinaison valide


# ─── Lecture et nettoyage ──────────────────────────────────────────────────────

def _load_kinovea(file_path: Path) -> pd.DataFrame:
    """
    Charge un fichier Excel Kinovea.

    Le format Kinovea n'a pas d'en-tête standard :
    - Les 4 premières lignes sont des métadonnées à ignorer.
    - La colonne 0 = temps (s), la colonne 1 = angle (°).

    Returns
    -------
    DataFrame nettoyé avec colonnes ['Temps (s)', 'Angle (degrés)'].
    """
    raw = pd.read_excel(file_path, header=None)
    data = raw.iloc[KINOVEA_SKIP_ROWS:, [0, 1]].copy()
    data.columns = ["Temps (s)", "Angle (degrés)"]
    data = data.dropna()

    # Suppression des lignes non numériques (Kinovea insère parfois des labels)
    is_numeric = data["Temps (s)"].astype(str).str.replace(".", "", regex=False).str.isdigit()
    data = data[is_numeric].copy()

    data["Temps (s)"] = pd.to_numeric(data["Temps (s)"])
    data["Angle (degrés)"] = pd.to_numeric(data["Angle (degrés)"])

    return data.reset_index(drop=True)


# ─── Calcul de l'inclinaison ───────────────────────────────────────────────────

def _compute_inclination(data: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute la colonne 'Inclinaison (°)' : inclinaison réelle = 90° − angle Kinovea.

    Filtre ensuite sur la plage [0°, 90°].
    """
    data = data.copy()
    data["Inclinaison (°)"] = KINOVEA_REFERENCE_DEG - data["Angle (degrés)"]
    data = data[
        (data["Inclinaison (°)"] >= INCLINATION_RANGE[0]) &
        (data["Inclinaison (°)"] <= INCLINATION_RANGE[1])
    ].reset_index(drop=True)
    return data


# ─── Fréquence ────────────────────────────────────────────────────────────────

def _compute_frequency(data: pd.DataFrame) -> float:
    """Fréquence d'échantillonnage globale (Hz) = 1 / Δt_moyen."""
    dt_mean = data["Temps (s)"].diff().mean()
    if pd.isna(dt_mean) or dt_mean <= 0:
        return 0.0
    return round(1 / dt_mean, 4)


# ─── Détection de l'équilibre ──────────────────────────────────────────────────

def _detect_equilibrium(
    data: pd.DataFrame,
    max_deg: float = EQUILIBRIUM_MAX_DEG,
    window: int = EQUILIBRIUM_WINDOW,
) -> Optional[float]:
    """
    Cherche la première fenêtre de `window` points consécutifs avec
    inclinaison ≤ `max_deg`.

    Returns
    -------
    Temps (s) du début de la première fenêtre, ou None.
    """
    in_eq = data["Inclinaison (°)"] <= max_deg

    for i in range(len(data) - window + 1):
        if in_eq.iloc[i : i + window].all():
            return float(data["Temps (s)"].iloc[i])

    return None


def _classify_result(temps_equilibre: Optional[float]) -> str:
    if temps_equilibre is None:
        return "Échoué"
    if temps_equilibre >= EQUILIBRIUM_DURATION_S:
        return "Réussi"
    return "Réussi à moitié"


# ─── Fonction principale ───────────────────────────────────────────────────────

def analyze_file(file_path: str | Path, output_filename: Optional[str] = None) -> dict:
    """
    Analyse un fichier Kinovea et génère les tableaux de résultats + diagramme.

    Paramètres
    ----------
    file_path : chemin vers le fichier Excel Kinovea
    output_filename : préfixe des fichiers de sortie (défaut = stem du fichier)

    Retourne
    --------
    dict avec les clés :
        - tableau_principal : pd.DataFrame
        - tableau_secondaire : pd.DataFrame
        - test_result : str
        - temps_equilibre : float | None

    Effets de bord
    --------------
    Crée dans le même répertoire :
        <output_filename>_tableau_principal.xlsx
        <output_filename>_tableau_secondaire.xlsx
        <output_filename>_diagramme.png
    """
    file_path = Path(file_path)
    stem = output_filename or file_path.stem

    # ── Chargement et traitement ───────────────────────────────────────────────
    try:
        data = _load_kinovea(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Fichier introuvable : {file_path}")

    data = _compute_inclination(data)
    freq = _compute_frequency(data)
    data["Fréquence (Hz)"] = freq

    # ── Équilibre ──────────────────────────────────────────────────────────────
    temps_equilibre = _detect_equilibrium(data)
    test_result = _classify_result(temps_equilibre)
    successful_count = 1 if test_result == "Réussi" else 0

    # ── Métriques ──────────────────────────────────────────────────────────────
    nombre_lignes = len(data)
    temps_apprentissage = float(data["Temps (s)"].iloc[-1]) if nombre_lignes > 0 else 0.0

    time_first_inclination: Optional[float] = None
    for _, row in data.iterrows():
        if row["Inclinaison (°)"] > 3:
            time_first_inclination = float(row["Temps (s)"])
            break

    time_first_fall: Optional[float] = None
    for _, row in data.iterrows():
        if row["Inclinaison (°)"] > 14:
            time_first_fall = float(row["Temps (s)"])
            break

    # ── Tableaux ───────────────────────────────────────────────────────────────
    tableau_principal = data[[
        "Temps (s)", "Angle (degrés)", "Inclinaison (°)", "Fréquence (Hz)"
    ]].copy()

    tableau_secondaire = pd.DataFrame({
        "Description": [
            "Nombre de lignes",
            "Temps d'apprentissage (s)",
            "Temps d'apprentissage (min)",
            "Fréquence (Hz)",
            "Temps avant première inclinaison > 3° (s)",
            "Temps avant première chute > 14° (s)",
            "Résultat du test",
            "Nombre de périodes d'équilibre ≥ 30s",
        ],
        "Valeur": [
            nombre_lignes,
            round(temps_apprentissage, 3),
            round(temps_apprentissage / 60, 3) if temps_apprentissage > 0 else 0,
            round(freq, 4) if nombre_lignes > 0 else 0,
            time_first_inclination if time_first_inclination is not None else "Non détecté",
            time_first_fall if time_first_fall is not None else "Non détecté",
            test_result,
            successful_count,
        ],
    })

    # ── Console ────────────────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"Fichier  : {file_path.name}")
    print(f"Résultat : {test_result}")
    print(f"Équilibre à : {temps_equilibre} s" if temps_equilibre else "Équilibre : non atteint")
    print(tableau_secondaire.to_string(index=False))

    # ── Graphique ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(data["Temps (s)"], data["Inclinaison (°)"], linewidth=1.5)
    ax.axhline(EQUILIBRIUM_MAX_DEG, color="green", linestyle="--",
               label=f"Seuil équilibre ({EQUILIBRIUM_MAX_DEG}°)")
    if temps_equilibre is not None:
        ax.axvline(temps_equilibre, color="orange", linestyle="--",
                   label=f"Équilibre @ {temps_equilibre:.1f}s")
    ax.set_xlabel("Temps (s)")
    ax.set_ylabel("Inclinaison (°)")
    ax.set_title(f"Inclinaison (Kinovea) — {file_path.name}  [{test_result}]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    # ── Sauvegarde ─────────────────────────────────────────────────────────────
    out_dir = file_path.parent
    path_principal  = out_dir / f"{stem}_tableau_principal.xlsx"
    path_secondaire = out_dir / f"{stem}_tableau_secondaire.xlsx"
    path_diag       = out_dir / f"{stem}_diagramme.png"

    tableau_principal.to_excel(path_principal, index=False)
    tableau_secondaire.to_excel(path_secondaire, index=False)
    fig.savefig(path_diag, dpi=150)
    plt.close(fig)

    print(f"\nFichiers créés :")
    print(f"  {path_principal.name}")
    print(f"  {path_secondaire.name}")
    print(f"  {path_diag.name}")

    if _IN_COLAB:
        for p in [path_principal, path_secondaire, path_diag]:
            colab_files.download(str(p))

    return {
        "tableau_principal": tableau_principal,
        "tableau_secondaire": tableau_secondaire,
        "test_result": test_result,
        "temps_equilibre": temps_equilibre,
    }


# ─── Exemple d'utilisation ─────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage : python kinovea.py <fichier.xlsx> [fichier2.xlsx ...]")
        sys.exit(1)

    for i, fp in enumerate(sys.argv[1:], start=1):
        try:
            analyze_file(fp, output_filename=f"results_{i}")
        except Exception as e:
            print(f"[ERREUR] {fp} : {e}")
