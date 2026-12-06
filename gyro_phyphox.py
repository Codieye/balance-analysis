"""
gyro_phyphox.py
================
Analyse de données d'équilibre à partir de capteurs gyroscopiques (Phyphox)
ou d'un logiciel d'analyse vidéo (Kinovea).

Protocole :
  - Capteur Phyphox (gyroscope smartphone) → intégration trapézoïdale → angle cumulé
  - Kinovea (angle vidéo) → inclinaison = 90° - angle mesuré

Usage Google Colab :
    from gyro_phyphox import analyze_file
    from google.colab import files
    uploaded = files.upload()
    for filename in uploaded:
        analyze_file(filename)
"""

from __future__ import annotations

import os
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

EQUILIBRIUM_MIN_DEG: float = 8.0    # seuil bas pour la détection d'équilibre (°)
EQUILIBRIUM_MAX_DEG: float = 45.0   # seuil haut pour la détection d'équilibre (°)
EQUILIBRIUM_WINDOW: int = 30        # nb de points consécutifs en équilibre requis
EQUILIBRIUM_DURATION_S: float = 30.0  # durée minimale pour "Réussi" (secondes)
INCLINATION_RANGE: tuple[float, float] = (0.0, 90.0)  # plage d'inclinaison valide

# Colonnes Phyphox attendues
PHYPHOX_TIME_COL = "Temps (s)"
PHYPHOX_GYRO_COL = "Gyroscope x (rad/s)"

# Colonnes Kinovea attendues (après renommage)
KINOVEA_TIME_COL = "Temps (s)"
KINOVEA_ANGLE_COL = "Angle (degrés)"
KINOVEA_REFERENCE_DEG: float = 90.0  # Kinovea mesure depuis la verticale


# ─── Détection du type de capteur ──────────────────────────────────────────────

def _detect_sensor_type(df: pd.DataFrame) -> str:
    """
    Détermine si le fichier provient de Phyphox (gyroscope) ou Kinovea (vidéo).

    Returns
    -------
    "phyphox" | "kinovea"
    """
    cols = set(df.columns)
    if PHYPHOX_GYRO_COL in cols:
        return "phyphox"
    return "kinovea"


# ─── Pipeline Phyphox ──────────────────────────────────────────────────────────

def _process_phyphox(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule l'inclinaison à partir du gyroscope Phyphox par intégration trapézoïdale.

    Paramètres d'entrée :
        df : DataFrame avec colonnes 'Temps (s)' et 'Gyroscope x (rad/s)'

    Retourne :
        DataFrame enrichi avec colonnes d'angle, d'inclinaison et d'équilibre.
    """
    data = df[[PHYPHOX_TIME_COL, PHYPHOX_GYRO_COL]].copy().dropna()

    # Intégration trapézoïdale : variation d'angle entre deux mesures consécutives
    dt = data[PHYPHOX_TIME_COL].shift(-1) - data[PHYPHOX_TIME_COL]
    gyro_avg = (data[PHYPHOX_GYRO_COL].shift(-1) + data[PHYPHOX_GYRO_COL]) / 2
    data["Variation d'angle"] = -gyro_avg * dt

    # Angle cumulé et conversion en degrés
    data["Angle (rad)"] = data["Variation d'angle"].cumsum()
    data["Angle (°)"] = -(data["Angle (rad)"] * 180 / np.pi)

    # Inclinaison relative au premier angle (remise à zéro)
    data["Inclinaison (°)"] = data["Angle (°)"] - data["Angle (°)"].iloc[0]

    # Filtrage sur la plage valide
    data = data[
        (data["Inclinaison (°)"] >= INCLINATION_RANGE[0]) &
        (data["Inclinaison (°)"] <= INCLINATION_RANGE[1])
    ].copy()

    return data


# ─── Pipeline Kinovea ──────────────────────────────────────────────────────────

def _process_kinovea(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule l'inclinaison à partir des angles vidéo Kinovea.

    Kinovea mesure l'angle depuis la verticale (référence 90°).
    Inclinaison = 90° − angle mesuré.

    Paramètres d'entrée :
        df : DataFrame brut (sans en-tête) avec le temps en colonne 0 et l'angle en colonne 1.

    Retourne :
        DataFrame enrichi avec colonnes d'inclinaison et d'équilibre.
    """
    # Lecture Kinovea : pas d'en-tête, skip 4 premières lignes de métadonnées
    data = df.iloc[4:, [0, 1]].copy()
    data.columns = [KINOVEA_TIME_COL, KINOVEA_ANGLE_COL]
    data = data.dropna()

    # Suppression des lignes non numériques
    mask = data[KINOVEA_TIME_COL].astype(str).str.replace(".", "", regex=False).str.isdigit()
    data = data[mask].copy()

    data[KINOVEA_TIME_COL] = pd.to_numeric(data[KINOVEA_TIME_COL])
    data[KINOVEA_ANGLE_COL] = pd.to_numeric(data[KINOVEA_ANGLE_COL])

    # Inclinaison Kinovea : référence à 90°
    data["Inclinaison (°)"] = KINOVEA_REFERENCE_DEG - data[KINOVEA_ANGLE_COL]

    # Filtrage sur la plage valide
    data = data[
        (data["Inclinaison (°)"] >= INCLINATION_RANGE[0]) &
        (data["Inclinaison (°)"] <= INCLINATION_RANGE[1])
    ].copy()

    # Fréquence globale (Hz)
    dt_mean = data[KINOVEA_TIME_COL].diff().mean()
    data["Fréquence (Hz)"] = 1 / dt_mean if dt_mean and dt_mean > 0 else np.nan

    return data


# ─── Détection de l'équilibre ──────────────────────────────────────────────────

def _detect_equilibrium(
    data: pd.DataFrame,
    min_deg: float = EQUILIBRIUM_MIN_DEG,
    max_deg: float = EQUILIBRIUM_MAX_DEG,
    window: int = EQUILIBRIUM_WINDOW,
) -> Optional[float]:
    """
    Détecte la première fenêtre de `window` points consécutifs où l'inclinaison
    reste entre `min_deg` et `max_deg`.

    Returns
    -------
    Temps (s) du début de la première fenêtre d'équilibre, ou None si aucune.
    """
    data = data.reset_index(drop=True)
    in_eq = (data["Inclinaison (°)"] >= min_deg) & (data["Inclinaison (°)"] <= max_deg)

    for i in range(len(data) - window + 1):
        if in_eq.iloc[i : i + window].all():
            return float(data["Temps (s)"].iloc[i])

    return None


def _classify_result(temps_equilibre: Optional[float]) -> str:
    """
    Classifie le résultat du test selon la durée d'équilibre atteinte.

    Returns
    -------
    "Réussi" | "Réussi à moitié" | "Échoué"
    """
    if temps_equilibre is None:
        return "Échoué"
    if temps_equilibre >= EQUILIBRIUM_DURATION_S:
        return "Réussi"
    return "Réussi à moitié"


# ─── Fréquence (Phyphox) ───────────────────────────────────────────────────────

def _compute_frequency(data: pd.DataFrame) -> float:
    """Calcule la fréquence d'échantillonnage moyenne (Hz)."""
    dt_mean = data["Temps (s)"].diff().mean()
    if pd.isna(dt_mean) or dt_mean <= 0:
        return 0.0
    return round(1 / dt_mean, 4)


# ─── Fonction principale ───────────────────────────────────────────────────────

def analyze_file(file_path: str | Path) -> dict:
    """
    Analyse un fichier de données d'équilibre (Phyphox ou Kinovea).

    Paramètres
    ----------
    file_path : chemin vers le fichier Excel (.xlsx ou .xls)

    Retourne
    --------
    dict avec les clés :
        - sensor_type : "phyphox" ou "kinovea"
        - tableau_principal : pd.DataFrame (données brutes enrichies)
        - tableau_secondaire : pd.DataFrame (métriques résumées)
        - test_result : "Réussi" / "Réussi à moitié" / "Échoué"
        - temps_equilibre : float ou None (secondes)

    Effets de bord
    --------------
    Crée 3 fichiers de sortie dans le même répertoire que `file_path` :
        <stem>_tableau_principal.xlsx
        <stem>_tableau_secondaire.xlsx
        <stem>_diagramme.png
    En environnement Colab, les fichiers sont aussi téléchargés automatiquement.
    """
    file_path = Path(file_path)
    stem = file_path.stem

    # ── Lecture ────────────────────────────────────────────────────────────────
    try:
        raw = pd.read_excel(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Fichier introuvable : {file_path}")

    sensor = _detect_sensor_type(raw)

    # ── Traitement selon le type de capteur ────────────────────────────────────
    if sensor == "phyphox":
        data = _process_phyphox(raw)
        freq = _compute_frequency(data)
        inclination_col = "Inclinaison (°)"
        tableau_principal = data[[
            "Temps (s)", "Gyroscope x (rad/s)", "Angle (°)", inclination_col
        ]].copy()
        tableau_principal["Fréquence (Hz)"] = freq
    else:
        data = _process_kinovea(raw)
        freq = data["Fréquence (Hz)"].iloc[0] if "Fréquence (Hz)" in data.columns else 0.0
        inclination_col = "Inclinaison (°)"
        tableau_principal = data[[
            "Temps (s)", "Angle (degrés)", inclination_col, "Fréquence (Hz)"
        ]].copy()

    # ── Équilibre ──────────────────────────────────────────────────────────────
    temps_equilibre = _detect_equilibrium(data)
    test_result = _classify_result(temps_equilibre)
    successful_count = 1 if test_result == "Réussi" else 0

    # ── Métriques supplémentaires ──────────────────────────────────────────────
    nombre_lignes = len(data)
    temps_apprentissage = float(data["Temps (s)"].iloc[-1]) if nombre_lignes > 0 else 0.0

    time_first_inclination: Optional[float] = None
    for _, row in data.iterrows():
        if row[inclination_col] > 3:
            time_first_inclination = float(row["Temps (s)"])
            break

    time_first_fall: Optional[float] = None
    for _, row in data.iterrows():
        if row[inclination_col] > 14:
            time_first_fall = float(row["Temps (s)"])
            break

    # ── Tableau secondaire ─────────────────────────────────────────────────────
    tableau_secondaire = pd.DataFrame({
        "Description": [
            "Nombre de lignes",
            "Capteur détecté",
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
            sensor,
            round(temps_apprentissage, 3),
            round(temps_apprentissage / 60, 3) if temps_apprentissage > 0 else 0,
            round(freq, 4) if nombre_lignes > 0 else 0,
            time_first_inclination if time_first_inclination is not None else "Non détecté",
            time_first_fall if time_first_fall is not None else "Non détecté",
            test_result,
            successful_count,
        ],
    })

    # ── Affichage console ──────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"Fichier  : {file_path.name}")
    print(f"Capteur  : {sensor}")
    print(f"Résultat : {test_result}")
    print(f"Équilibre à : {temps_equilibre} s" if temps_equilibre else "Équilibre : non atteint")
    print(tableau_secondaire.to_string(index=False))

    # ── Graphique ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(data["Temps (s)"], data[inclination_col], linewidth=1.5, label="Inclinaison (°)")
    ax.axhspan(EQUILIBRIUM_MIN_DEG, EQUILIBRIUM_MAX_DEG, alpha=0.1, color="green", label="Zone d'équilibre")
    if temps_equilibre is not None:
        ax.axvline(temps_equilibre, color="green", linestyle="--", label=f"Équilibre @ {temps_equilibre:.1f}s")
    ax.set_xlabel("Temps (s)")
    ax.set_ylabel("Inclinaison (°)")
    ax.set_title(f"Évolution de l'inclinaison — {file_path.name}  [{test_result}]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    # ── Sauvegarde ─────────────────────────────────────────────────────────────
    out_dir = file_path.parent
    path_principal = out_dir / f"{stem}_tableau_principal.xlsx"
    path_secondaire = out_dir / f"{stem}_tableau_secondaire.xlsx"
    path_diag = out_dir / f"{stem}_diagramme.png"

    tableau_principal.to_excel(path_principal, index=False)
    tableau_secondaire.to_excel(path_secondaire, index=False)
    fig.savefig(path_diag, dpi=150)
    plt.close(fig)

    print(f"\nFichiers créés :")
    print(f"  {path_principal.name}")
    print(f"  {path_secondaire.name}")
    print(f"  {path_diag.name}")

    # ── Téléchargement Colab ───────────────────────────────────────────────────
    if _IN_COLAB:
        for p in [path_principal, path_secondaire, path_diag]:
            colab_files.download(str(p))

    return {
        "sensor_type": sensor,
        "tableau_principal": tableau_principal,
        "tableau_secondaire": tableau_secondaire,
        "test_result": test_result,
        "temps_equilibre": temps_equilibre,
    }


# ─── Exemple d'utilisation ─────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage : python gyro_phyphox.py <fichier.xlsx> [fichier2.xlsx ...]")
        sys.exit(1)

    for fp in sys.argv[1:]:
        try:
            analyze_file(fp)
        except Exception as e:
            print(f"[ERREUR] {fp} : {e}")
