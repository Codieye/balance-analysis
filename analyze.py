"""
analyze.py
==========
Outil unifié d'analyse d'équilibre — Phyphox & Kinovea.

Fusionne les logiques de gyro_phyphox.py et kinovea.py en un seul pipeline
avec détection automatique du type de capteur. Peut analyser un ou plusieurs
fichiers en une seule commande.

Usage Google Colab
------------------
    from analyze import analyze_file, analyze_batch
    from google.colab import files
    uploaded = files.upload()
    results = analyze_batch(list(uploaded.keys()))

Usage CLI
---------
    python analyze.py fichier.xlsx
    python analyze.py donnees1.xlsx donnees2.xlsx
    python analyze.py --help
"""

from __future__ import annotations

import argparse
import sys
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


# ══════════════════════════════════════════════════════════════════════════════
# Constantes globales
# ══════════════════════════════════════════════════════════════════════════════

# Colonnes Phyphox
PHYPHOX_TIME_COL  = "Temps (s)"
PHYPHOX_GYRO_COL  = "Gyroscope x (rad/s)"
PHYPHOX_ALT_TIME  = "Time (s)"            # certaines versions exportent en anglais

# Colonnes Kinovea
KINOVEA_SKIP_ROWS    = 4
KINOVEA_REFERENCE_DEG: float = 90.0

# Seuils d'analyse
EQUILIBRIUM_MAX_DEG:  float = 40.0  # inclinaison max pour être "en équilibre" (°)
EQUILIBRIUM_WINDOW:   int   = 30    # nb de points consécutifs requis
EQUILIBRIUM_DURATION: float = 30.0  # durée pour "Réussi" (s)
FALL_THRESHOLD_DEG:   float = 14.0  # seuil de première chute (°)
INCLINATION_RANGE:    tuple[float, float] = (0.0, 90.0)


# ══════════════════════════════════════════════════════════════════════════════
# Détection du type de capteur
# ══════════════════════════════════════════════════════════════════════════════

def _detect_sensor(file_path: Path) -> str:
    """
    Détecte le type de capteur à partir du contenu du fichier Excel.

    Heuristiques :
    - Si le fichier contient "Gyroscope x" → Phyphox
    - Sinon (peu de colonnes, format tabulaire sans en-tête clair) → Kinovea

    Returns
    -------
    "phyphox" ou "kinovea"
    """
    try:
        raw = pd.read_excel(file_path, nrows=10)
        cols_str = " ".join(str(c) for c in raw.columns).lower()
        if "gyroscope" in cols_str or "angular" in cols_str:
            return "phyphox"
        # Kinovea exporte des fichiers sans en-tête standard
        return "kinovea"
    except Exception:
        return "kinovea"


# ══════════════════════════════════════════════════════════════════════════════
# Chargement et traitement — Phyphox
# ══════════════════════════════════════════════════════════════════════════════

def _load_phyphox(file_path: Path) -> pd.DataFrame:
    """Charge un fichier Phyphox et normalise les noms de colonnes."""
    df = pd.read_excel(file_path)

    # Phyphox peut exporter avec des noms FR ou EN
    rename_map = {}
    for col in df.columns:
        col_low = str(col).lower()
        if "time" in col_low or "temps" in col_low:
            rename_map[col] = "Temps (s)"
        elif "gyroscope" in col_low or "angular" in col_low:
            rename_map[col] = "Gyroscope x (rad/s)"
    df = df.rename(columns=rename_map)

    required = ["Temps (s)", "Gyroscope x (rad/s)"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Colonne manquante : {col!r} (colonnes trouvées : {list(df.columns)})")

    df = df[required].dropna().reset_index(drop=True)
    df["Temps (s)"] = pd.to_numeric(df["Temps (s)"])
    df["Gyroscope x (rad/s)"] = pd.to_numeric(df["Gyroscope x (rad/s)"])
    return df


def _process_phyphox(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule l'angle d'inclinaison depuis les données gyroscopiques.

    Méthode : intégration trapézoïdale de la vitesse angulaire.
    Signe négatif pour compenser la convention d'axe Phyphox.
    """
    df = df.copy()

    df["Variation d'angle"] = (
        -(df["Gyroscope x (rad/s)"].shift(-1) + df["Gyroscope x (rad/s)"]) / 2
        * (df["Temps (s)"].shift(-1) - df["Temps (s)"])
    )
    df["Angle (rad)"]     = df["Variation d'angle"].cumsum()
    df["Angle (°)"]       = -(df["Angle (rad)"] * 180 / np.pi)
    df["Inclinaison (°)"] = df["Angle (°)"] - df["Angle (°)"].iloc[0]
    df["Fréquence (Hz)"]  = 1 / df["Temps (s)"].diff()

    # Filtrage de la plage valide
    df = df[
        (df["Inclinaison (°)"] >= INCLINATION_RANGE[0]) &
        (df["Inclinaison (°)"] <= INCLINATION_RANGE[1])
    ].reset_index(drop=True)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Chargement et traitement — Kinovea
# ══════════════════════════════════════════════════════════════════════════════

def _load_kinovea(file_path: Path) -> pd.DataFrame:
    """Charge un fichier Kinovea (4 lignes de métadonnées à ignorer)."""
    raw = pd.read_excel(file_path, header=None)
    df = raw.iloc[KINOVEA_SKIP_ROWS:, [0, 1]].copy()
    df.columns = ["Temps (s)", "Angle (degrés)"]
    df = df.dropna()
    # Suppression des lignes non-numériques (en-têtes intercalés par Kinovea)
    is_numeric = df["Temps (s)"].astype(str).str.replace(".", "", regex=False).str.isdigit()
    df = df[is_numeric].copy()
    df["Temps (s)"]     = pd.to_numeric(df["Temps (s)"])
    df["Angle (degrés)"] = pd.to_numeric(df["Angle (degrés)"])
    return df.reset_index(drop=True)


def _process_kinovea(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule l'inclinaison corporelle depuis les angles Kinovea.

    Inclinaison = 90° − angle Kinovea (référence verticale = 90°).
    """
    df = df.copy()
    df["Inclinaison (°)"] = KINOVEA_REFERENCE_DEG - df["Angle (degrés)"]
    dt = df["Temps (s)"].diff().mean()
    df["Fréquence (Hz)"] = round(1 / dt, 4) if dt and dt > 0 else 0.0

    df = df[
        (df["Inclinaison (°)"] >= INCLINATION_RANGE[0]) &
        (df["Inclinaison (°)"] <= INCLINATION_RANGE[1])
    ].reset_index(drop=True)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Algorithmes communs
# ══════════════════════════════════════════════════════════════════════════════

def _detect_equilibrium(
    data: pd.DataFrame,
    max_deg: float = EQUILIBRIUM_MAX_DEG,
    window: int    = EQUILIBRIUM_WINDOW,
) -> Optional[float]:
    """
    Cherche la première fenêtre de `window` points consécutifs avec
    inclinaison ≤ `max_deg`.

    Returns
    -------
    Temps (s) du début de la fenêtre, ou None si non trouvée.
    """
    in_eq = data["Inclinaison (°)"] <= max_deg
    for i in range(len(data) - window + 1):
        if in_eq.iloc[i : i + window].all():
            return float(data["Temps (s)"].iloc[i])
    return None


def _first_time_above(data: pd.DataFrame, threshold: float) -> Optional[float]:
    """Retourne le premier temps où l'inclinaison dépasse `threshold`."""
    idx = data[data["Inclinaison (°)"] > threshold].index
    return float(data.loc[idx[0], "Temps (s)"]) if len(idx) > 0 else None


def _classify_result(temps_equilibre: Optional[float]) -> str:
    """Classe le résultat du test selon la durée avant équilibre."""
    if temps_equilibre is None:
        return "Échoué"
    if temps_equilibre >= EQUILIBRIUM_DURATION:
        return "Réussi"
    return "Réussi à moitié"


# ══════════════════════════════════════════════════════════════════════════════
# Visualisation
# ══════════════════════════════════════════════════════════════════════════════

def _build_figure(
    data: pd.DataFrame,
    sensor_type: str,
    file_name: str,
    test_result: str,
    temps_equilibre: Optional[float],
) -> plt.Figure:
    """Crée le graphique d'inclinaison avec zones et seuils annotés."""
    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(data["Temps (s)"], data["Inclinaison (°)"],
            linewidth=1.5, color="#2c7bb6", label="Inclinaison (°)")

    # Zone d'équilibre (0–EQUILIBRIUM_MAX_DEG)
    ax.axhspan(0, EQUILIBRIUM_MAX_DEG, alpha=0.07, color="green")
    ax.axhline(EQUILIBRIUM_MAX_DEG, color="green", linestyle="--", linewidth=1,
               label=f"Seuil équilibre ({EQUILIBRIUM_MAX_DEG}°)")
    ax.axhline(FALL_THRESHOLD_DEG, color="orange", linestyle=":", linewidth=1,
               label=f"Seuil première chute ({FALL_THRESHOLD_DEG}°)")

    if temps_equilibre is not None:
        ax.axvline(temps_equilibre, color="green", linestyle="-.", linewidth=1.2,
                   label=f"Équilibre @ {temps_equilibre:.1f} s")

    ax.set_xlabel("Temps (s)")
    ax.set_ylabel("Inclinaison (°)")
    sensor_label = "Phyphox" if sensor_type == "phyphox" else "Kinovea"
    ax.set_title(f"[{sensor_label}]  {file_name}  —  {test_result}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Fonction principale — un fichier
# ══════════════════════════════════════════════════════════════════════════════

def analyze_file(
    file_path: str | Path,
    output_prefix: Optional[str] = None,
) -> dict:
    """
    Analyse un fichier Excel (Phyphox ou Kinovea) et génère les sorties.

    Paramètres
    ----------
    file_path : chemin vers le fichier
    output_prefix : préfixe des fichiers de sortie (défaut = stem du fichier)

    Retourne
    --------
    dict avec :
        sensor_type        : "phyphox" | "kinovea"
        tableau_principal  : pd.DataFrame
        tableau_secondaire : pd.DataFrame
        test_result        : str
        temps_equilibre    : float | None

    Effets de bord
    --------------
    Crée dans le même répertoire que `file_path` :
        <prefix>_tableau_principal.xlsx
        <prefix>_tableau_secondaire.xlsx
        <prefix>_diagramme.png
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {file_path}")

    prefix = output_prefix or file_path.stem

    # ── Détection et traitement ────────────────────────────────────────────────
    sensor_type = _detect_sensor(file_path)

    if sensor_type == "phyphox":
        raw  = _load_phyphox(file_path)
        data = _process_phyphox(raw)
        time_col  = "Temps (s)"
        extra_col = "Gyroscope x (rad/s)"
    else:
        raw  = _load_kinovea(file_path)
        data = _process_kinovea(raw)
        time_col  = "Temps (s)"
        extra_col = "Angle (degrés)"

    # ── Métriques ──────────────────────────────────────────────────────────────
    freq              = float(data["Fréquence (Hz)"].mean()) if "Fréquence (Hz)" in data else 0.0
    nombre_lignes     = len(data)
    temps_total       = float(data[time_col].iloc[-1]) if nombre_lignes > 0 else 0.0
    temps_equilibre   = _detect_equilibrium(data)
    test_result       = _classify_result(temps_equilibre)
    time_first_incl   = _first_time_above(data, 3.0)
    time_first_fall   = _first_time_above(data, FALL_THRESHOLD_DEG)
    successful_count  = 1 if test_result == "Réussi" else 0

    # ── Tableaux ───────────────────────────────────────────────────────────────
    keep_cols = [time_col, "Inclinaison (°)", "Fréquence (Hz)"]
    if extra_col in data.columns:
        keep_cols.insert(1, extra_col)
    tableau_principal = data[[c for c in keep_cols if c in data.columns]].copy()

    tableau_secondaire = pd.DataFrame({
        "Description": [
            "Capteur détecté",
            "Nombre de points",
            "Durée totale (s)",
            "Durée totale (min)",
            "Fréquence (Hz)",
            "Première inclinaison > 3° (s)",
            f"Première chute > {FALL_THRESHOLD_DEG}° (s)",
            "Résultat du test",
            "Périodes d'équilibre ≥ 30 s",
        ],
        "Valeur": [
            "Phyphox" if sensor_type == "phyphox" else "Kinovea",
            nombre_lignes,
            round(temps_total, 3),
            round(temps_total / 60, 3) if temps_total > 0 else 0,
            round(freq, 4),
            time_first_incl  if time_first_incl  is not None else "Non détecté",
            time_first_fall  if time_first_fall  is not None else "Non détecté",
            test_result,
            successful_count,
        ],
    })

    # ── Affichage console ──────────────────────────────────────────────────────
    print(f"\n{'═'*55}")
    print(f" {file_path.name}")
    print(f" Capteur : {'Phyphox' if sensor_type == 'phyphox' else 'Kinovea'}"
          f"   |   Résultat : {test_result}")
    if temps_equilibre is not None:
        print(f" Équilibre atteint @ {temps_equilibre:.1f} s")
    else:
        print(" Équilibre non atteint")
    print(tableau_secondaire.to_string(index=False))

    # ── Graphique ──────────────────────────────────────────────────────────────
    fig = _build_figure(data, sensor_type, file_path.name, test_result, temps_equilibre)

    # ── Sauvegarde ─────────────────────────────────────────────────────────────
    out_dir = file_path.parent
    path_principal  = out_dir / f"{prefix}_tableau_principal.xlsx"
    path_secondaire = out_dir / f"{prefix}_tableau_secondaire.xlsx"
    path_diag       = out_dir / f"{prefix}_diagramme.png"

    tableau_principal.to_excel(path_principal, index=False)
    tableau_secondaire.to_excel(path_secondaire, index=False)
    fig.savefig(path_diag, dpi=150)
    plt.close(fig)

    print(f"\n Fichiers créés :")
    for p in [path_principal, path_secondaire, path_diag]:
        print(f"   {p.name}")

    if _IN_COLAB:
        for p in [path_principal, path_secondaire, path_diag]:
            colab_files.download(str(p))

    return {
        "sensor_type":        sensor_type,
        "tableau_principal":  tableau_principal,
        "tableau_secondaire": tableau_secondaire,
        "test_result":        test_result,
        "temps_equilibre":    temps_equilibre,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Analyse par lot
# ══════════════════════════════════════════════════════════════════════════════

def analyze_batch(file_paths: list[str | Path]) -> list[dict]:
    """
    Analyse plusieurs fichiers et retourne la liste des résultats.

    Exemple
    -------
    >>> results = analyze_batch(["session1.xlsx", "session2.xlsx"])
    >>> for r in results:
    ...     print(r["test_result"])
    """
    results = []
    for i, fp in enumerate(file_paths, start=1):
        fp = Path(fp)
        try:
            result = analyze_file(fp, output_prefix=f"analyse_{i:02d}_{fp.stem}")
            results.append(result)
        except Exception as exc:
            print(f"\n[ERREUR] {fp.name} : {exc}")
            results.append({"file": str(fp), "error": str(exc)})
    return results


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="analyze.py",
        description="Analyse d'équilibre — Phyphox & Kinovea (détection automatique)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples :
  python analyze.py session.xlsx
  python analyze.py *.xlsx
  python analyze.py donnees1.xlsx donnees2.xlsx

Formats supportés :
  - Phyphox : Excel avec colonnes "Temps (s)" et "Gyroscope x (rad/s)"
  - Kinovea  : Excel avec 4 lignes d'en-tête, colonne angle vidéo
        """,
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Fichier(s) Excel à analyser (.xlsx)",
    )
    args = parser.parse_args()

    if len(args.files) == 1:
        try:
            analyze_file(args.files[0])
        except Exception as e:
            print(f"[ERREUR] {e}", file=sys.stderr)
            sys.exit(1)
    else:
        analyze_batch(args.files)
