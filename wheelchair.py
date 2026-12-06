"""
wheelchair.py
=============
Prototype original d'analyse d'équilibre en fauteuil roulant (Phyphox).

Ce fichier est la version nettoyée et documentée du script initial développé
pour le projet Chaise Roulante à JUNIA (février 2025). Il conserve la logique
d'origine sous forme de script plat, sans fonction wrapper, pour référence
historique et lisibilité.

Données d'entrée : fichier Excel Phyphox avec colonnes de temps et gyroscope.
Sortie : deux tableaux Excel + un graphique d'inclinaison.

Usage Google Colab :
    1. Exécuter les cellules dans l'ordre.
    2. Modifier FILE_PATH si nécessaire.
    3. Les fichiers de sortie sont sauvegardés dans Google Drive.
"""

# ─── Imports ───────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from google.colab import drive

# ─── Configuration ─────────────────────────────────────────────────────────────

FILE_PATH = '/content/gyro3.6.xlsx'       # chemin du fichier Phyphox dans Colab
DRIVE_OUTPUT_DIR = '/content/drive/MyDrive/'  # répertoire de sortie Google Drive
FALL_THRESHOLD_DEG = 30.0                 # seuil d'inclinaison pour la détection de chute (°)

# ─── Montage Google Drive ───────────────────────────────────────────────────────

drive.mount('/content/drive')

# ─── Chargement des données ────────────────────────────────────────────────────

data = pd.read_excel(FILE_PATH)

# Renommage des colonnes (Phyphox exporte avec des noms variables selon la langue)
data.columns = ["Time (s)", "Gyroscope x (rad/s)"]

# ─── Intégration trapézoïdale ──────────────────────────────────────────────────
# Calcul de la variation d'angle entre deux instants successifs :
#   Δθ = -(ω[i] + ω[i+1]) / 2 × (t[i+1] - t[i])
# Le signe négatif compense la convention d'axe du capteur Phyphox.

data["Variation d'angle"] = (
    -(data["Gyroscope x (rad/s)"].shift(-1) + data["Gyroscope x (rad/s)"]) / 2
    * (data["Time (s)"].shift(-1) - data["Time (s)"])
)

# ─── Angle cumulé ─────────────────────────────────────────────────────────────

data["Angle (rad)"] = data["Variation d'angle"].cumsum()
data["Angle (°)"]   = -(data["Angle (rad)"] * 180 / np.pi)

# ─── Inclinaison relative ──────────────────────────────────────────────────────
# L'inclinaison est calculée par rapport à la position initiale (t=0).

data["Inclinaison (°)"] = data["Angle (°)"] - data["Angle (°)"][0]

# ─── Fréquence d'échantillonnage ───────────────────────────────────────────────

data["Fréquence (Hz)"] = 1 / data["Time (s)"].diff()

# ─── Tableau secondaire (résumé) ───────────────────────────────────────────────

tableau_secondaire = data[["Time (s)", "Inclinaison (°)"]].copy()

# ─── Détection de la première chute ───────────────────────────────────────────

chute_index = data[data["Inclinaison (°)"] > FALL_THRESHOLD_DEG].index.min()
temps_premiere_chute = (
    data.loc[chute_index, "Time (s)"]
    if pd.notna(chute_index)
    else None
)

print(f"Première chute (>{FALL_THRESHOLD_DEG}°) : "
      f"{temps_premiere_chute:.2f} s" if temps_premiere_chute else "Non détectée")

# ─── Graphique ─────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(data["Time (s)"], data["Inclinaison (°)"], linewidth=1.5)
ax.axhline(FALL_THRESHOLD_DEG, color="red", linestyle="--",
           label=f"Seuil de chute ({FALL_THRESHOLD_DEG}°)")
ax.set_xlabel("Temps (s)")
ax.set_ylabel("Inclinaison (°)")
ax.set_title("Variation d'inclinaison — Projet Chaise Roulante")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()

# ─── Sauvegarde ────────────────────────────────────────────────────────────────

stem = FILE_PATH.split("/")[-1].replace(".xlsx", "")

path_principal  = f"{DRIVE_OUTPUT_DIR}{stem}_principal.xlsx"
path_secondaire = f"{DRIVE_OUTPUT_DIR}{stem}_secondaire.xlsx"
path_diag       = f"{DRIVE_OUTPUT_DIR}angle_variation_plot.png"

data.to_excel(path_principal, index=False)
tableau_secondaire.to_excel(path_secondaire, index=False)
fig.savefig(path_diag, dpi=150)
plt.show()

print(f"\nFichiers sauvegardés dans Google Drive :")
print(f"  {path_principal}")
print(f"  {path_secondaire}")
print(f"  {path_diag}")
