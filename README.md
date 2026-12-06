# Balance Analysis 🏋️

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Codieye/balance-analysis/blob/main/analyze.py)

Outils Python pour l'analyse de données d'équilibre postural, développés dans le cadre d'un projet d'ingénierie médicale à [JUNIA](https://www.junia.com).

Deux sources de données supportées :
- **Phyphox** — application mobile enregistrant les données gyroscopiques du téléphone (vitesse angulaire en rad/s)
- **Kinovea** — logiciel d'analyse vidéo de mouvement exportant des angles (°)

---

## Fonctionnalités

| Fonctionnalité | `analyze.py` | `gyro_phyphox.py` | `kinovea.py` |
|---|:---:|:---:|:---:|
| Détection automatique Phyphox/Kinovea | ✅ | ❌ | ❌ |
| Intégration trapézoïdale (gyroscope) | ✅ | ✅ | — |
| Conversion angle Kinovea → inclinaison | ✅ | — | ✅ |
| Détection fenêtre d'équilibre | ✅ | ✅ | ✅ |
| Classification Réussi / Réussi à moitié / Échoué | ✅ | ✅ | ✅ |
| Graphique annoté | ✅ | ✅ | ✅ |
| Export Excel (tableaux principal + secondaire) | ✅ | ✅ | ✅ |
| Support Google Colab | ✅ | ✅ | ✅ |
| Support CLI | ✅ | ✅ | ✅ |
| Analyse par lot | ✅ | — | — |

---

## Installation

```bash
pip install -r requirements.txt
```

> **Google Colab** : les librairies sont déjà disponibles dans l'environnement Colab. Aucune installation nécessaire.

---

## Utilisation rapide

### Script unifié (recommandé)

```python
# Google Colab
from analyze import analyze_file, analyze_batch
from google.colab import files

uploaded = files.upload()                      # sélectionner le(s) fichier(s)
results = analyze_batch(list(uploaded.keys())) # analyse automatique
```

```bash
# CLI
python analyze.py session.xlsx
python analyze.py phyphox_data.xlsx kinovea_data.xlsx
```

### Scripts spécialisés

```python
# Phyphox uniquement
from gyro_phyphox import analyze_file
result = analyze_file("gyro_data.xlsx")

# Kinovea uniquement
from kinovea import analyze_file
result = analyze_file("kinovea_export.xlsx")
```

---

## Format des fichiers d'entrée

### Phyphox

Fichier Excel exporté directement depuis l'application Phyphox :

| Temps (s) | Gyroscope x (rad/s) |
|---|---|
| 0.00 | 0.012 |
| 0.02 | -0.034 |
| … | … |

> Le script accepte aussi les variantes en anglais (`Time (s)`, `Angular velocity x (rad/s)`).

### Kinovea

Fichier Excel exporté depuis Kinovea — les **4 premières lignes** sont des métadonnées, les données commencent à la ligne 5 :

| *(métadonnées)* | |
|---|---|
| *(métadonnées)* | |
| *(métadonnées)* | |
| *(métadonnées)* | |
| 0.000 | 87.4 |
| 0.033 | 86.9 |
| … | … |

L'inclinaison est calculée comme : `Inclinaison (°) = 90° − Angle Kinovea`.

---

## Algorithme d'analyse

```
1. Chargement et nettoyage des données
2. Phyphox → Intégration trapézoïdale → Angle cumulé → Inclinaison (°)
   Kinovea → Conversion 90° − Angle → Inclinaison (°)
3. Filtrage sur la plage [0°, 90°]
4. Détection d'équilibre : première fenêtre de 30 points consécutifs avec
   Inclinaison ≤ 40°
5. Classification :
   - Réussi        → équilibre atteint après ≥ 30 s
   - Réussi à moitié → équilibre atteint avant 30 s
   - Échoué        → aucune fenêtre d'équilibre trouvée
6. Génération du graphique + export Excel
```

---

## Sorties

Pour chaque fichier analysé, 3 fichiers sont créés dans le même répertoire :

| Fichier | Contenu |
|---|---|
| `<prefix>_tableau_principal.xlsx` | Toutes les lignes avec temps, angle, inclinaison, fréquence |
| `<prefix>_tableau_secondaire.xlsx` | Résumé : durée, fréquence, résultat, temps d'équilibre |
| `<prefix>_diagramme.png` | Graphique d'inclinaison annoté |

---

## Référence des constantes

| Constante | Valeur | Description |
|---|---|---|
| `EQUILIBRIUM_MAX_DEG` | 40° | Inclinaison max pour être considéré en équilibre |
| `EQUILIBRIUM_WINDOW` | 30 | Nombre de points consécutifs requis |
| `EQUILIBRIUM_DURATION` | 30 s | Durée minimale pour "Réussi" |
| `FALL_THRESHOLD_DEG` | 14° | Seuil de détection de première chute |
| `KINOVEA_REFERENCE_DEG` | 90° | Référence verticale Kinovea |

---

## Structure du dépôt

```
balance-analysis/
├── analyze.py          # Script unifié — Phyphox & Kinovea (recommandé)
├── gyro_phyphox.py     # Script Phyphox avec refactoring complet
├── kinovea.py          # Script Kinovea avec refactoring complet
├── wheelchair.py       # Prototype historique — Projet Chaise Roulante JUNIA
├── requirements.txt    # Dépendances Python
└── README.md
```

---

## Contexte

Ces outils ont été développés dans le cadre d'un projet de recherche en ingénierie médicale à JUNIA (Hauts-de-France), axé sur l'évaluation de l'équilibre postural. Le projet utilise :

- **Phyphox** pour l'acquisition de données gyroscopiques via smartphone
- **Kinovea** pour l'analyse vidéo de mouvements

---

## Licence

MIT — libre d'utilisation, de modification et de distribution.
