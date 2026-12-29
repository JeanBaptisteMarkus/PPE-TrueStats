# Entraînement des modèles YOLO

Vous n'avez rien à entraîner pour lancer l'analyse vidéo : `panier.pt` est fourni avec le projet et
`python -m analyse_video.telecharger_modeles` télécharge les autres modèles (voir le
[README des modèles](../analyse_video/models/README.md)).

De nos propres modèles, l'analyse n'utilise plus que `panier.pt`, et `JoueurEquipe.pt` avec
`--attribution modele`. Les modèles des joueurs, du ballon et du terrain viennent maintenant du projet
basketball_analysis ; leurs scripts et notebooks restent ici pour référence.

Pour réentraîner `panier.pt` sur GPU, utilisez [`kaggle_panier.py`](kaggle/kaggle_panier.py) (voir le [guide Kaggle](kaggle/README.md)).

Les datasets ne sont pas versionnés ici : ils sont sur la branche `dev_analyse_vidéo`
(`basketball_analysis/Mk_panier`, `frames/`, `dataset/`) ou téléchargés via Roboflow.

| Fichier | Produit | Modèle dans `analyse_video/models/` | Utilisé par l'analyse |
|---|---|---|---|
| `notebooks/entrainer_joueurs.ipynb` | Détection des joueurs (YOLOv5l6u) | `player_detector.pt` | non, remplacé |
| `notebooks/entrainer_ballon.ipynb` | Détection du ballon (YOLOv5l6u) | `ball_detector.pt` | non, remplacé |
| `notebooks/entrainer_reperes_terrain.ipynb` | Repères du terrain (YOLOv8x-pose) | `court_keypoint.pt` | non, remplacé |
| `entrainer_detection_panier.py` | Détection du panier (YOLOv8n) | `panier.pt` | **oui** |
| `entrainer_identification_joueurs.py` | Identification des 18 joueurs (YOLOv8n) | `JoueurEquipe.pt` | avec `--attribution modele` |
| `tester_detection_panier.py` | Applique `panier.pt` sur une vidéo | — | — |
| `tester_modele_video.py` | Applique un modèle entraîné sur une vidéo | — | — |
| `afficher_classes_modele.py` | Liste les classes d'un `.pt` | — | — |

Les notebooks lisent la clé Roboflow dans la variable d'environnement `ROBOFLOW_API_KEY` :

```bash
export ROBOFLOW_API_KEY=...
```

Les scripts lisent et écrivent leurs fichiers (datasets, `runs/`, vidéos) dans le répertoire courant.
