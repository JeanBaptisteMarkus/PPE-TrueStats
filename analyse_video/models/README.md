# Modèles YOLO

Les poids (`*.pt`) ne sont pas versionnés (ils sont trop lourds pour git). Placez-les ici :

| Fichier | Rôle | Utilisé par |
|---|---|---|
| `player_detector.pt` | Détection des joueurs (classe `Player`) | `detection/player_tracker.py` |
| `ball_detector.pt` | Détection du ballon (classe `Ball`) | `detection/ball_tracker.py` |
| `court_keypoint.pt` | Repères du terrain (coins, raquette) | `detection/court_keypoint_detector.py` |
| `panier.pt` | Détection du panier | `detection/basket_detector.py` |
| `team.pt` | Classification de l'équipe (Celtics / Bucks) — seulement avec `--attribution modele` | `detection/team_assigner.py` |
| `JoueurEquipe.pt` | Identification des 18 joueurs — seulement avec `--attribution modele` | `detection/team_assigner.py` |

Par défaut, les équipes sont attribuées par la couleur des maillots (`equipes/`), sans modèle : seuls les quatre premiers fichiers sont nécessaires.

Pour (ré)entraîner les quatre premiers sur GPU, utilisez les scripts Kaggle de
[`entrainement/kaggle/`](../../entrainement/kaggle/) : ils produisent directement ces fichiers.
Les autres scripts et notebooks sont dans [`entrainement/`](../../entrainement/).
