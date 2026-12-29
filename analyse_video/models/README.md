# Modèles de l'analyse vidéo

L'analyse a besoin de six modèles. `panier.pt` est fourni avec le projet. Cette commande télécharge les cinq autres (environ 210 Mo) et les range dans ce dossier :

```bash
python -m analyse_video.telecharger_modeles
```

Elle les prend dans [notre Release `modeles-v1`](https://github.com/JeanBaptisteMarkus/PPE-TrueStats/releases/tag/modeles-v1), qui contient aussi leurs licences. Si notre copie n'est pas disponible, elle les prend chez leur auteur. Elle ne retélécharge pas un fichier déjà présent, et refuse un fichier dont l'empreinte SHA-256 n'est pas celle attendue.

## Modèles nécessaires

| Fichier | Rôle | Origine | Utilisé par |
|---|---|---|---|
| `panier.pt` | Panier | Entraîné par nous, versionné dans Git | `detection/basket_detector.py` |
| `basketball_analysis/model.pt` | Joueurs, arbitres et ballon | [basketball_analysis](https://github.com/ROBERT-ADDO-ASANTE-DARKO/basketball_analysis) | `detection/detecteur_objets.py` |
| `basketball_analysis/court_keypoints.pt` | 33 repères du terrain | basketball_analysis | `detection/court_keypoint_detector.py` |
| `basketball_analysis/jersey_number_detector_sportsmot.pt` | Numéros de maillot | basketball_analysis | `identification/numeros.py` |
| `yolo11m-pose.pt` | Squelette des joueurs (chevilles, épaules, poignets) | [Ultralytics](https://github.com/ultralytics/assets/releases) | `detection/pose_joueurs.py` |
| `parseq-bb5792a6.pt` et le dossier `parseq/` (son code) | Lecture des chiffres des maillots | [PARSeq](https://github.com/baudm/parseq) | `identification/numeros.py` |

Si PARSeq manque dans ce dossier, la première analyse le télécharge chez son auteur, dans le cache de PyTorch.

## Modèles facultatifs

Ces deux modèles servent seulement avec `--attribution modele`, pour le match Celtics - Bucks. La commande ne les télécharge pas.

| Fichier | Rôle | Utilisé par |
|---|---|---|
| `team.pt` | Équipe d'un joueur | `detection/team_assigner.py` |
| `JoueurEquipe.pt` | Identité de 18 joueurs | `detection/team_assigner.py` |

Sans eux, le programme sépare les équipes par la couleur des maillots (`equipes/`).

## Anciens modèles

`player_detector.pt`, `ball_detector.pt` et `court_keypoint.pt` ne servent plus à l'analyse. Vous pouvez les supprimer s'ils sont encore sur votre machine. Attention à ne pas confondre `court_keypoint.pt` (ancien) avec `court_keypoints.pt` (actuel).

## Réentraîner `panier.pt`

Lancez [`kaggle_panier.py`](../../entrainement/kaggle/kaggle_panier.py) sur Kaggle (voir le [guide](../../entrainement/kaggle/README.md)), puis remplacez le fichier dans ce dossier.

Git ignore tous les autres fichiers `.pt`.
