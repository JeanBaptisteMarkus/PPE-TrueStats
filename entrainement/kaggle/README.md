# Entraînement sur Kaggle (GPU)

Trois scripts autonomes, un par notebook Kaggle. Chacun écrit ses poids dans `/kaggle/working/poids/`.

| Script | Produit | Utilisé par l'analyse | Clé Roboflow | Durée indicative |
|---|---|---|---|---|
| `kaggle_joueurs_ballon.py` | `player_detector.pt` + `ball_detector.pt` (même modèle) | non, remplacé | oui | plusieurs heures |
| `kaggle_reperes_terrain.py` | `court_keypoint.pt` | non, remplacé | oui | le plus long (jusqu'à 11 h) |
| `kaggle_panier.py` | `panier.pt` | **oui** | non | ~15 min |

**Vous n'avez rien à entraîner pour lancer `python -m analyse_video`.** `panier.pt` est fourni avec le projet et
`python -m analyse_video.telecharger_modeles` télécharge les autres modèles (voir le
[README des modèles](../../analyse_video/models/README.md)). Seul `kaggle_panier.py` sert encore, pour améliorer
`panier.pt`. Les deux autres scripts produisent d'anciens modèles que l'analyse n'utilise plus.

## Une fois par compte

1. Vérifiez votre numéro de téléphone (*Settings → Phone verification*) : sans ça, pas de GPU ni d'Internet.
2. Pour les deux scripts Roboflow seulement, récupérez votre clé API (*Roboflow → Settings → API Keys*).

## Pour chaque script

1. *Create → New Notebook*.
2. Copiez le contenu du script dans la première cellule (ou *File → Import Notebook* avec le `.py`).
3. Panneau de droite, *Session options* :
   - **Accelerator** : `GPU P100` ou `GPU T4 x2` (un seul GPU est utilisé) ;
   - **Internet** : activé.
4. Pour les deux scripts Roboflow : *Add-ons → Secrets → Add Secret*, label `ROBOFLOW_API_KEY`, valeur = votre clé, puis cochez-le pour ce notebook.
5. Lancez en arrière-plan : **Save Version → Save & Run All (Commit)**. Le run continue navigateur fermé, et ses fichiers sont conservés.
   Avec un simple *Run* interactif, tout est perdu quand la session s'arrête.
6. À la fin : page du notebook → onglet **Output** → téléchargez `poids/*.pt`.
7. Copiez les `.pt` dans `analyse_video/models/`.

Les trois notebooks peuvent tourner en parallèle s'il vous reste du quota GPU (30 h par semaine sur Kaggle).

## En cas de problème

- **`CUDA out of memory`** : divisez `BATCH` par deux en haut du script.
- **Run arrêté à 11 h** (`kaggle_reperes_terrain.py`) : c'est voulu, Kaggle coupe à 12 h.
  Le meilleur modèle obtenu jusque-là est quand même exporté.
- **Ballon mal détecté** alors que les joueurs vont bien : relancez `kaggle_joueurs_ballon.py`
  avec plus d'époques et gardez seulement `ball_detector.pt`.
- **`SecretNotFoundError`** : le secret n'est pas coché pour ce notebook (étape 4).
