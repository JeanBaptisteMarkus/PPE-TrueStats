"""Kaggle : entraîne la détection des joueurs et du ballon (YOLOv5l6u).

Produit /kaggle/working/poids/player_detector.pt et ball_detector.pt.
Les deux fichiers sont le même modèle : le dataset Roboflow contient les classes
`Player` et `Ball`, et chaque tracker ne garde que la sienne.

Réglages du notebook Kaggle : GPU activé, Internet activé, secret ROBOFLOW_API_KEY
attaché (voir README.md de ce dossier).
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "roboflow"], check=True)
os.environ["WANDB_MODE"] = "disabled"  # sinon wandb attend une clé et bloque le run en arrière-plan

import yaml
from kaggle_secrets import UserSecretsClient
from roboflow import Roboflow
from ultralytics import YOLO

# --- Paramètres --------------------------------------------------------------
EPOCHS = 250        # notebooks d'origine : 100 (joueurs), 250 (ballon)
PATIENCE = 50       # arrêt si la validation ne progresse plus pendant 50 époques
BATCH = 8
HEURES_MAX = 11     # Kaggle coupe une session à 12 h : on s'arrête avant
TRAVAIL = Path("/kaggle/working")
POIDS = TRAVAIL / "poids"


def arreter_apres(model, heures):
    """Arrête l'entraînement proprement (best.pt conservé) au bout de `heures`."""
    debut = time.time()

    def verifier(trainer):
        if time.time() - debut > heures * 3600:
            print(f"⏱ {heures} h atteintes : arrêt de l'entraînement")
            trainer.stop = True

    model.add_callback("on_fit_epoch_end", verifier)


def corriger_data_yaml(dossier):
    """Réécrit les chemins du data.yaml Roboflow, qu'ultralytics résout mal."""
    dossier = Path(dossier)
    fichier = dossier / "data.yaml"
    data = yaml.safe_load(fichier.read_text())
    data["path"] = str(dossier)
    for cle_yaml, partie in (("train", "train"), ("val", "valid"), ("test", "test")):
        if (dossier / partie / "images").is_dir():
            data[cle_yaml] = f"{partie}/images"
        else:
            data.pop(cle_yaml, None)
    fichier.write_text(yaml.safe_dump(data, sort_keys=False))
    print(fichier.read_text())
    return fichier


# --- Dataset -----------------------------------------------------------------
os.chdir(TRAVAIL)
cle = UserSecretsClient().get_secret("ROBOFLOW_API_KEY")
projet = Roboflow(api_key=cle).workspace("workspace-5ujvu").project("basketball-players-fy4c2-vfsuv")
dataset = projet.version(17).download("yolov5")
data_yaml = corriger_data_yaml(dataset.location)

# --- Entraînement ------------------------------------------------------------
model = YOLO("yolov5l6u.pt")
arreter_apres(model, HEURES_MAX)
model.train(
    data=str(data_yaml),
    epochs=EPOCHS,
    patience=PATIENCE,
    imgsz=640,
    batch=BATCH,
    workers=4,
    plots=True,
    project=str(TRAVAIL / "runs"),
    name="joueurs_ballon",
    exist_ok=True,
)

# --- Export ------------------------------------------------------------------
POIDS.mkdir(exist_ok=True)
meilleur = Path(model.trainer.best)
for nom in ("player_detector.pt", "ball_detector.pt"):
    shutil.copy(meilleur, POIDS / nom)

classes = YOLO(POIDS / "player_detector.pt").names
print("Classes du modèle :", classes)
assert {"Player", "Ball"} <= set(classes.values()), "classes Player / Ball absentes !"
print(f"✓ Poids prêts dans {POIDS} : à copier dans analyse_video/models/")
