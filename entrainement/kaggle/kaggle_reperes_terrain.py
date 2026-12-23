"""Kaggle : entraîne la détection des repères du terrain (YOLOv8x-pose).

Produit /kaggle/working/poids/court_keypoint.pt.
C'est l'entraînement le plus long (500 époques d'un gros modèle) : lancez-le en
arrière-plan (« Save & Run All ») et laissez-le tourner.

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
EPOCHS = 500
PATIENCE = 100      # les repères progressent lentement : patience plus large
BATCH = 16          # en cas d'erreur « CUDA out of memory », passez à 8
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
projet = Roboflow(api_key=cle).workspace("easyaiedu").project("nba-court-keypoint-detection-u9n5v")
dataset = projet.version(1).download("yolov8")
data_yaml = corriger_data_yaml(dataset.location)

# --- Entraînement ------------------------------------------------------------
model = YOLO("yolov8x-pose.pt")
arreter_apres(model, HEURES_MAX)
model.train(
    data=str(data_yaml),
    epochs=EPOCHS,
    patience=PATIENCE,
    imgsz=640,
    # Pas de miroir gauche-droite : le data.yaml Roboflow a un flip_idx identité, donc une
    # image retournée garderait les numéros des repères (coin gauche étiqueté à droite).
    fliplr=0.0,
    batch=BATCH,
    workers=4,
    plots=True,
    project=str(TRAVAIL / "runs"),
    name="reperes_terrain",
    exist_ok=True,
)

# --- Export ------------------------------------------------------------------
POIDS.mkdir(exist_ok=True)
destination = POIDS / "court_keypoint.pt"
shutil.copy(model.trainer.best, destination)

verif = YOLO(destination)
print("Tâche :", verif.task, "| repères par image :", verif.model.yaml.get("kpt_shape"))
assert verif.task == "pose", "le modèle n'est pas un modèle de pose !"
print(f"✓ Poids prêts dans {POIDS} : à copier dans analyse_video/models/")
