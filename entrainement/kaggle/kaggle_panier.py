"""Kaggle : entraîne la détection du panier (YOLOv8n).

Produit /kaggle/working/poids/panier.pt.
Les images annotées (`Mk_panier`, 168 images) sont récupérées sur la branche
`dev_analyse_vidéo` du dépôt GitHub. Pas besoin de clé Roboflow ici.

Réglages du notebook Kaggle : GPU activé, Internet activé (voir README.md de ce dossier).
"""
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)
os.environ["WANDB_MODE"] = "disabled"  # sinon wandb attend une clé et bloque le run en arrière-plan

from ultralytics import YOLO

# --- Paramètres --------------------------------------------------------------
EPOCHS = 100        # script d'origine : 50 ; le modèle est petit, ça reste rapide
PATIENCE = 30
BATCH = 16
DEPOT = "https://github.com/JeanBaptisteMarkus/PPE-TrueStats.git"
BRANCHE = "dev_analyse_vidéo"
TRAVAIL = Path("/kaggle/working")
SOURCE = TRAVAIL / "depot"
DATASET = TRAVAIL / "dataset_panier"
POIDS = TRAVAIL / "poids"

# --- Récupération des images annotées (uniquement le dossier Mk_panier) ------
if not SOURCE.exists():
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                    "--branch", BRANCHE, DEPOT, str(SOURCE)], check=True)
    subprocess.run(["git", "-C", str(SOURCE), "sparse-checkout", "set",
                    "basketball_analysis/Mk_panier"], check=True)
images_annotees = SOURCE / "basketball_analysis" / "Mk_panier"

# --- Découpage train / valid / test (70 / 20 / 10) ---------------------------
images = sorted(images_annotees.glob("*.jpg"))
random.Random(0).shuffle(images)  # graine fixe : même découpage à chaque run
fin_train, fin_valid = int(0.7 * len(images)), int(0.9 * len(images))
shutil.rmtree(DATASET, ignore_errors=True)
for i, image in enumerate(images):
    partie = "train" if i < fin_train else "valid" if i < fin_valid else "test"
    for sous_dossier, fichier in (("images", image), ("labels", image.with_suffix(".txt"))):
        cible = DATASET / partie / sous_dossier
        cible.mkdir(parents=True, exist_ok=True)
        shutil.copy(fichier, cible / fichier.name)
print(f"{len(images)} images : {fin_train} train, {fin_valid - fin_train} valid, "
      f"{len(images) - fin_valid} test")

data_yaml = DATASET / "data.yaml"
data_yaml.write_text(
    f"path: {DATASET}\n"
    "train: train/images\n"
    "val: valid/images\n"
    "test: test/images\n"
    "nc: 1\n"
    "names: ['basket_hoop']\n"
)

# --- Entraînement ------------------------------------------------------------
model = YOLO("yolov8n.pt")
model.train(
    data=str(data_yaml),
    epochs=EPOCHS,
    patience=PATIENCE,
    imgsz=640,
    batch=BATCH,
    workers=4,
    plots=True,
    project=str(TRAVAIL / "runs"),
    name="panier",
    exist_ok=True,
)

# --- Export ------------------------------------------------------------------
POIDS.mkdir(exist_ok=True)
destination = POIDS / "panier.pt"
shutil.copy(model.trainer.best, destination)
print("Classes du modèle :", YOLO(destination).names)
shutil.rmtree(SOURCE)  # n'encombre pas la sortie Kaggle
print(f"✓ Poids prêts dans {POIDS} : à copier dans analyse_video/models/")
