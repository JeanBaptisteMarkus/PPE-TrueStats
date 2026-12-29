"""Chemins et paramètres du pipeline d'analyse vidéo."""
from pathlib import Path

DOSSIER_ANALYSE = Path(__file__).resolve().parent
RACINE_PROJET = DOSSIER_ANALYSE.parent

# --- Entrées / sorties (non versionnées, voir .gitignore) -------------------
DOSSIER_VIDEOS = DOSSIER_ANALYSE / "input_videos"
VIDEO_PAR_DEFAUT = DOSSIER_VIDEOS / "video9.mp4"
DOSSIER_SORTIE = DOSSIER_ANALYSE / "output_videos"  # un sous-dossier par vidéo analysée
DOSSIER_STUBS = DOSSIER_ANALYSE / "stubs"  # cache pickle des détections, un sous-dossier par vidéo

# --- Modèles YOLO (voir models/README.md) -----------------------------------
DOSSIER_MODELES = DOSSIER_ANALYSE / "models"
# Modèles du projet basketball_analysis (python -m analyse_video.telecharger_modeles)
DOSSIER_BASKETBALL_ANALYSIS = DOSSIER_MODELES / "basketball_analysis"
MODELE_OBJETS = DOSSIER_BASKETBALL_ANALYSIS / "model.pt"               # joueurs, arbitres, ballon
MODELE_TERRAIN = DOSSIER_BASKETBALL_ANALYSIS / "court_keypoints.pt"    # 33 repères du terrain
MODELE_NUMEROS = DOSSIER_BASKETBALL_ANALYSIS / "jersey_number_detector_sportsmot.pt"
# Modèle de pose d'Ultralytics (même commande de téléchargement) : pieds des joueurs
MODELE_POSE = DOSSIER_MODELES / "yolo11m-pose.pt"
# PARSeq (même commande) : lit les chiffres des maillots
MODELE_PARSEQ = DOSSIER_MODELES / "parseq-bb5792a6.pt"
DOSSIER_CODE_PARSEQ = DOSSIER_MODELES / "parseq"
# Modèles du projet
MODELE_PANIER = DOSSIER_MODELES / "panier.pt"
MODELE_EQUIPES = DOSSIER_MODELES / "team.pt"
MODELE_IDENTITE_JOUEURS = DOSSIER_MODELES / "JoueurEquipe.pt"

# --- Données ---------------------------------------------------------------
FICHIER_JOUEURS = RACINE_PROJET / "data" / "joueurs_celtics_bucks.csv"
FICHIER_JOUEURS_NBA = RACINE_PROJET / "data" / "joueurs_nba.csv"  # taille et rebonds moyens (valeur du rebond)

# --- Paramètres de détection ------------------------------------------------
SEUIL_CONFIANCE_TERRAIN = 0.2  # détection du terrain lui-même
SEUIL_CONFIANCE_REPERES = 0.5  # chaque repère du terrain (en dessous, il est ignoré)
# Les seuils des tirs et rebonds (durées, marges) sont dans evenements/tirs.py
