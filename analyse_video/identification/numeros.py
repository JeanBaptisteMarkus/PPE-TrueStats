"""Numéros de maillot des joueurs suivis, lus autour d'une action et votés sur plusieurs frames.

Méthode et modèles du projet basketball_analysis (AGPL-3.0,
https://github.com/ROBERT-ADDO-ASANTE-DARKO/basketball_analysis) :
1. un YOLO spécialisé trouve les numéros dans l'image entière ;
2. chaque numéro va au joueur dont le torse contient son centre. S'il y en a plusieurs
   (joueurs superposés), il est ignoré ;
3. PARSeq (Apache 2.0, https://github.com/baudm/parseq) lit la zone du numéro, limité aux chiffres.

Le numéro retenu est le plus fréquent, s'il a au moins VOTES_MIN voix et PART_MIN des
lectures. Avec l'effectif de l'équipe, les lectures impossibles sont d'abord écartées.

Les identifiants de suivi peuvent passer d'un joueur à un autre au fil de la vidéo : on ne
lit donc les numéros que sur une fenêtre courte autour de l'action.
"""
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .. import config
from ..utils.stub_utils import read_stub, save_stub

ZONE_TORSE = (0.05, 0.60)  # partie de la boîte du joueur (en hauteur) où peut se trouver le numéro
MARGE_NUMERO = 0.10        # marge autour du numéro avant lecture (part de sa taille)
CONFIANCE_DETECTION = 0.25
CONFIANCE_LECTURE = 0.90
TAILLE_IMAGE = 1280        # taille à laquelle le détecteur de numéros a été entraîné
VOTES_MIN = 2
PART_MIN = 0.6
FENETRE_S = 1.5            # demi-fenêtre (s) de lecture autour de l'action
PAS_FRAMES = 3             # une frame sur 3 : les frames voisines apportent peu de nouveau
PARSEQ = "baudm/parseq:1902db043c029a7e03a3818c616c06600af574be"  # version figée, si notre copie manque


@dataclass
class NumeroLu:
    numero: str        # « 9 », « 34 », « 00 »...
    votes: int         # lectures de ce numéro
    lectures: int      # lectures d'un numéro, quel qu'il soit


def charger_parseq():
    """Modèle PARSeq, depuis models/ (voir telecharger_modeles.py) ou, à défaut, depuis le dépôt de son auteur."""
    import torch  # import ici : dépendance seulement de cette étape
    if not (config.MODELE_PARSEQ.exists() and (config.DOSSIER_CODE_PARSEQ / "empreinte.txt").exists()):
        return torch.hub.load(PARSEQ, "parseq", pretrained=True, trust_repo=True, skip_validation=True, verbose=False)
    modele = torch.hub.load(str(config.DOSSIER_CODE_PARSEQ), "parseq", source="local", pretrained=False)
    modele.model.load_state_dict(torch.load(config.MODELE_PARSEQ, map_location="cpu", weights_only=True))
    return modele


class LecteurParseq:
    """Lit un nombre de 1 ou 2 chiffres sur des images de numéros."""

    def __init__(self):
        import torch  # import ici : dépendance seulement de cette étape
        self.torch = torch
        self.model = charger_parseq().eval()
        self.taille = tuple(self.model.hparams.img_size)  # (hauteur, largeur)
        tokenizer = self.model.tokenizer
        permis = [tokenizer.eos_id] + [tokenizer._stoi[c] for c in "0123456789"]
        self.masque = torch.full((len(tokenizer) - 2,), float("-inf"))
        self.masque[permis] = 0.0

    def __call__(self, images):
        """[(texte, confiance)] ; confiance à 0 si ce n'est pas un nombre de 1 ou 2 chiffres."""
        if not images:
            return []
        lot = []
        for image in images:
            image = cv2.resize(image, self.taille[::-1], interpolation=cv2.INTER_CUBIC)
            lot.append((cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - 0.5) / 0.5)
        with self.torch.no_grad():
            sorties = self.model(self.torch.from_numpy(np.stack(lot).transpose(0, 3, 1, 2))) + self.masque
            textes, probas = self.model.tokenizer.decode(sorties.softmax(-1))
        return [(t, float(p.prod()) if len(t) in (1, 2) else 0.0) for t, p in zip(textes, probas)]


class LecteurNumeros:
    """Trouve et lit les numéros d'une image entière. Les modèles ne sont chargés que si nécessaire."""

    def __init__(self, model_path, stub_path=None, read_from_stub=False):
        self.model_path = model_path
        self.stub_path = stub_path
        self.cache = read_stub(read_from_stub, stub_path) or {}  # {frame: [(boîte, texte, confiance)]}
        self.detecteur = self.lecteur = None

    def charger(self):
        if self.detecteur is None:
            from ultralytics import YOLO
            self.detecteur = YOLO(self.model_path)
            self.lecteur = LecteurParseq()

    def lire_image(self, image):
        self.charger()
        r = self.detecteur.predict(image, imgsz=TAILLE_IMAGE, conf=CONFIANCE_DETECTION, verbose=False)[0]
        boites = r.boxes.xyxy.cpu().numpy().tolist()
        lus = self.lecteur([zone_numero(image, b) for b in boites])
        return [(b, texte, confiance) for b, (texte, confiance) in zip(boites, lus)]

    def lire(self, video_frames, indices):
        """{frame: [(boîte, texte, confiance)]} pour les frames `indices`."""
        manquantes = [f for f in indices if f not in self.cache]
        for f in manquantes:
            self.cache[f] = self.lire_image(video_frames[f])
        if manquantes:
            save_stub(self.stub_path, self.cache)
        return {f: self.cache[f] for f in indices}


def zone_numero(image, boite):
    """Image du numéro, avec une petite marge."""
    x1, y1, x2, y2 = boite
    mx, my = MARGE_NUMERO * (x2 - x1), MARGE_NUMERO * (y2 - y1)
    h, w = image.shape[:2]
    return image[max(0, int(y1 - my)):min(h, int(np.ceil(y2 + my))), max(0, int(x1 - mx)):min(w, int(np.ceil(x2 + mx)))]


def porteur(boite_numero, joueurs):
    """Id du seul joueur dont le torse contient le centre du numéro, None s'il y en a zéro ou plusieurs."""
    cx, cy = (boite_numero[0] + boite_numero[2]) / 2, (boite_numero[1] + boite_numero[3]) / 2
    candidats = [
        i for i, (x1, y1, x2, y2) in joueurs.items()
        if x1 <= cx <= x2 and y1 + ZONE_TORSE[0] * (y2 - y1) <= cy <= y1 + ZONE_TORSE[1] * (y2 - y1)
    ]
    return candidats[0] if len(candidats) == 1 else None


def lectures_par_joueur(numeros_par_frame, player_tracks):
    """{id du suivi: Counter des numéros lus avec assez de confiance}."""
    lectures = {}
    for f, numeros in numeros_par_frame.items():
        joueurs = {int(i): info["bbox"] for i, info in player_tracks[f].items()}
        for boite, texte, confiance in numeros:
            if confiance < CONFIANCE_LECTURE:
                continue
            i = porteur(boite, joueurs)
            if i is not None:
                lectures.setdefault(i, Counter())[texte] += 1
    return lectures


def lectures_autour(lecteur, video_frames, player_tracks, centre, fps, fenetre_s=FENETRE_S, pas=PAS_FRAMES):
    """lectures_par_joueur sur la fenêtre de ±fenetre_s secondes autour de la frame `centre`."""
    demi = round(fenetre_s * fps)
    indices = range(max(0, centre - demi), min(len(video_frames), centre + demi + 1), pas)
    return lectures_par_joueur(lecteur.lire(video_frames, indices), player_tracks)


def filtrer_par_effectif(compteur, numeros_possibles):
    """Lectures compatibles avec l'effectif de l'équipe.

    Un chiffre seul absent de l'effectif est un numéro vu de côté : il compte pour le numéro à
    deux chiffres qui le contient, s'il n'y en a qu'un. Toute autre lecture est une erreur.
    """
    garde = Counter()
    for texte, n in compteur.items():
        if texte not in numeros_possibles and len(texte) == 1:
            contenants = [p for p in numeros_possibles if len(p) == 2 and texte in p]
            texte = contenants[0] if len(contenants) == 1 else texte
        if texte in numeros_possibles:
            garde[texte] += n
    return garde


def vote(compteur):
    """NumeroLu retenu à partir d'un Counter des lectures, ou None si pas assez sûr."""
    total = sum(compteur.values())
    if not total:
        return None
    numero, votes = compteur.most_common(1)[0]
    if votes < VOTES_MIN or votes < PART_MIN * total:
        return None
    return NumeroLu(numero, votes, total)


def equipe_du_numero(compteur, effectifs):
    """1 ou 2 si le numéro lu n'existe que dans une des deux équipes, sinon None.

    Seuls les numéros à deux chiffres comptent : un « 5 » peut être un « 55 » vu de côté.
    """
    lu = vote(compteur)
    if lu is None or len(lu.numero) != 2:
        return None
    equipes = [k for k in (1, 2) if lu.numero in effectifs.get(k, {})]
    return equipes[0] if len(equipes) == 1 and all(effectifs.values()) else None


def numero_du_joueur(compteur, effectif=None):
    """(NumeroLu ou None, joueur de l'effectif ou None).

    effectif : {numéro: JoueurEffectif} de l'équipe du joueur. Si aucune lecture n'y
    correspond, le numéro lu est quand même rendu, sans joueur.
    """
    if effectif:
        lu = vote(filtrer_par_effectif(compteur, effectif))
        if lu is not None:
            return lu, effectif[lu.numero]
    return vote(compteur), None
