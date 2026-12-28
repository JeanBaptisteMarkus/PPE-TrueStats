"""Numéros de maillot des joueurs suivis, lus par OCR (RapidOCR) et votés sur plusieurs frames.

Pour chaque joueur et chaque frame : on découpe le haut du corps (zone du numéro, devant ou
dans le dos), on l'agrandit et on lit le texte. On ne garde que les nombres de 1 ou 2
chiffres écrits assez gros (le nom au-dessus du numéro, les logos et les publicités sont
plus petits). Une frame où le joueur est en partie caché par un autre est ignorée : le
numéro lu pourrait être celui de l'autre. Le numéro retenu est le plus fréquent, s'il a
au moins VOTES_MIN voix et PART_MIN des lectures.

Les identifiants de suivi peuvent passer d'un joueur à un autre au fil de la vidéo : on ne
lit donc les numéros que sur une fenêtre courte autour de l'action.
"""
import re
from collections import Counter
from dataclasses import dataclass

import cv2

RE_NUMERO = re.compile(r"\d{1,2}")
ZONE_MAILLOT = (0.1, 0.6)     # partie de la boîte du joueur (en hauteur) où se trouve le numéro
HAUTEUR_MIN = 90              # px : en dessous, le joueur est trop petit pour lire son numéro
HAUTEURS_LECTURE = (240, 400)  # px : zone agrandie à ces hauteurs (deux passes : le détecteur de texte rate souvent l'une des deux)
CONFIANCE_MIN = 0.85
TAILLE_CHIFFRES_MIN = 0.09    # hauteur du texte / hauteur de la boîte du joueur
RECOUVREMENT_MAX = 0.25       # part de la boîte couverte par un autre joueur au-delà de laquelle on ignore la frame
VOTES_MIN = 2
PART_MIN = 0.6


@dataclass
class NumeroLu:
    numero: str        # « 9 », « 34 », « 00 »...
    votes: int         # lectures de ce numéro
    lectures: int      # lectures d'un numéro, quel qu'il soit


def recouvrement(boite, autres):
    """Plus grande part de `boite` couverte par une des boîtes `autres`."""
    x1, y1, x2, y2 = boite
    aire = max(1e-6, (x2 - x1) * (y2 - y1))
    part = 0.0
    for a1, b1, a2, b2 in autres:
        largeur, hauteur = min(x2, a2) - max(x1, a1), min(y2, b2) - max(y1, b1)
        if largeur > 0 and hauteur > 0:
            part = max(part, largeur * hauteur / aire)
    return part


def lire_numero(ocr, frame, boite):
    """Numéros (texte) lus sur le maillot du joueur de boîte `boite` dans `frame`."""
    x1, y1, x2, y2 = (int(round(v)) for v in boite)
    hauteur = y2 - y1
    haut, bas = y1 + int(ZONE_MAILLOT[0] * hauteur), y1 + int(ZONE_MAILLOT[1] * hauteur)
    zone = frame[max(0, haut):max(0, bas), max(0, x1):max(0, x2)]
    if hauteur < HAUTEUR_MIN or zone.size == 0:
        return []
    numeros = set()  # un numéro lu aux deux échelles ne compte qu'une fois
    for hauteur_lecture in HAUTEURS_LECTURE:
        echelle = hauteur_lecture / zone.shape[0]
        agrandie = cv2.resize(zone, None, fx=echelle, fy=echelle, interpolation=cv2.INTER_CUBIC)
        resultat, _ = ocr(agrandie, use_cls=False)
        for coins, texte, confiance in resultat or []:
            texte = texte.strip()
            taille = (max(p[1] for p in coins) - min(p[1] for p in coins)) / echelle
            if RE_NUMERO.fullmatch(texte) and confiance >= CONFIANCE_MIN and taille >= TAILLE_CHIFFRES_MIN * hauteur:
                numeros.add(texte)
    return sorted(numeros)


def vote(compteur):
    """NumeroLu retenu à partir d'un Counter des lectures, ou None si pas assez sûr."""
    total = sum(compteur.values())
    if not total:
        return None
    numero, votes = compteur.most_common(1)[0]
    if votes < VOTES_MIN or votes < PART_MIN * total:
        return None
    return NumeroLu(numero, votes, total)


def numeros_des_joueurs(ocr, video_frames, player_tracks, indices, joueurs=None):
    """{id du suivi: NumeroLu} pour les joueurs dont le numéro est lisible sur les frames `indices`.

    joueurs : ids à lire (défaut : tous ceux présents sur ces frames).
    """
    lectures = {}
    for f in indices:
        boites = {int(i): info["bbox"] for i, info in player_tracks[f].items()}
        for i, boite in boites.items():
            if joueurs is not None and i not in joueurs:
                continue
            autres = [b for j, b in boites.items() if j != i]
            if recouvrement(boite, autres) > RECOUVREMENT_MAX:
                continue
            lectures.setdefault(i, Counter()).update(lire_numero(ocr, video_frames[f], boite))
    resultat = {i: vote(c) for i, c in lectures.items()}
    return {i: n for i, n in resultat.items() if n is not None}


FENETRE_S = 1.5   # demi-fenêtre (s) de lecture autour de l'action
PAS_FRAMES = 3    # une frame sur 3 : les frames voisines apportent peu de nouveau


def numeros_autour(ocr, video_frames, player_tracks, centre, fps, fenetre_s=FENETRE_S, pas=PAS_FRAMES):
    """numeros_des_joueurs sur la fenêtre de ±fenetre_s secondes autour de la frame `centre`."""
    demi = round(fenetre_s * fps)
    indices = range(max(0, centre - demi), min(len(video_frames), centre + demi + 1), pas)
    return numeros_des_joueurs(ocr, video_frames, player_tracks, indices)
