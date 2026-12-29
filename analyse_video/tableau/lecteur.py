"""Lecture du tableau de score d'une retransmission par OCR.

RapidOCR (paquet `rapidocr`, modèles PP-OCR inclus, rien à télécharger) lit le
texte ; texte.py l'interprète. On cherche d'abord sur l'image entière la ligne « période +
chronomètre » ; ensuite on ne relit que la bande horizontale autour (plus rapide), avec une
seconde passe sur la bande agrandie si la première n'a pas trouvé les deux scores (un score
d'un seul chiffre, fin, échappe parfois à la détection de texte).
"""
import cv2
import numpy as np

from .texte import Jeton, combiner, lire_jetons

FENETRE_S = 1.0    # demi-fenêtre (s) autour de la frame demandée
NB_LECTURES = 5    # frames lues dans cette fenêtre (vote : une erreur d'OCR isolée ne compte pas)
MARGE_BANDE = 2.5  # demi-hauteur de la bande relue, en hauteurs du chronomètre
# Passes sur la bande : (agrandissement, options de détection de RapidOCR)
PASSES = ((1.0, {}), (2.0, {}))
RECOUVREMENT = 0.3  # un texte de la seconde passe qui recouvre un texte déjà lu est un doublon


def recouvrement(a, b):
    """Aire de l'intersection / aire de la plus petite des deux boîtes."""
    largeur = min(a.x2, b.x2) - max(a.x1, b.x1)
    hauteur = min(a.y2, b.y2) - max(a.y1, b.y1)
    if largeur <= 0 or hauteur <= 0:
        return 0.0
    return largeur * hauteur / max(1e-6, min((a.x2 - a.x1) * a.h, (b.x2 - b.x1) * b.h))


def creer_ocr():
    """Moteur RapidOCR partagé (tableau de score, numéros de maillot). ImportError s'il n'est pas installé."""
    import onnxruntime  # noqa: F401  (moteur de rapidocr, qui ne l'installe pas lui-même)
    from rapidocr import RapidOCR  # import ici : dépendance seulement de ces étapes
    # Pas de redimensionnement (sauf image > 1920 px) : les zones lues restent petites, donc rapides
    moteur = RapidOCR(params={"Det.limit_type": "max", "Det.limit_side_len": 1920, "Global.log_level": "error"})

    def ocr(image, **options):
        """([(boîte, texte, confiance), ...] ou None, None)"""
        r = moteur(image, **options)
        if r.boxes is None or r.txts is None:
            return None, None
        return list(zip(r.boxes.tolist(), r.txts, r.scores)), None
    return ocr


class LecteurTableau:
    def __init__(self, ocr=None):
        self.ocr = ocr if ocr is not None else creer_ocr()
        self.bande = None  # (y1, y2) de la ligne du tableau dans l'image

    def jetons(self, image, dy=0, echelle=1.0, **options):
        if echelle != 1.0:
            image = cv2.resize(image, None, fx=echelle, fy=echelle, interpolation=cv2.INTER_CUBIC)
        # use_cls=False : le classifieur d'orientation retournait « 90 » en « 06 » ; un tableau n'est jamais à l'envers
        resultat, _ = self.ocr(image, use_cls=False, **options)
        jetons = []
        for boite, texte, _confiance in resultat or []:
            xs, ys = [p[0] / echelle for p in boite], [p[1] / echelle for p in boite]
            jetons.append(Jeton(texte, min(xs), min(ys) + dy, max(xs), max(ys) + dy))
        return jetons

    def localiser(self, frame):
        """Cherche la ligne du tableau sur l'image entière ; True si trouvée."""
        lecture = lire_jetons(self.jetons(frame))
        if lecture is not None:
            haut, bas = lecture.ligne
            marge = MARGE_BANDE * (bas - haut)
            self.bande = (max(0, int(haut - marge)), min(frame.shape[0], int(bas + marge)))
        return lecture is not None

    def lire_bande(self, frame):
        """Lecture de la bande du tableau ; None si on n'y trouve même pas le chronomètre."""
        y1, y2 = self.bande
        jetons, lecture = [], None
        for echelle, options in PASSES:
            nouveaux = self.jetons(frame[y1:y2], dy=y1, echelle=echelle, **options)
            jetons += [j for j in nouveaux if all(recouvrement(j, k) < RECOUVREMENT for k in jetons)]
            lecture = lire_jetons(jetons) or lecture
            if lecture is not None and lecture.scores is not None:
                break
        return lecture

    def lire(self, frame):
        """LectureTableau de la frame (scores à None s'ils sont illisibles), ou None (pas de tableau)."""
        if self.bande is not None:
            lecture = self.lire_bande(frame)
            if lecture is not None:
                return lecture
        # Tableau pas encore repéré, ou plus à la même place : on le cherche sur toute l'image
        ancienne = self.bande
        if not self.localiser(frame) or self.bande == ancienne:
            return None
        return self.lire_bande(frame)

    def lire_autour(self, frames, centre, fps, fenetre_s=FENETRE_S, nb=NB_LECTURES):
        """(LectureTableau, nombre de frames d'accord, nombre de frames lues) autour de `centre`, ou None."""
        demi = round(fenetre_s * fps)
        indices = np.linspace(max(0, centre - demi), min(len(frames) - 1, centre + demi), nb).round().astype(int)
        indices = sorted(set(indices.tolist()), key=lambda f: abs(f - centre))
        lectures = [l for l in (self.lire(frames[f]) for f in indices) if l is not None]
        resultat = combiner(lectures)
        return None if resultat is None else (*resultat, len(indices))
