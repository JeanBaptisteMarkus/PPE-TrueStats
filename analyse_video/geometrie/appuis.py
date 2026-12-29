"""Où un joueur touche-t-il le sol ? Point au sol sous ses pieds, d'après son squelette.

Le bas du cadre d'un joueur n'est pas exactement au niveau de ses pieds : il descend en moyenne
8 % trop bas (MARGE_CADRE), et bien plus quand le cadre englobe aussi les pieds d'un voisin. Vu de
biais, cela déplace le joueur vers la caméra de 30 cm à plus de 1 m. On utilise donc, dans l'ordre :
1. les chevilles, si le modèle de pose les voit nettement ;
2. sinon (jambes cachées), les épaules : à une distance donnée de la caméra, elles sont à peu près
   à la même hauteur pour tous les joueurs debout, hauteur mesurée sur les joueurs bien visibles ;
3. sans squelette, le cadre, raccourci à la taille habituelle d'un joueur à cet endroit.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

EPAULES, HANCHES, CHEVILLES = [5, 6], [11, 12], [15, 16]  # points du squelette COCO
CONFIANCE_CHEVILLES = 0.7
CONFIANCE_CORPS = 0.5    # épaules et hanches
SEMELLE = 0.045          # des chevilles au sol, en part de la hauteur du cadre
MARGE_CADRE = 0.08       # du sol au bas du cadre, en part de la hauteur du cadre
ECART_CADRES = 0.35      # écart maximal entre le cadre du suivi et celui du squelette, en part de la hauteur
CORRECTION_MAX = 0.35    # remontée maximale des pieds, en part du cadre : au-delà, ce sont des bras levés
MIN_REFERENCES = 3       # joueurs bien visibles nécessaires pour estimer une hauteur habituelle


def associer(cadres, boites):
    """{id du suivi: rang du squelette}. On compare le haut et les côtés : le bas est faussé par les voisins."""
    ids = list(cadres)
    if not ids or not len(boites):
        return {}
    c, b = np.array([cadres[i] for i in ids], dtype=float), np.asarray(boites, dtype=float)[:, :4]
    ecarts = np.abs(c[:, None, :3] - b[None, :, :3]).max(axis=2) / (c[:, 3] - c[:, 1])[:, None]
    return {ids[k]: int(j) for k, j in zip(*linear_sum_assignment(np.minimum(ecarts, 1.0)))
            if ecarts[k, j] <= ECART_CADRES}


def points_au_sol(cadres, pose, H):
    """{id du suivi: (x, y) image du point au sol} pour une frame.

    cadres : {id: (x1, y1, x2, y2)} ; pose : (boîtes N x 4+, squelettes N x 17 x 3) ; H : pixels -> mètres.
    """
    boites, squelettes = pose
    rangs = associer(cadres, boites)

    def profondeur(x, y):  # nulle sur l'horizon ; la hauteur d'un joueur dans l'image lui est proportionnelle
        return H[2, 0] * x + H[2, 1] * y + H[2, 2]

    sols, ratios_epaules, ratios_cadres = {}, [], []
    for i, j in rangs.items():
        points, (_, y1, _, y2) = squelettes[j], cadres[i]
        if points[CHEVILLES, 2].min() < CONFIANCE_CHEVILLES:
            continue
        x, y = points[CHEVILLES, :2].mean(axis=0)
        y += SEMELLE * (y2 - y1)
        sols[i] = (float(x), float(y))
        ratios_cadres.append((y - y1) / profondeur(x, y))
        if points[EPAULES, 2].min() >= CONFIANCE_CORPS:
            ratios_epaules.append((y - points[EPAULES, 1].mean()) / profondeur(x, y))

    def sous(x, y, ratios):
        """Ordonnée du sol sous un point du corps (épaules ou haut du cadre) placé en (x, y)."""
        if len(ratios) < MIN_REFERENCES:
            return np.inf
        r = np.median(ratios)
        return (y + r * (H[2, 0] * x + H[2, 2])) / (1 - r * H[2, 1])

    for i, (x1, y1, x2, y2) in cadres.items():
        if i in sols:
            continue
        x, bas = (x1 + x2) / 2, y2 - MARGE_CADRE * (y2 - y1)
        points = squelettes[rangs[i]] if i in rangs else None
        if points is not None and points[EPAULES + HANCHES, 2].min() >= CONFIANCE_CORPS:
            x = points[HANCHES, 0].mean()
            y = sous(x, points[EPAULES, 1].mean(), ratios_epaules)
        else:
            y = sous(x, y1, ratios_cadres)
        if bas - y > CORRECTION_MAX * (y2 - y1):
            x, y = (x1 + x2) / 2, bas
        sols[i] = (float(x), float(min(bas, y)))
    return sols
