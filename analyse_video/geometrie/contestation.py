"""Quels adversaires ont la main près du ballon au moment du rebond ?

La position au sol ne dit pas tout : un joueur qui saute en travers peut avoir les pieds à près de
2 m du rebondeur et la main sur le ballon. On mesure donc dans l'image la distance entre les
poignets (squelette) et le ballon, convertie en mètres par la taille des joueurs.

Limites : l'image est plate, une main peut sembler proche alors qu'elle est devant ou derrière
(d'où la condition sur les pieds, dans rebond.py) ; une main cachée ou floue n'est pas comptée.
"""
import numpy as np

from .appuis import associer

POIGNETS = [9, 10]          # points du squelette COCO
CONFIANCE_POIGNET = 0.5
DISTANCE_MAIN_BALLON = 1.0  # m, du poignet au centre du ballon
IMAGES_MIN = 2              # images où la main est proche : une seule peut être une erreur du modèle
HAUTEUR_CADRE_M = 2.2       # hauteur réelle d'un cadre de joueur : 2 m et une marge autour


def mains_pres_du_ballon(joueurs, frames, player_tracks, poses, ball_positions):
    """Ids de `joueurs` dont une main est près du ballon sur au moins IMAGES_MIN images de `frames`.

    poses : fonction frame -> squelettes ; ball_positions : centre du ballon par frame, ou (None, None).
    """
    vus = dict.fromkeys(joueurs, 0)
    for f in frames:
        cadres = {i: j["bbox"] for i, j in player_tracks[f].items()}
        if ball_positions[f][0] is None or not cadres:
            continue
        boites, squelettes = poses(f)
        metre = np.median([c[3] - c[1] for c in cadres.values()]) / HAUTEUR_CADRE_M  # en pixels
        for i, rang in associer(cadres, boites).items():
            if i not in vus:
                continue
            mains = squelettes[rang][POIGNETS]
            mains = mains[mains[:, 2] >= CONFIANCE_POIGNET, :2]
            if len(mains) and np.hypot(*(mains - ball_positions[f]).T).min() <= DISTANCE_MAIN_BALLON * metre:
                vus[i] += 1
    return {i for i, n in vus.items() if n >= IMAGES_MIN}
