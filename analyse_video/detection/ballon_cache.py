"""Qui a le ballon quand il disparaît dans les mains d'un joueur après un tir ?

Un rebondeur entouré cache le ballon avec ses mains et ses bras : le suivi le perd, puis se raccroche
à ce qui lui ressemble (une tête, une main au sol). La possession calculée sur ces fausses positions
désigne alors le mauvais joueur. On repère ce cas (aucune vraie vue du ballon pendant que la possession
se confirme), puis on reprend toutes les détections, même peu sûres, et on garde le joueur dont un
poignet (squelette) est tout près d'une détection sur plusieurs images.

La prise du ballon est la dernière image où il est vraiment vu, si une main est alors tout près : c'est
en l'attrapant que le rebondeur le cache. Sinon, c'est la première image où il est revu dans les mains,
donc un peu après la vraie prise.
"""
import numpy as np

from .ball_tracker import POIDS_SUSPECT, fusionner, poids_position
from ..geometrie.appuis import associer
from ..geometrie.contestation import CONFIANCE_POIGNET, HAUTEUR_CADRE_M, POIGNETS

RECHERCHE_S = 1.0           # s : durée de recherche après la dernière vraie vue du ballon
CONFIANCE_BALLON = 0.10     # en dessous, une détection ne compte pas
DISTANCE_POIGNET = 0.6      # m, du poignet au centre du ballon tenu
IMAGES_MIN = 3              # images où le ballon est vu dans les mains du même joueur
IMAGES_PAR_S = 30           # squelettes calculés par seconde


def centre(boite):
    return (boite[0] + boite[2]) / 2, (boite[1] + boite[3]) / 2


def sur_une_tete(point, personnes, frames, rang):
    """La détection est-elle sur une tête ? On regarde aussi les images voisines : un cadre peut manquer."""
    return any(poids_position(point, personnes[f]) == POIDS_SUSPECT for f in frames[max(0, rang - 1):rang + 2])


def vues_du_ballon(trajectoire, personnes, frames):
    """Frames où le ballon est vraiment vu : ni position interpolée, ni tête prise pour le ballon."""
    frames = list(frames)
    return {f for k, f in enumerate(frames)
            if f in trajectoire and not sur_une_tete(centre(trajectoire[f]), personnes, frames, k)}


class PorteurCache:
    """Appel : (dernière frame où le ballon est vu) -> (id du suivi, {frame: boîte du ballon}, prise) ou None."""

    def __init__(self, trajectoire, candidats, personnes, frames, player_tracks, poses, fps):
        self.trajectoire, self.candidats, self.personnes, self.frames = trajectoire, candidats, personnes, list(frames)
        self.player_tracks, self.poses, self.fps = player_tracks, poses, fps

    def metre(self, f):
        """Pixels par mètre à la hauteur des joueurs, d'après la taille de leurs cadres."""
        return np.median([j["bbox"][3] - j["bbox"][1] for j in self.player_tracks[f].values()]) / HAUTEUR_CADRE_M

    def main_sur_le_ballon(self, f):
        """Une main, peu importe à qui, est-elle près du ballon vu à la frame `f` ?"""
        if f not in self.trajectoire or not self.player_tracks[f]:
            return False
        mains = self.poses(f)[1][:, POIGNETS].reshape(-1, 3)
        mains = mains[mains[:, 2] >= CONFIANCE_POIGNET, :2]
        distances = np.hypot(*(mains - centre(self.trajectoire[f])).T)
        return len(mains) > 0 and distances.min() <= DISTANCE_POIGNET * self.metre(f)

    def __call__(self, derniere_vue):
        vus = {}
        pas = max(1, round(self.fps / (self.frames[1] - self.frames[0]) / IMAGES_PAR_S)) if len(self.frames) > 1 else 1
        for k, f in enumerate(self.frames):
            if not derniere_vue < f <= derniere_vue + RECHERCHE_S * self.fps or k % pas:
                continue
            boites = [b for b in fusionner(self.candidats[f])
                      if b[4] >= CONFIANCE_BALLON and not sur_une_tete(centre(b), self.personnes, self.frames, k)]
            cadres = {i: j["bbox"] for i, j in self.player_tracks[f].items()}
            if not len(boites) or not cadres:
                continue
            metre = self.metre(f)
            cadres_poses, squelettes = self.poses(f)
            proches = []
            for i, rang in associer(cadres, cadres_poses).items():
                mains = squelettes[rang][POIGNETS]
                mains = mains[mains[:, 2] >= CONFIANCE_POIGNET, :2]
                proches += [(np.hypot(*(main - centre(b))) / metre, int(i), n)
                            for main in mains for n, b in enumerate(boites)]
            if proches:
                distance, i, n = min(proches)
                if distance <= DISTANCE_POIGNET:
                    vus.setdefault(i, {})[f] = boites[n][:4].tolist()
        if not vus:
            return None
        joueur = max(vus, key=lambda i: len(vus[i]))
        if len(vus[joueur]) < IMAGES_MIN:
            return None
        prise = derniere_vue if self.main_sur_le_ballon(derniere_vue) else min(vus[joueur])
        return joueur, vus[joueur], prise
