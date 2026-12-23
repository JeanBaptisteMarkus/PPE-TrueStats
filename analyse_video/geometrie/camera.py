"""Suivi du mouvement de la caméra d'une frame à l'autre.

Quand le modèle ne trouve pas assez de repères du terrain (zoom, joueurs devant les lignes),
on repart d'une frame où l'homographie est fiable et on suit le décor (parquet, lignes,
public) image par image : le mouvement de la caméra entre deux frames est une homographie
pixel -> pixel, estimée sur des points suivis par flux optique, joueurs et bandeau de score
exclus. En les enchaînant, on obtient l'homographie image -> terrain de la frame voulue.
"""
import cv2
import numpy as np

BAS_IGNORE = 0.12       # part basse de l'image ignorée (bandeau de score, fixe à l'écran)
MARGE_JOUEUR = 10       # pixels exclus autour de chaque joueur (il bouge indépendamment de la caméra)
MIN_POINTS_SUIVIS = 50  # en dessous, le mouvement de la caméra n'est pas jugé fiable


class SuiviCamera:
    def __init__(self, frames, player_tracks):
        self.frames = frames
        self.player_tracks = player_tracks
        self._gris = {}
        self._mouvements = {}

    def gris(self, f):
        if f not in self._gris:
            self._gris[f] = cv2.cvtColor(self.frames[f], cv2.COLOR_BGR2GRAY)
        return self._gris[f]

    def masque(self, f):
        h, w = self.gris(f).shape
        m = np.full((h, w), 255, dtype=np.uint8)
        m[int((1 - BAS_IGNORE) * h):, :] = 0
        for info in self.player_tracks[f].values():
            x1, y1, x2, y2 = (int(v) for v in info["bbox"])
            m[max(0, y1 - MARGE_JOUEUR):y2 + MARGE_JOUEUR, max(0, x1 - MARGE_JOUEUR):x2 + MARGE_JOUEUR] = 0
        return m

    def mouvement(self, a, b):
        """Homographie pixels de la frame a -> pixels de la frame b (frames voisines), ou None."""
        if (a, b) not in self._mouvements:
            M = None
            points = cv2.goodFeaturesToTrack(self.gris(a), 800, 0.01, 8, mask=self.masque(a))
            if points is not None and len(points) >= MIN_POINTS_SUIVIS:
                suivis, ok, _ = cv2.calcOpticalFlowPyrLK(self.gris(a), self.gris(b), points, None)
                ok = ok.ravel() == 1
                if ok.sum() >= MIN_POINTS_SUIVIS:
                    M, gardes = cv2.findHomography(points[ok], suivis[ok], cv2.RANSAC, 2.0)
                    if M is None or gardes.sum() < MIN_POINTS_SUIVIS:
                        M = None
            self._mouvements[(a, b)] = M
        return self._mouvements[(a, b)]

    def propager(self, H_ancre, ancre, cible):
        """Homographie image -> terrain de la frame `cible`, à partir de celle de la frame `ancre`."""
        M = np.eye(3)
        pas = 1 if ancre > cible else -1
        for f in range(cible, ancre, pas):  # cible -> ... -> ancre
            m = self.mouvement(f, f + pas)
            if m is None:
                return None
            M = m @ M
        return H_ancre @ M
