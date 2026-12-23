"""Passage des pixels de l'image aux mètres du terrain, par homographie sur les repères.

Repère du terrain complet (en mètres), vu depuis la caméra de diffusion :
- x le long du terrain, de 0 (ligne de fond de gauche) à LONGUEUR (ligne de fond de droite) ;
- y en largeur, de 0 (ligne de touche du fond de l'image) à LARGEUR (ligne de touche côté caméra).

Les numéros des repères sont ceux du modèle `court_keypoint.pt` (dataset Roboflow
« NBA court keypoint detection »). Leur position a été vérifiée sur les 80 images annotées
du dataset : après homographie, les repères tombent à 2 cm près (médiane) de ces coordonnées.
"""
import cv2
import numpy as np

LONGUEUR = 28.65          # terrain NBA : 94 ft
LARGEUR = 15.24           # 50 ft
LANCER_FRANC = 5.79       # ligne des lancers francs, depuis la ligne de fond (19 ft)
RAQUETTE = (5.18, 10.06)  # bords de la raquette en largeur (16 ft de large, centrée)
CORNER_3PTS = (0.91, 14.33)  # lignes droites du tir à 3 points, à 3 ft des lignes de touche
REPERE_TOUCHE = 8.65      # repères 2 à 5 : sur les lignes de touche, à cette distance des lignes de fond
DISTANCE_PANIER = 1.6     # centre du panier, depuis la ligne de fond

REPERES_TERRAIN = {
    0: (LONGUEUR / 2, 0.0), 1: (LONGUEUR / 2, LARGEUR),          # ligne médiane
    2: (LONGUEUR - REPERE_TOUCHE, 0.0), 3: (REPERE_TOUCHE, 0.0),    # lignes de touche
    4: (REPERE_TOUCHE, LARGEUR), 5: (LONGUEUR - REPERE_TOUCHE, LARGEUR),
    # panier de droite : ligne de fond (du fond de l'image vers la caméra) et lancer franc
    6: (LONGUEUR, 0.0), 7: (LONGUEUR, CORNER_3PTS[0]), 8: (LONGUEUR, RAQUETTE[0]),
    9: (LONGUEUR - LANCER_FRANC, RAQUETTE[0]), 10: (LONGUEUR - LANCER_FRANC, RAQUETTE[1]),
    11: (LONGUEUR, RAQUETTE[1]), 12: (LONGUEUR, CORNER_3PTS[1]), 13: (LONGUEUR, LARGEUR),
    # panier de gauche : symétrique
    14: (0.0, 0.0), 15: (0.0, CORNER_3PTS[0]), 16: (0.0, RAQUETTE[0]),
    17: (LANCER_FRANC, RAQUETTE[0]), 18: (LANCER_FRANC, RAQUETTE[1]),
    19: (0.0, RAQUETTE[1]), 20: (0.0, CORNER_3PTS[1]), 21: (0.0, LARGEUR),
}
REPERES_PANIER_DROITE = set(range(6, 14))
REPERES_PANIER_GAUCHE = set(range(14, 22))
# Repères visibles quand la caméra filme une moitié de terrain : ligne médiane, lignes de
# touche de cette moitié, panier de cette moitié. Le modèle confond parfois les numéros des
# deux paniers ; une caméra de diffusion ne voit jamais les deux raquettes à la fois.
REPERES_MOITIE = {
    True: {0, 1, 2, 5} | REPERES_PANIER_DROITE,   # panier de droite
    False: {0, 1, 3, 4} | REPERES_PANIER_GAUCHE,  # panier de gauche
}

SEUIL_RANSAC = 0.5       # m : un repère projeté à plus de 50 cm de sa place est jugé faux
MIN_REPERES_ANCRE = 6    # homographie jugée fiable : au moins 6 repères concordants (2 de plus que le minimum)


def homographie(reperes_frame, seuil_ransac=SEUIL_RANSAC, autorises=None):
    """Homographie image -> terrain à partir des repères d'une frame, ou None.

    `reperes_frame` : liste de dicts {"indice", "x", "y"} (sortie de CourtKeypointDetector).
    `autorises` : si donné, seuls ces numéros de repères sont utilisés (voir REPERES_MOITIE).
    Il faut au moins 4 repères connus ; avec 5 ou plus, RANSAC écarte les repères mal placés.
    Retourne (H, indices des repères gardés).
    """
    connus = REPERES_TERRAIN.keys() if autorises is None else autorises & REPERES_TERRAIN.keys()
    points = [(r["indice"], r["x"], r["y"]) for r in reperes_frame if r.get("indice") in connus]
    if len(points) < 4:
        return None, []
    image = np.array([(x, y) for _, x, y in points], dtype=np.float32)
    terrain = np.array([REPERES_TERRAIN[i] for i, _, _ in points], dtype=np.float32)
    methode = cv2.RANSAC if len(points) >= 5 else 0
    H, masque = cv2.findHomography(image, terrain, methode, seuil_ransac)
    if H is None or abs(np.linalg.det(H)) < 1e-12:
        return None, []
    gardes = [i for (i, _, _), ok in zip(points, masque.ravel()) if ok]
    if len(gardes) < 4:
        return None, []
    return H, gardes


def vers_terrain(H, points_image):
    """Projette des points (x, y) de l'image sur le terrain (m)."""
    if len(points_image) == 0:
        return np.empty((0, 2))
    pts = np.asarray(points_image, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def pieds(bbox):
    """Point de contact d'un joueur avec le sol : milieu du bas de sa boîte."""
    x1, _, x2, y2 = bbox
    return ((x1 + x2) / 2, y2)


def vers_demi_terrain(x, y, panier_a_droite):
    """Coordonnées du terrain virtuel : x depuis la ligne de fond du panier visé, y en largeur.

    Le terrain virtuel place le panier à gauche (ligne de fond en x = 0). Pour le panier
    de droite, on tourne le terrain d'un demi-tour (les distances ne changent pas).
    """
    if panier_a_droite:
        return LONGUEUR - x, LARGEUR - y
    return x, y
