"""Coupe les suivis qui passent d'un joueur à un adversaire.

Quand deux joueurs se croisent, le suivi peut échanger leurs numéros : le même identifiant désigne
un joueur puis l'autre, et le second hérite de l'équipe et du maillot du premier. Si les deux sont
adversaires, la couleur du maillot change d'un coup : on coupe le suivi à cet endroit et la suite
reçoit un nouvel identifiant.

On ne coupe que si toutes ces conditions sont réunies (sinon une ombre ou un bras devant le maillot
suffirait) : les deux morceaux ont franchement la couleur d'une équipe différente, presque toutes
leurs images sont d'accord, et un autre joueur est bien croisé à ce moment-là.

La couleur est mesurée de deux façons : telle quelle, et en donnant moins de poids à ce qui varie
pour un même maillot (surtout la luminosité, qui change avec l'ombre et les mouvements).

Limite : un échange entre deux coéquipiers ne se voit pas à la couleur. Il ne change pas l'équipe,
mais les numéros de maillot des deux joueurs peuvent se mélanger.
"""
import numpy as np

from .couleur_maillot import couleur_maillot, kmeans_pondere

DUREE_MIN = 0.25       # s : durée minimale de chaque morceau, et fenêtre de recherche du croisement
PURETE_MIN = 0.80      # part des images de chaque morceau qui ont la couleur de son équipe
COULEUR_NETTE = 0.30   # écart maximal à la couleur de l'équipe (0 : équipe foncée, 1 : équipe claire)
CROISEMENT_MIN = 0.5   # recouvrement des cadres des deux joueurs, en part du plus petit


def recouvrement(a, b):
    """Aire commune de deux cadres / aire du plus petit."""
    largeur, hauteur = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if largeur <= 0 or hauteur <= 0:
        return 0.0
    return largeur * hauteur / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def rupture(clarte, n_min):
    """Indice où une suite passe le mieux d'une équipe à l'autre, ou None.

    clarte : couleur du maillot sur l'axe entre les deux équipes (0 : équipe foncée, 1 : équipe claire).
    """
    clarte = np.asarray(clarte)
    claire, meilleur = clarte > 0.5, (0.0, None)
    for q in range(n_min, len(clarte) - n_min + 1):
        avant, apres = claire[:q].mean(), claire[q:].mean()
        meilleur = max(meilleur, (max(min(avant, 1 - apres), min(1 - avant, apres)), q), key=lambda c: c[0])
    purete, q = meilleur
    if q is None or purete < PURETE_MIN:
        return None
    bas, haut = sorted((np.median(clarte[:q]), np.median(clarte[q:])))
    return q if bas <= COULEUR_NETTE and haut >= 1 - COULEUR_NETTE else None


def _croise(player_tracks, i, frame, demi):
    for f in range(max(0, frame - demi), min(len(player_tracks), frame + demi + 1)):
        joueurs = player_tracks[f]
        if i in joueurs and any(recouvrement(joueurs[i]["bbox"], info["bbox"]) >= CROISEMENT_MIN
                                for j, info in joueurs.items() if j != i):
            return True
    return False


def couper_suivis_echanges(video_frames, player_tracks, fps):
    """Copie de player_tracks où un suivi passé d'une équipe à l'autre est coupé en deux identifiants."""
    couleurs = {}
    for f, joueurs in enumerate(player_tracks):
        for i, info in joueurs.items():
            couleur = couleur_maillot(video_frames[f], info["bbox"])
            if couleur is not None:
                couleurs.setdefault(i, []).append((f, couleur))
    tracks = [dict(joueurs) for joueurs in player_tracks]
    if len(couleurs) < 2:
        return tracks

    ids = sorted(couleurs)
    medianes = np.array([np.median([c for _, c in couleurs[i]], axis=0) for i in ids])
    _, centres = kmeans_pondere(medianes, 2, [len(couleurs[i]) for i in ids])
    foncee, claire = centres[np.argsort(centres[:, 0])]
    ecart = claire - foncee
    if not ecart.any():
        return tracks
    # Variation de chaque composante pour un même joueur
    poids = [len(couleurs[i]) for i in ids]
    bruit = np.average([1.48 * np.median(np.abs([c for _, c in couleurs[i]] - mediane), axis=0)
                        for i, mediane in zip(ids, medianes)], axis=0, weights=poids)
    axes = np.array([ecart, ecart / np.maximum(bruit, 1.0) ** 2])
    axes /= (axes @ ecart)[:, None]  # 0 : équipe foncée, 1 : équipe claire

    demi = max(3, round(DUREE_MIN * fps))
    suivant = max(max(joueurs, default=0) for joueurs in player_tracks) + 1
    a_voir = [(i, [f for f, _ in couleurs[i]], [axes @ (c - foncee) for _, c in couleurs[i]]) for i in ids]
    while a_voir:
        i, frames, clartes = a_voir.pop(0)
        ruptures = (rupture(mesure, demi) for mesure in np.transpose(clartes))
        q = next((q for q in ruptures if q is not None and _croise(tracks, i, frames[q], demi)), None)
        if q is None:
            continue
        for joueurs in tracks[frames[q]:]:
            if i in joueurs:
                joueurs[suivant] = joueurs.pop(i)
        a_voir += [(i, frames[:q], clartes[:q]), (suivant, frames[q:], clartes[q:])]
        suivant += 1
    return tracks
