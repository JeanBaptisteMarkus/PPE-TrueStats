"""Équipe d'un joueur entouré, d'après la part claire de son torse (squelette).

Dans une mêlée, le suivi peut passer d'un joueur à un adversaire sans que la couleur médiane du
maillot le montre : les bras, le ballon et l'ombre cachent la moitié du torse. Mais un maillot clair
garde des zones claires, alors qu'un maillot foncé n'en a presque pas. On compare donc le quart le
plus clair du torse à celui des autres joueurs de la même image.
"""
import cv2
import numpy as np

from ..geometrie.appuis import associer

COINS_TORSE = [5, 6, 12, 11]  # épaules et hanches du squelette COCO
CONFIANCE_CORPS = 0.5
IMAGES_MIN = 3                # images où le joueur peut être comparé aux deux équipes
POSES_PAR_S = 20              # squelettes regardés par seconde autour du rebond
FENETRES_S = (0.1, 0.25)      # demi-fenêtres (s) qui doivent être d'accord pour corriger une équipe
ECART_MIN = 40                # écart de clarté (0-255) entre les deux équipes pour pouvoir trancher


def clarte_torse(image, squelette):
    """Clarté (0-255) que dépasse le quart le plus clair du torse, ou None si le torse n'est pas visible."""
    coins = squelette[COINS_TORSE]
    if coins[:, 2].min() < CONFIANCE_CORPS:
        return None
    masque = np.zeros(image.shape[:2], np.uint8)
    cv2.fillConvexPoly(masque, cv2.convexHull(coins[:, :2].astype(np.int32)), 1)
    pixels = image[masque > 0]
    if not len(pixels):
        return None
    return float(np.percentile(cv2.cvtColor(pixels[None], cv2.COLOR_BGR2LAB)[0, :, 0], 75))


def equipe_au_torse(video_frames, frames, joueur, player_tracks, player_assignment, poses):
    """Équipe (1 ou 2) du suivi `joueur` pendant `frames`, ou None si on ne peut pas trancher."""
    positions = []  # 0 : clarté de l'équipe 2, 1 : clarté de l'équipe 1
    for f in frames:
        cadres = {i: j["bbox"] for i, j in player_tracks[f].items()}
        boites, squelettes = poses(f)
        clartes = {i: clarte_torse(video_frames[f], squelettes[rang]) for i, rang in associer(cadres, boites).items()}
        autres = {1: [], 2: []}
        for i, c in clartes.items():
            if i != joueur and c is not None and player_assignment[f].get(i) in autres:
                autres[player_assignment[f][i]].append(c)
        if clartes.get(joueur) is None or not autres[1] or not autres[2]:
            continue
        claire, foncee = np.median(autres[1]), np.median(autres[2])
        if abs(claire - foncee) >= ECART_MIN:
            positions.append((clartes[joueur] - foncee) / (claire - foncee))
    if len(positions) < IMAGES_MIN:
        return None
    return 1 if np.median(positions) > 0.5 else 2


def equipes_a_corriger(video_frames, prise, rebondeur, player_tracks, player_assignment, poses, fps):
    """{id du suivi: équipe} des joueurs dont le torse contredit l'équipe au moment de la prise.

    Un suivi qui passe plusieurs fois d'un joueur à un adversaire garde l'équipe la plus fréquente,
    parfois fausse au moment du rebond. On ne corrige que si une fenêtre courte et une plus longue
    donnent la même équipe. Le rebondeur est exclu : ses bras levés et le ballon cachent son torse.
    """
    pas = max(1, round(fps / POSES_PAR_S))

    def fenetre(joueur, duree):
        k = max(1, round(duree * fps) // pas)
        frames = range(prise - k * pas, prise + k * pas + 1, pas)
        return [f for f in frames if 0 <= f < len(player_tracks) and joueur in player_tracks[f]]

    corrections = {}
    for joueur in sorted({i for f in range(max(0, prise - pas), min(len(player_tracks), prise + pas + 1))
                          for i in player_tracks[f]} - {rebondeur}):
        actuelles = [player_assignment[f].get(joueur) for f in fenetre(joueur, FENETRES_S[0])]
        actuelles = [e for e in actuelles if e in (1, 2)]
        if not actuelles:
            continue
        autre = 3 - max(set(actuelles), key=actuelles.count)
        if all(equipe_au_torse(video_frames, fenetre(joueur, d), joueur, player_tracks, player_assignment,
                               poses) == autre for d in FENETRES_S):
            corrections[joueur] = autre
    return corrections


def frame_echange(player_tracks, joueur, debut, fin, mouvement=None):
    """Première frame du suivi `joueur` après son plus grand saut de côté entre `debut` et `fin`.

    Quand un suivi passe d'un joueur à son voisin, son cadre se décale d'un coup. mouvement(a, b) :
    homographie pixels de a -> pixels de b (mouvement de la caméra), ou None.
    """
    frames = [f for f in range(debut, fin + 1) if joueur in player_tracks[f]]
    meilleur = (-1.0, frames[0])
    for a, b in zip(frames, frames[1:]):
        avant, apres = player_tracks[a][joueur]["bbox"], player_tracks[b][joueur]["bbox"]
        point = np.array([(avant[0] + avant[2]) / 2, (avant[1] + avant[3]) / 2, 1.0])
        M = mouvement(a, b) if mouvement is not None else None
        if M is not None:
            point = M @ point
        saut = abs((apres[0] + apres[2]) / 2 - point[0] / point[2]) / (b - a)
        meilleur = max(meilleur, (saut, b), key=lambda m: m[0])
    return meilleur[1]


def separer_suivi(player_tracks, player_assignment, joueur, debut, equipe):
    """Donne un nouvel identifiant, dans l'équipe `equipe`, au suivi `joueur` à partir de la frame `debut`.

    Modifie les deux listes et retourne le nouvel identifiant.
    """
    nouveau = max(max(joueurs, default=0) for joueurs in player_tracks) + 1
    for joueurs, equipes in zip(player_tracks[debut:], player_assignment[debut:]):
        if joueur in joueurs:
            joueurs[nouveau] = joueurs.pop(joueur)
            equipes.pop(joueur, None)
            equipes[nouveau] = equipe
    return nouveau
