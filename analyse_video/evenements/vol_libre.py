"""Retire les fausses possessions : un ballon en vol qui passe près d'un joueur sans être touché.

La possession est donnée au joueur le plus proche du ballon. Pendant un tir en cloche, le ballon
peut rester plusieurs images juste au-dessus d'un joueur : il semble l'avoir, puis le perdre, ce
qui crée un faux rebond. Or un ballon que personne ne touche suit une parabole : vitesse
horizontale constante et accélération verticale égale à la pesanteur. On compare la trajectoire
(mouvement de la caméra retiré) à cette parabole, un peu avant, pendant et un peu après la possession.
"""
import numpy as np

DIAMETRE_BALLON_M = 0.24
PESANTEUR = 9.81
MARGE_S = 0.1          # s ajoutées avant et après : un joueur qui touche le ballon change sa trajectoire
DUREE_MAX = 1.0        # s : au-delà, le ballon ne peut pas rester en vol près d'un même joueur
ECART_MAX = 0.10       # écart moyen à la parabole, en diamètres de ballon (vol : 0,05 ; ballon tenu : 0,2 et plus)
PESANTEUR_RELATIVE = (0.5, 2.0)  # accélération mesurée / pesanteur (l'échelle vient de la taille du ballon)
POINTS_MIN = 8


def _trajectoire(ball_positions, frames, mouvement):
    """[(t, x, y)] dans le repère de la première frame, ou None si la caméra n'est pas suivie."""
    M, points = np.eye(3), []
    for f in frames:
        if f > frames[0] and mouvement is not None:
            pas = mouvement(f, f - 1)
            if pas is None:
                return None
            M = M @ pas
        x, y = ball_positions[f]
        if x is not None:
            p = M @ np.array([x, y, 1.0])
            points.append((f - frames[0], p[0] / p[2], p[1] / p[2]))
    return np.array(points)


def en_vol_libre(ball_positions, frames, diametre_ballon, fps, mouvement=None):
    """True si le ballon suit une chute libre sur toutes les `frames` (consécutives)."""
    if diametre_ballon <= 0:
        return False
    points = _trajectoire(ball_positions, frames, mouvement)
    if points is None or len(points) < POINTS_MIN:
        return False
    t, x, y = points.T
    droite, parabole = np.polyfit(t, x, 1), np.polyfit(t, y, 2)
    ecarts = [np.sqrt(np.mean((np.polyval(modele, t) - mesure) ** 2)) / diametre_ballon
              for modele, mesure in ((droite, x), (parabole, y))]
    pesanteur = PESANTEUR * diametre_ballon / DIAMETRE_BALLON_M / fps ** 2  # pixels / frame²
    return max(ecarts) <= ECART_MAX and PESANTEUR_RELATIVE[0] <= 2 * parabole[0] / pesanteur <= PESANTEUR_RELATIVE[1]


def retirer_possessions_en_vol(possession, ball_positions, diametre_ballon, fps, decalage=0, mouvement=None):
    """Copie de `possession` où les passages du ballon en vol près d'un joueur valent -1.

    decalage : frames entre l'arrivée du ballon et la possession confirmée ;
    mouvement(a, b) : homographie de la caméra entre deux frames voisines (SuiviCamera.mouvement).
    """
    resultat, n, marge = list(possession), len(possession), round(MARGE_S * fps)
    debut = 0
    while debut < n:
        fin = debut
        while fin + 1 < n and possession[fin + 1] == possession[debut]:
            fin += 1
        if possession[debut] != -1 and fin - debut + decalage <= DUREE_MAX * fps:
            frames = range(max(0, debut - decalage - marge), min(n, fin + marge + 1))
            if en_vol_libre(ball_positions, frames, diametre_ballon, fps, mouvement):
                resultat[debut:fin + 1] = [-1] * (fin + 1 - debut)
        debut = fin + 1
    return resultat
