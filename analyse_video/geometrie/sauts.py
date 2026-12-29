"""Position au sol d'un joueur en l'air.

Un joueur est placé sur le terrain par le bas de son cadre, supposé au sol. Quand il saute, le bas
du cadre monte dans l'image, ce que l'homographie prend pour un éloignement de la caméra : l'erreur
atteint 2 ou 3 m, justement au moment du rebond.

On reconnaît un saut à trois signes :
- les pieds sont plus hauts que juste avant ET que juste après (un joueur qui court vers le fond
  monte aussi dans l'image, mais ne redescend pas) ;
- la tête monte et redescend avec eux (sinon c'est un voisin qui entre dans le cadre) ;
- il reste assez longtemps en hauteur pour un saut pareil (chute libre) : un cadre qui change d'un
  coup de taille remonte et redescend trop vite.
Le joueur est alors placé sur la ligne entre son appui et sa réception.

Limites : il faut voir l'appui et la réception (suivi coupé en l'air : pas de correction) ; un
petit saut (moins de HAUTEUR_MIN) n'est pas corrigé, l'erreur reste alors sous 1 m environ.
"""
import numpy as np

DUREE_MAX = 1.0        # s entre l'appui et la réception
HAUTEUR_MIN = 0.10     # montée minimale, en part de la hauteur du joueur dans l'image (environ 20 cm)
TAILLE_JOUEUR_M = 2.0  # pour convertir la hauteur du cadre en mètres
PESANTEUR = 9.81
RACCORD_S = 0.15       # s : trou maximal entre deux morceaux du suivi d'un même joueur
RACCORD_ECART = 0.25   # écart maximal des pieds et de la tête au raccord, en part de la hauteur du joueur
PART_APPUI = 0.9       # on garde l'appui et la réception les plus proches donnant cette part de la montée


def montee(points, k, fps, taille):
    """(hauteur en pixels, (point au sol, appui, réception)) au k-ième instant ; (0, None) sans saut.

    points : tableau (frame, x des pieds, y des pieds, y de la tête), y vers le bas, caméra fixe.
    """
    t, candidats = points[:, 0], []
    for a in range(k):
        for b in range(k + 1, len(points)):
            duree = (t[b] - t[a]) / fps
            if duree > DUREE_MAX:
                break
            hauteur = min((points[a, 2:] - points[k, 2:]).min(), (points[b, 2:] - points[k, 2:]).min())
            if hauteur > 0:
                candidats.append((hauteur, duree, a, b))
    if not candidats:
        return 0.0, None
    maximum = max(c[0] for c in candidats)
    _, _, a, b = min((c for c in candidats if c[0] >= PART_APPUI * maximum), key=lambda c: c[1])
    sol = points[a, 1:3] + np.outer((t - t[a]) / (t[b] - t[a]), points[b, 1:3] - points[a, 1:3])

    # Temps passé au-dessus de la mi-hauteur : 0,7 fois le temps en l'air pour un saut parfait.
    # On compte 0,5 fois, pour tolérer des cadres imprécis.
    haut = sol[:, 1] - points[:, 2] >= maximum / 2
    debut = fin = k
    while debut > 0 and haut[debut - 1]:
        debut -= 1
    while fin + 1 < len(points) and haut[fin + 1]:
        fin += 1
    en_l_air = 2 * (t[fin] - t[debut] + 1) / fps
    if maximum > PESANTEUR * en_l_air ** 2 / 8 * taille / TAILLE_JOUEUR_M:
        return 0.0, None
    return maximum, (tuple(sol[k]), int(t[a]), int(t[b]))


def prolonger(points, autres, fps):
    """`points` d'un joueur, complétés par le morceau de suivi qui le précède et celui qui le suit.

    Le suivi change souvent d'identifiant pendant un saut, et la réception manque. autres : points des
    suivis de la même équipe ; on n'ajoute que celui qui continue au même endroit.
    """
    if not len(points):
        return points
    points = sorted(points)
    ecart_max = RACCORD_ECART * np.median([p[2] - p[3] for p in points])

    def raccord(bout, suites):
        proches = [(abs(s[0][0] - bout[0]), np.abs(np.subtract(s[0][1:], bout[1:])).max(), s) for s in suites if s]
        proches = [r for r in proches if r[0] <= RACCORD_S * fps and r[1] <= ecart_max]
        return min(proches, key=lambda r: r[1])[2] if proches else []

    premier, dernier = points[0], points[-1]
    avant = raccord(premier, [sorted((p for p in a if p[0] < premier[0]), reverse=True) for a in autres])
    apres = raccord(dernier, [sorted(p for p in a if p[0] > dernier[0]) for a in autres])
    return avant[::-1] + points + apres


def trouver_saut(points, centre, demi, fps):
    """((x, y) image des pieds ramenés au sol à la frame `centre`, frame d'appui, frame de réception).

    None si le joueur ne saute pas.

    demi : la montée doit se voir sur la plupart des frames de centre - demi à centre + demi.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 4)
    if len(points) < 3:
        return None
    lisses = points.copy()  # médiane sur 3 frames : un cadre isolé mal placé ne compte pas
    lisses[1:-1, 1:] = np.median(np.stack([points[:-2, 1:], points[1:-1, 1:], points[2:, 1:]]), axis=0)
    autour = np.flatnonzero(np.abs(lisses[:, 0] - centre) <= demi)
    taille = np.median(points[:, 2] - points[:, 3])
    if not len(autour) or taille <= 0:
        return None
    montees = {k: montee(lisses, k, fps, taille) for k in autour}
    if np.median([h for h, _ in montees.values()]) < HAUTEUR_MIN * taille:
        return None
    return montees[min(autour, key=lambda k: abs(lisses[k, 0] - centre))][1]
