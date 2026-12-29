"""Position du ballon : la trajectoire la plus plausible parmi les détections candidates.

Garder la détection la plus sûre de chaque frame ne suffit pas : les modèles prennent des crânes
ou des genoux pour le ballon, parfois avec plus de confiance que le vrai ballon. On garde donc
toutes les détections, même peu sûres, puis on cherche la suite de positions qui :
- a la plus grande confiance totale ;
- se déplace à une vitesse possible pour un ballon (mouvement de la caméra retiré) ;
- évite les objets immobiles dans le décor (spectateurs) et les têtes des joueurs et des arbitres.
"""
import numpy as np
import pandas as pd

CONFIANCE_MIN = 0.05
TAILLES_IMAGE = (640, 1280)  # le ballon est petit : on cherche aussi dans l'image agrandie
IMAGES_PAR_S = 30        # au-delà, on saute des frames (positions interpolées)
VITESSE_MAX = 60.0       # diamètres de ballon par seconde (environ 15 m/s)
TROU_MAX_S = 0.5         # durée max sans détection à l'intérieur d'une trajectoire
COUT_DEPLACEMENT = 0.5   # pénalité d'un déplacement à la vitesse maximale
COUT_TROU = 0.05         # pénalité par frame analysée sans détection
COUT_SAUT = 1.5          # pénalité pour abandonner une trajectoire et en commencer une autre
IMMOBILE_S = 0.7         # demi-fenêtre (s) pour repérer un objet immobile dans le décor
PART_IMMOBILE = 0.5      # part des frames voisines où l'objet est au même endroit
POIDS_SUSPECT = 0.05     # confiance multipliée par ce poids pour une tête ou un objet immobile
POIDS_CORPS = 0.5        # idem dans la boîte d'une personne : souvent un bras ou un genou
PART_TETE = 0.16         # haut de la boîte d'une personne où peut être sa tête (toute la largeur : corps penché)


def fusionner(boites):
    """Regroupe les détections du même objet (plusieurs modèles ou tailles d'image)."""
    fusion = []
    for b in sorted(np.asarray(boites, dtype=float).reshape(-1, 5).tolist(), key=lambda b: -b[4]):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        for g in fusion:
            if g[0] <= cx <= g[2] and g[1] <= cy <= g[3]:
                g[4] = 1 - (1 - g[4]) * (1 - b[4])
                break
        else:
            fusion.append(b)
    return np.array(fusion).reshape(-1, 5)


def centres(boites):
    return np.column_stack([(boites[:, 0] + boites[:, 2]) / 2, (boites[:, 1] + boites[:, 3]) / 2])


def deplacer(H, points):
    """Points déplacés par l'homographie H (mouvement de la caméra)."""
    p = np.column_stack([points, np.ones(len(points))]) @ H.T
    return p[:, :2] / p[:, 2:]


def poids_position(point, personnes):
    """Crédit d'une détection selon sa place : tête d'une personne, reste du corps, ou en l'air."""
    x, y = point
    dedans = [(y - y1) / (y2 - y1) for x1, y1, x2, y2 in personnes if x1 <= x <= x2 and y1 <= y <= y2]
    if any(h <= PART_TETE for h in dedans):
        return POIDS_SUSPECT
    return POIDS_CORPS if dedans else 1.0


class BallTracker:
    def trajectoire(self, candidats, personnes, frames, fps, mouvement=None):
        """{frame: boîte du ballon} pour les frames analysées où il est trouvé.

        candidats : {frame: tableau N x 5}, pour les frames `frames` (triées) ;
        personnes : {frame: boîtes des joueurs et des arbitres} ;
        mouvement(a, b) : homographie pixels de a -> pixels de b, ou None (caméra supposée fixe).
        """
        frames = list(frames)
        boites = [fusionner(candidats[f]) for f in frames]
        if not any(len(b) for b in boites):
            return {}
        diametre = float(np.median(np.concatenate([b[:, 2] - b[:, 0] for b in boites if len(b)])))
        # Positions ramenées au décor de la première frame
        vers_decor, H = [np.eye(3)], np.eye(3)
        for a, b in zip(frames, frames[1:]):
            M = mouvement(b, a) if mouvement is not None else None
            H = H @ (M if M is not None else np.eye(3))
            vers_decor.append(H / H[2, 2])
        pos = [deplacer(h, centres(b)) if len(b) else np.empty((0, 2)) for h, b in zip(vers_decor, boites)]

        pas = (frames[-1] - frames[0]) / max(1, len(frames) - 1) or 1
        rayon = max(1, round(IMMOBILE_S * fps / pas))
        poids = []
        for t, b in enumerate(boites):
            p = b[:, 4].copy()
            voisines = [pos[u] for u in range(max(0, t - rayon), min(len(frames), t + rayon + 1)) if u != t]
            for i in range(len(b)):
                proches = sum(len(v) > 0 and np.linalg.norm(v - pos[t][i], axis=1).min() < diametre / 2
                              for v in voisines)
                immobile = proches > PART_IMMOBILE * len(voisines)
                p[i] *= min(POIDS_SUSPECT if immobile else 1.0, poids_position(centres(b)[i], personnes[frames[t]]))
            poids.append(p)

        # Programmation dynamique : meilleure trajectoire finissant sur chaque candidat
        trou_max = max(1, round(TROU_MAX_S * fps / pas))
        scores, precedents, meilleur = [], [], (0.0, None)  # meilleur : (score, (t, i)) toutes frames passées
        for t in range(len(frames)):
            s, p = np.zeros(len(boites[t])), [None] * len(boites[t])
            for i in range(len(boites[t])):
                choix = (meilleur[0] - COUT_SAUT, meilleur[1]) if meilleur[1] is not None else (0.0, None)
                for u in range(max(0, t - trou_max), t):
                    if not len(boites[u]):
                        continue
                    limite = VITESSE_MAX * diametre * (frames[t] - frames[u]) / fps
                    d = np.linalg.norm(pos[u] - pos[t][i], axis=1) / limite
                    total = np.where(d <= 1, scores[u] - COUT_DEPLACEMENT * d ** 2 - COUT_TROU * (t - u - 1), -np.inf)
                    j = int(total.argmax())
                    if total[j] > choix[0]:
                        choix = (float(total[j]), (u, j))
                s[i], p[i] = poids[t][i] + choix[0], choix[1]
            scores.append(s)
            precedents.append(p)
            if len(s) and s.max() > meilleur[0]:
                meilleur = (float(s.max()), (t, int(s.argmax())))
        trouve, etat = {}, meilleur[1]
        while etat is not None:
            t, i = etat
            trouve[frames[t]] = boites[t][i, :4].tolist()
            etat = precedents[t][i]
        return trouve

    def interpolate_ball_positions(self, ball_positions):
        ball_positions = [x.get(1,{}).get("bbox", []) for x in ball_positions]
        if not any(ball_positions):
            # Aucun ballon détecté dans toute la vidéo : rien à interpoler
            return [{} for _ in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions, columns=["x1", "y1", "x2", "y2"])

        #Interpolate missing values
        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()

        ball_positions = [{1:{"bbox":x}} for x in df_ball_positions.to_numpy().tolist()]

        return ball_positions
