"""Détection des tirs (réussis ou ratés) et des rebonds.

Règle, frame par frame (coordonnées image, y vers le bas) :

1. départ : le ballon quitte un joueur (possession -> personne), ou il est déjà
   en l'air au début de la vidéo (tireur inconnu). Un adversaire qui n'a le ballon qu'un
   instant juste avant est un défenseur au contact : le tireur est le porteur précédent ;
2. tir : sans que personne ne le récupère, le ballon monte au-dessus du centre
   de la zone du panier, puis redescend dans cette zone en moins de DUREE_VOL_MAX.
   Une passe est attrapée avant, ou ne monte pas assez. Un tir du coin peut croiser
   la zone à l'image pendant sa montée : tant que le ballon monte, on ne juge rien ;
3. issue : le tir est réussi si le ballon ressort de la zone par le bas, dans sa
   partie centrale (il passe dans le cercle). Il est raté s'il en ressort par un
   autre côté, ou si un joueur le récupère dans la zone. Seule une vraie vue du ballon
   compte : une position interpolée ne prouve pas qu'il est passé dans le cercle.
   Tant qu'on voit le ballon dans la zone (rebonds sur le cercle, claquettes), on attend.
   Si la vidéo s'arrête avant la sortie, le tir est compté mais son issue est inconnue ;
4. rebond : première récupération du ballon après un tir raté, dans les
   DUREE_REBOND_MAX secondes. Un joueur qui frôle le ballon juste avant qu'un autre
   le prenne n'est pas le rebondeur. Offensif si le rebondeur est de l'équipe du tireur.
   Si le ballon n'a pas été vu pendant cette récupération, il est caché dans les mains
   de quelqu'un : on cherche qui (voir detection/ballon_cache.py).

La zone du panier est le cadre détecté par le modèle (panneau + cercle pour
panier.pt), élargi d'une marge proportionnelle à sa largeur plus un diamètre de
ballon : la règle ne dépend ni de la résolution ni du zoom. Les durées sont en
secondes et converties avec les images/s de la vidéo.

Limites : vue 2D (un ballon qui passe devant ou derrière le cercle peut être
mal jugé) ; un « air ball » qui n'approche pas du panier n'est pas compté comme
un tir.
"""
import math
from dataclasses import dataclass, field
from typing import Optional

from .ball_acquisition_detector import DUREE_POSSESSION_MIN

DUREE_VOL_MAX = 3.0      # s entre le départ du ballon et son arrivée au panier
DUREE_ISSUE_MAX = 1.5    # s sans voir le ballon dans la zone du panier avant d'abandonner
DUREE_REBOND_MAX = 5.0   # s entre la sortie du ballon et la récupération
DUREE_CONTACT_MAX = 0.25  # s : possession plus courte d'un adversaire avant le tir = défenseur au contact ; même durée pour un ballon frôlé au rebond
RECHERCHE_TIREUR = 1.5   # s : recul maximal pour trouver le porteur précédent
MARGE_ZONE = 0.25        # marge autour du cadre du panier, en largeurs de cadre
DESCENTE_MIN = 0.5       # le ballon redescend s'il est à ce nombre de diamètres sous son sommet
BANDE_CENTRALE = 0.30    # demi-largeur (en largeurs de cadre) de la sortie « dans le cercle »


@dataclass
class Tir:
    depart: int                 # frame où le ballon quitte le tireur
    tireur: Optional[int]       # id du suivi du tireur (None : tir commencé avant la vidéo)
    equipe: Optional[int]       # équipe du tireur (1, 2 ou None)
    arrivee: int                # première frame du ballon dans la zone du panier
    fin: int                    # frame où le ballon quitte la zone (ou est récupéré)
    reussi: Optional[bool]      # None : la vidéo s'arrête avant l'issue


@dataclass
class Rebond:
    frame: int                  # frame où la possession est confirmée
    joueur: int                 # id du suivi du rebondeur
    equipe: Optional[int]
    offensif: Optional[bool]    # None si l'équipe du tireur ou du rebondeur est inconnue
    tir: Tir
    ballon_cache: dict = field(default_factory=dict)  # {frame: boîte} du ballon revu dans les mains du rebondeur


def zone_panier(cadre, diametre_ballon=0.0, marge=MARGE_ZONE):
    """Cadre du panier élargi : (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = cadre
    m = marge * (x2 - x1) + diametre_ballon
    return x1 - m, y1 - m, x2 + m, y2 + m


def _dans(point, zone):
    x, y = point
    return zone[0] <= x <= zone[2] and zone[1] <= y <= zone[3]


class DetecteurTirs:
    def __init__(self, fps, diametre_ballon=0.0, duree_vol_max=DUREE_VOL_MAX,
                 duree_issue_max=DUREE_ISSUE_MAX, duree_rebond_max=DUREE_REBOND_MAX):
        self.diametre_ballon = diametre_ballon
        self.frames_vol = max(1, round(duree_vol_max * fps))
        self.frames_issue = max(1, round(duree_issue_max * fps))
        self.frames_rebond = max(1, round(duree_rebond_max * fps))
        self.frames_contact = DUREE_CONTACT_MAX * fps
        self.frames_tireur = round(RECHERCHE_TIREUR * fps)
        self.decalage = max(1, math.ceil(DUREE_POSSESSION_MIN * fps)) - 1  # de la prise à la confirmation

    def detecter(self, ball_positions, possession, paniers, equipes=None, vues=None, porteur_cache=None):
        """Retourne (tirs, rebonds).

        ball_positions[t] : centre (x, y) du ballon ou (None, None)
        possession[t]     : id du porteur ou -1
        paniers[t]        : cadre (x1, y1, x2, y2) du panier ou None
        equipes[t]        : {id de suivi: équipe} (facultatif)
        vues              : frames où le ballon est vraiment vu (défaut : toutes)
        porteur_cache     : fonction dernière frame où le ballon est vu -> (id, {frame: boîte}, prise) ou None
        """
        n = len(ball_positions)
        equipes = equipes or [{}] * n
        vues = set(range(n)) if vues is None else vues
        tirs, rebonds = [], []
        t = 0
        while t < n:
            depart = self._prochain_depart(possession, t)
            if depart is None:
                break
            tir = self._suivre_tir(ball_positions, possession, paniers, equipes, depart, vues)
            if tir is None:
                t = depart + 1
                continue
            tirs.append(tir)
            if tir.reussi is False:
                rebond = self._chercher_rebond(possession, equipes, tir, vues, porteur_cache)
                if rebond:
                    rebonds.append(rebond)
            t = tir.fin + 1
        return tirs, rebonds

    @staticmethod
    def _prochain_depart(possession, debut):
        for t in range(debut, len(possession)):
            if possession[t] == -1 and (t == 0 or possession[t - 1] != -1):
                return t
        return None

    def _tireur(self, possession, equipes, depart):
        """(id, équipe) du tireur quand le ballon part à la frame `depart` (None, None si inconnu)."""
        if depart == 0:
            return None, None
        dernier = possession[depart - 1]
        equipe = equipes[depart - 1].get(dernier)
        debut = depart - 1
        while debut > 0 and possession[debut - 1] == dernier:
            debut -= 1
        if depart - debut < self.frames_contact:
            for t in range(debut - 1, max(-1, debut - 1 - self.frames_tireur), -1):
                if possession[t] != -1:
                    precedente = equipes[t].get(possession[t])
                    if None not in (equipe, precedente) and precedente != equipe:
                        return possession[t], precedente
                    break
        return dernier, equipe

    def _suivre_tir(self, ball_positions, possession, paniers, equipes, depart, vues):
        n = len(ball_positions)
        tireur, equipe = self._tireur(possession, equipes, depart)

        # 1. le ballon monte au-dessus du centre de la zone, puis y redescend, sans être récupéré
        monte = False
        sommet = math.inf  # hauteur la plus haute du vol, par rapport au panier (la caméra bouge)
        arrivee = None
        for t in range(depart, min(n, depart + self.frames_vol + 1)):
            if possession[t] != -1:
                return None  # attrapé avant le panier : passe, pas un tir
            if ball_positions[t][0] is None or paniers[t] is None:
                continue
            zone = zone_panier(paniers[t], self.diametre_ballon)
            if ball_positions[t][1] < (zone[1] + zone[3]) / 2:
                monte = True
            hauteur = ball_positions[t][1] - paniers[t][1]
            sommet = min(sommet, hauteur)
            descend = hauteur > sommet + DESCENTE_MIN * self.diametre_ballon
            if monte and descend and _dans(ball_positions[t], zone):
                arrivee = t
                break
        if arrivee is None:
            return None

        # 2. issue : sortie de la zone par le bas au centre (réussi), sinon raté
        derniere_vue = arrivee
        for t in range(arrivee + 1, n):
            if t > derniere_vue + self.frames_issue:
                return None  # ballon perdu de vue : on ne compte rien
            if possession[t] != -1:
                return Tir(depart, tireur, equipe, arrivee, t, reussi=False)
            if t not in vues or ball_positions[t][0] is None or paniers[t] is None:
                continue
            zone = zone_panier(paniers[t], self.diametre_ballon)
            if _dans(ball_positions[t], zone):
                derniere_vue = t
                continue
            x, y = ball_positions[t]
            x1, _, x2, _ = paniers[t]
            centre_x = (x1 + x2) / 2
            reussi = y > zone[3] and abs(x - centre_x) <= BANDE_CENTRALE * (x2 - x1)
            return Tir(depart, tireur, equipe, arrivee, t, reussi=bool(reussi))
        return Tir(depart, tireur, equipe, arrivee, n - 1, reussi=None)  # la vidéo s'arrête avant l'issue

    def _premiere_prise(self, possession, debut, fin):
        """Première frame de possession entre `debut` et `fin`, sans les ballons seulement frôlés.

        Un joueur qui n'a le ballon qu'un instant, juste avant un autre, l'a touché sans le prendre.
        """
        t = next((t for t in range(debut, fin) if possession[t] != -1), None)
        while t is not None:
            perte = next((k for k in range(t, len(possession)) if possession[k] != possession[t]), None)
            if perte is None or perte - t >= self.frames_contact:
                return t
            suivante = next((k for k in range(perte, min(fin, perte + round(self.frames_contact) + 1))
                             if possession[k] != -1), None)
            if suivante is None or possession[suivante] == possession[t]:
                return t
            t = suivante
        return None

    def _chercher_rebond(self, possession, equipes, tir, vues, porteur_cache):
        fin = min(len(possession), tir.fin + self.frames_rebond + 1)
        t = self._premiere_prise(possession, tir.arrivee, fin)
        joueur, boites = (None if t is None else possession[t]), {}
        if porteur_cache is not None and (t is None or vues.isdisjoint(range(t - self.decalage, t + 1))):
            derniere_vue = max((v for v in vues if v < (fin if t is None else t)), default=tir.arrivee)
            cache = porteur_cache(max(derniere_vue, tir.arrivee))
            if cache is not None:
                joueur, boites, prise = cache
                t = min(prise + self.decalage, len(possession) - 1)
        if t is None:
            return None
        equipe = equipes[max(boites, default=t)].get(joueur)
        offensif = None if equipe is None or tir.equipe is None else equipe == tir.equipe
        return Rebond(t, joueur, equipe, offensif, tir, boites)
