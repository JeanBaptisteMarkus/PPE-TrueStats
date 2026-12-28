"""Valeur d'un rebond détecté dans la vidéo, calculée par la fonction du terrain virtuel.

Pour chaque rebond :
1. on se place au moment où le rebondeur prend le ballon (la possession n'est confirmée
   que quelques frames plus tard) ;
2. le panier visé est celui dont on voit les repères pendant l'action (du tir au rebond) ;
   les repères de l'autre panier sont ignorés ;
3. on cherche, avant et après ce moment, la frame la plus proche où l'homographie est
   fiable (« ancre » : au moins MIN_REPERES_ANCRE repères concordants), puis on la propage
   jusqu'aux frames du rebond en suivant le mouvement de la caméra (voir camera.py) ;
4. les pieds des joueurs sont projetés sur le terrain ; chaque joueur garde sa position
   médiane sur toutes les estimations (frames de la fenêtre x ancres) ;
5. on se ramène au demi-terrain du panier visé (repère du terrain virtuel), on construit la
   situation (`analyser_situation`) et on appelle `valeur_rebond`.

Un joueur reconnu (numéro de maillot + effectif du match, voir identification/) garde sa
taille et sa moyenne de rebonds ; les autres reçoivent la moyenne des joueurs NBA du CSV
(les termes de taille et de stats sont alors neutres).
"""
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from terrain_virtuel.calcul_rebond import valeur_rebond
from terrain_virtuel.joueurs import Joueur
from terrain_virtuel.situation import SituationRebond, analyser_situation

from .terrain import (
    LARGEUR,
    LONGUEUR,
    MIN_REPERES_ANCRE,
    REPERES_MOITIE,
    REPERES_PANIER_DROITE,
    REPERES_PANIER_GAUCHE,
    homographie,
    pieds,
    vers_demi_terrain,
    vers_terrain,
)

FENETRE_S = 0.1             # demi-fenêtre (s) autour de la prise du ballon pour la médiane des positions
RECHERCHE_ANCRE_S = 3.0     # distance max (s) entre une frame du rebond et l'ancre dont on part
MARGE_HORS_TERRAIN = 1.0    # m : un joueur projeté plus loin hors du terrain est jugé mal placé
TEMPS_RESTANT_DEFAUT = 720  # s : sans --temps, on se place hors fin de match (pas de bonus « clutch »)


@dataclass
class ValeurRebond:
    """Résultat du calcul pour un rebond de la vidéo."""
    rebond: object                       # evenements.Rebond
    frame_prise: int                     # frame où le rebondeur prend le ballon
    valeur: Optional[float] = None       # None si la situation n'a pas pu être reconstruite
    remarque: str = ""                   # pourquoi la valeur manque, ou hypothèse faite
    situation: Optional[SituationRebond] = None
    positions: dict = field(default_factory=dict)  # id du suivi -> (x, y) en m, repère du terrain virtuel
    equipes: dict = field(default_factory=dict)    # id du suivi -> équipe (1 ou 2)
    panier_a_droite: Optional[bool] = None
    ancres: list = field(default_factory=list)     # frames d'homographie fiable utilisées
    identites: dict = field(default_factory=dict)  # id du suivi -> joueur reconnu (nom, taille, rebonds)


def moyennes_joueurs(fichier_joueurs):
    """(taille moyenne en cm, moyenne de rebonds) des joueurs du CSV."""
    df = pd.read_csv(fichier_joueurs)
    return float(df["Taille"].mean()), float(df["AverageRebond"].mean())


def panier_vise_a_droite(court_keypoints, frames):
    """True / False selon le panier dont les repères dominent sur `frames`, None sans repère."""
    vus = Counter(r["indice"] for f in frames for r in court_keypoints[f])
    droite = sum(n for i, n in vus.items() if i in REPERES_PANIER_DROITE)
    gauche = sum(n for i, n in vus.items() if i in REPERES_PANIER_GAUCHE)
    if droite == gauche == 0:
        return None
    return droite >= gauche


def ancre(court_keypoints, autorises, depart, pas, limite):
    """Première frame (depuis `depart`, dans le sens `pas`) à homographie fiable : (frame, H) ou None."""
    f = depart
    while 0 <= f < len(court_keypoints) and abs(f - depart) <= limite:
        H, gardes = homographie(court_keypoints[f], autorises=autorises)
        if H is not None and len(gardes) >= MIN_REPERES_ANCRE:
            return f, H
        f += pas
    return None


def positions_terrain(frames, player_tracks, court_keypoints, panier_a_droite, fps, camera=None):
    """Position médiane (m, terrain complet) de chaque joueur sur `frames`.

    Retourne ({id du suivi: (x, y)}, frames d'ancrage utilisées). Sans `camera`, seules les
    frames de `frames` qui sont elles-mêmes des ancres servent.
    """
    autorises = REPERES_MOITIE[panier_a_droite]
    limite = round(RECHERCHE_ANCRE_S * fps) if camera is not None else 0
    par_joueur, ancres = {}, set()
    for f in frames:
        for pas in (-1, 1):
            trouvee = ancre(court_keypoints, autorises, f, pas, limite)
            if trouvee is None:
                continue
            a, H_ancre = trouvee
            H = H_ancre if a == f else camera.propager(H_ancre, a, f)
            if H is None:
                continue
            ancres.add(a)
            ids = list(player_tracks[f])
            projetes = vers_terrain(H, [pieds(player_tracks[f][i]["bbox"]) for i in ids])
            for i, (x, y) in zip(ids, projetes):
                par_joueur.setdefault(int(i), []).append((x, y))
            if a == f:
                break  # la frame est elle-même une ancre : inutile de chercher de l'autre côté
    positions = {i: tuple(np.median(np.array(p), axis=0)) for i, p in par_joueur.items()}
    sur_terrain = {
        i: (x, y) for i, (x, y) in positions.items()
        if -MARGE_HORS_TERRAIN <= x <= LONGUEUR + MARGE_HORS_TERRAIN
        and -MARGE_HORS_TERRAIN <= y <= LARGEUR + MARGE_HORS_TERRAIN
    }
    return sur_terrain, sorted(ancres)


def frame_prise(rebond, decalage_possession):
    """Frame où le rebondeur prend le ballon (la possession est confirmée `decalage_possession` frames après)."""
    return max(0, rebond.frame - decalage_possession)


def equipe_majoritaire(frames, player_assignment, joueur):
    equipes = [player_assignment[f].get(joueur) for f in frames]
    equipes = [e for e in equipes if e in (1, 2)]
    return Counter(equipes).most_common(1)[0][0] if equipes else None


def evaluer_rebond(rebond, player_tracks, court_keypoints, player_assignment, fps, decalage_possession,
                   taille_moyenne, rebonds_moyens, score=None, temps_restant=None, camera=None, profil=None):
    """Valeur du rebond `rebond` (voir le docstring du module).

    - decalage_possession : frames entre la prise du ballon et la possession confirmée ;
    - score : (points de l'équipe 1, points de l'équipe 2), ou None (écart de 0) ;
    - temps_restant : secondes restantes dans le match, ou None (TEMPS_RESTANT_DEFAUT) ;
    - camera : SuiviCamera pour propager l'homographie quand les repères manquent (conseillé) ;
    - profil : fonction (id du suivi, équipe) -> joueur reconnu (attributs nom, prenom, taille,
      rebonds ; taille / rebonds à None si inconnus) ou None. Sans elle, ou pour un joueur non
      reconnu, taille et rebonds sont les moyennes NBA.
    """
    n = len(player_tracks)
    prise = frame_prise(rebond, decalage_possession)
    demi = max(1, round(FENETRE_S * fps))
    frames = range(max(0, prise - demi), min(n, prise + demi + 1))
    resultat = ValeurRebond(rebond=rebond, frame_prise=prise)

    if rebond.equipe not in (1, 2):
        resultat.remarque = "équipe du rebondeur inconnue"
        return resultat

    # Panier visé : repères vus du tir au rebond, élargi de la distance de recherche des ancres
    debut_action = rebond.tir.depart if getattr(rebond, "tir", None) is not None else prise
    marge = round(RECHERCHE_ANCRE_S * fps)
    action = range(max(0, min(debut_action, prise) - marge), min(n, rebond.frame + marge + 1))
    resultat.panier_a_droite = panier_vise_a_droite(court_keypoints, action)
    if resultat.panier_a_droite is None:
        resultat.remarque = "aucun repère du terrain pendant l'action"
        return resultat

    positions, resultat.ancres = positions_terrain(frames, player_tracks, court_keypoints,
                                                   resultat.panier_a_droite, fps, camera)
    if not resultat.ancres:
        resultat.remarque = (f"aucune frame avec {MIN_REPERES_ANCRE} repères du terrain concordants "
                             f"à moins de {RECHERCHE_ANCRE_S:g} s du rebond")
        return resultat
    if rebond.joueur not in positions:
        resultat.remarque = "rebondeur non placé sur le terrain"
        return resultat

    joueurs = {}
    for i, (x, y) in positions.items():
        equipe = rebond.equipe if i == rebond.joueur else equipe_majoritaire(frames, player_assignment, i)
        if equipe not in (1, 2):
            continue  # joueur sans équipe (arbitre passé au travers, suivi trop court...)
        reconnu = profil(i, equipe) if profil is not None else None
        if reconnu is None:
            j = Joueur(f"suivi_{i}", str(i), "Joueur", taille_moyenne, rebonds_moyens, equipe)
        else:
            j = Joueur(f"suivi_{i}", reconnu.nom, reconnu.prenom,
                       taille_moyenne if reconnu.taille is None else reconnu.taille,
                       rebonds_moyens if reconnu.rebonds is None else reconnu.rebonds, equipe)
            resultat.identites[i] = reconnu
        j.position = list(vers_demi_terrain(x, y, resultat.panier_a_droite))
        joueurs[i] = j
        resultat.positions[i] = tuple(j.position)
        resultat.equipes[i] = equipe

    rebondeur = joueurs[rebond.joueur]
    coequipiers = [j for j in joueurs.values() if j.equipe == rebond.equipe]
    adversaires = [j for j in joueurs.values() if j.equipe != rebond.equipe]
    points = score if score is not None else (0, 0)
    points_equipe, points_adverses = points[rebond.equipe - 1], points[2 - rebond.equipe]
    temps = TEMPS_RESTANT_DEFAUT if temps_restant is None else temps_restant
    if rebond.offensif is None:
        resultat.remarque = "type de rebond inconnu (tireur hors vidéo) : calculé comme défensif"

    resultat.situation = analyser_situation(rebondeur, coequipiers, adversaires, points_equipe, points_adverses,
                                            temps, offensif=bool(rebond.offensif))
    resultat.valeur = valeur_rebond(resultat.situation)
    return resultat
