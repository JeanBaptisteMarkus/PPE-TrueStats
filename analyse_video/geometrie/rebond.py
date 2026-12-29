"""Valeur d'un rebond détecté dans la vidéo, calculée par la fonction du terrain virtuel.

Pour chaque rebond :
1. on se place au moment où le rebondeur prend le ballon (la possession n'est confirmée
   que quelques frames plus tard) ;
2. le panier visé est celui dont on voit les repères pendant l'action (du tir au rebond) ;
   les repères de l'autre panier sont ignorés ;
3. on cherche, avant et après ce moment, la frame la plus proche où l'homographie est
   fiable (« ancre » : au moins MIN_REPERES_ANCRE repères concordants), puis on la propage
   jusqu'aux frames du rebond en suivant le mouvement de la caméra (voir camera.py) ;
4. les pieds des joueurs (voir appuis.py) sont projetés sur le terrain ; chaque joueur garde sa position
   médiane sur toutes les estimations (frames de la fenêtre x ancres) ; un joueur en l'air est
   ramené au sol, entre son appui et sa réception (voir sauts.py) ;
5. on se ramène au demi-terrain du panier visé (repère du terrain virtuel), on construit la
   situation (`analyser_situation`) ;
6. un adversaire entre 1 et 2 m dont la main est près du ballon conteste le rebond : il compte
   comme un adversaire au contact (à moins de 1 m), sans être déplacé (voir contestation.py) ;
7. on appelle `valeur_rebond`.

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

from .appuis import associer, points_au_sol
from .contestation import mains_pres_du_ballon
from .sauts import DUREE_MAX, prolonger, trouver_saut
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
POSES_PAR_S = 20            # squelettes calculés par seconde autour de la prise du ballon
MARGE_HORS_TERRAIN = 1.0    # m : un joueur projeté plus loin hors du terrain est jugé mal placé
DISTANCE_DOUBLON = 1.0      # m : deux suivis successifs de la même équipe plus proches que ça = même joueur
ATTENTE_REBONDEUR_S = 0.5    # s : un rebondeur caché à la prise est placé dès qu'il est visible, dans ce délai
PART_DOUBLON = 0.6          # part d'un cadre contenue dans un autre à partir de laquelle il fait double emploi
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
    contestataires: set = field(default_factory=set)  # adversaires entre 1 et 2 m, main près du ballon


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


def positions_terrain(frames, player_tracks, court_keypoints, panier_a_droite, fps, camera=None, poses=None):
    """Position médiane (m, terrain complet) de chaque joueur sur `frames`.

    Retourne ({id du suivi: (x, y)}, frames d'ancrage utilisées). Sans `camera`, seules les
    frames de `frames` qui sont elles-mêmes des ancres servent. Avec `poses` (frame -> squelettes),
    les pieds viennent du squelette (voir appuis.py) et non du bas du cadre.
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
            cadres = {i: player_tracks[f][i]["bbox"] for i in ids}
            sols = points_au_sol(cadres, poses(f), H) if poses else {i: pieds(c) for i, c in cadres.items()}
            projetes = vers_terrain(H, [sols[i] for i in ids])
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


def corriger_sauts(positions, prise, player_tracks, player_assignment, court_keypoints, panier_a_droite, fps,
                   camera, poses=None):
    """Copie de `positions` où les joueurs en l'air à la frame `prise` sont ramenés au sol.

    Avec `poses`, l'appui et la réception sont placés d'après le squelette : à ces instants, les
    joueurs se touchent souvent et le cadre du sauteur englobe les pieds d'un autre.
    """
    autorises, limite = REPERES_MOITIE[panier_a_droite], round(RECHERCHE_ANCRE_S * fps)

    def homographie_de(f):
        trouvees = [t for t in (ancre(court_keypoints, autorises, f, pas, limite) for pas in (-1, 1)) if t]
        if not trouvees:
            return None
        a, H = min(trouvees, key=lambda t: abs(t[0] - f))
        return H if a == f else camera.propager(H, a, f)

    H_prise = homographie_de(prise)
    if H_prise is None:
        return positions
    vers_prise = np.linalg.inv(H_prise)
    demi = round(DUREE_MAX * fps)
    points, equipes = {}, {}

    def appui(suite, f):
        """Position (m) du joueur au sol à la frame `f` de sa `suite`, d'après les squelettes."""
        _, x, y, tete = next(p for p in suite if p[0] == f)
        i = min((j for j in points if any(p[0] == f for p in points[j])),
                key=lambda j: min(np.abs(np.subtract(p[1:], (x, y, tete))).max() for p in points[j] if p[0] == f))
        H = homographie_de(f)
        sols = points_au_sol({j: c["bbox"] for j, c in player_tracks[f].items()}, poses(f), H)
        return vers_terrain(H, [sols[i]])[0]

    for f in range(max(0, prise - demi), min(len(player_tracks), prise + demi + 1)):
        ids = list(player_tracks[f])
        H = homographie_de(f) if ids else None
        if H is None:
            continue
        # Pieds vus depuis la caméra de la frame `prise` : seul le joueur bouge, plus la caméra
        cadres = [player_tracks[f][i]["bbox"] for i in ids]
        for i, cadre, (x, y) in zip(ids, cadres, vers_terrain(vers_prise @ H, [pieds(c) for c in cadres])):
            points.setdefault(i, []).append((f, x, y, y - (cadre[3] - cadre[1])))
            equipes[i] = player_assignment[f].get(i)
    corrigees = dict(positions)
    for i in positions:
        suite = prolonger(points.get(i, []), [points[j] for j in points if j != i and equipes[j] == equipes.get(i)], fps)
        saut = trouver_saut(suite, prise, max(1, round(FENETRE_S * fps)), fps)
        if saut is None:
            continue
        sol, depart, arrivee = saut
        if poses is None:
            corrigees[i] = tuple(vers_terrain(H_prise, [sol])[0])
        else:
            part = np.clip((prise - depart) / (arrivee - depart), 0, 1)
            corrigees[i] = tuple((1 - part) * appui(suite, depart) + part * appui(suite, arrivee))
    return corrigees


def frame_prise(rebond, decalage_possession):
    """Frame où le rebondeur prend le ballon (la possession est confirmée `decalage_possession` frames après)."""
    return max(0, rebond.frame - decalage_possession)


def equipe_majoritaire(frames, player_assignment, joueur):
    equipes = [player_assignment[f].get(joueur) for f in frames]
    equipes = [e for e in equipes if e in (1, 2)]
    return Counter(equipes).most_common(1)[0][0] if equipes else None


def part_contenue(a, b):
    """Part du cadre `a` recouverte par le cadre `b`."""
    largeur, hauteur = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0, largeur) * max(0, hauteur) / ((a[2] - a[0]) * (a[3] - a[1]))


def doublons(positions, equipes, player_tracks, frames, prioritaires=()):
    """Suivis à ignorer : un joueur dont le numéro de suivi change pendant `frames` y est placé deux fois.

    Deux suivis de la même équipe, au même endroit et jamais visibles ensemble sont le même joueur.
    De même pour un cadre bref (moins de la moitié des frames) contenu dans celui d'un coéquipier :
    le modèle a entouré deux fois le même joueur.
    On garde un suivi de `prioritaires` (rebondeur, joueurs reconnus), sinon le plus présent.
    """
    presence = {i: {f for f in frames if i in player_tracks[f]} for i in positions}
    rang = {i: k for k, i in enumerate(prioritaires)}

    def distincts(i, k):
        communes = presence[i] & presence[k]
        if not communes:
            return False
        return len(presence[i]) >= len(frames) / 2 or any(
            part_contenue(player_tracks[f][i]["bbox"], player_tracks[f][k]["bbox"]) < PART_DOUBLON for f in communes)

    ordre = sorted(positions, key=lambda i: (rang.get(i, len(rang)), -len(presence[i]), i))
    gardes, ignores = [], set()
    for i in ordre:
        if any(equipes[i] == equipes[k] and not distincts(i, k)
               and np.hypot(*np.subtract(positions[i], positions[k])) <= DISTANCE_DOUBLON for k in gardes):
            ignores.add(i)
        else:
            gardes.append(i)
    return ignores


def evaluer_rebond(rebond, player_tracks, court_keypoints, player_assignment, fps, decalage_possession,
                   taille_moyenne, rebonds_moyens, score=None, temps_restant=None, camera=None, profil=None,
                   equipes_lues=None, poses=None, ball_positions=None):
    """Valeur du rebond `rebond` (voir le docstring du module).

    - decalage_possession : frames entre la prise du ballon et la possession confirmée ;
    - score : (points de l'équipe 1, points de l'équipe 2), ou None (écart de 0) ;
    - temps_restant : secondes restantes dans le match, ou None (TEMPS_RESTANT_DEFAUT) ;
    - camera : SuiviCamera pour propager l'homographie quand les repères manquent (conseillé) ;
    - profil : fonction (id du suivi, équipe) -> joueur reconnu (attributs nom, prenom, taille,
      rebonds ; taille / rebonds à None si inconnus) ou None. Sans elle, ou pour un joueur non
      reconnu, taille et rebonds sont les moyennes NBA ;
    - equipes_lues : {id du suivi: équipe} sûres (numéro de maillot), prioritaires sur la couleur ;
    - poses : fonction frame -> squelettes (PoseJoueurs), pour placer les pieds précisément (conseillé) ;
    - ball_positions : centre du ballon par frame ; avec `poses`, un adversaire entre 1 et 2 m dont la
      main est près du ballon compte comme au contact.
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
    pas = max(1, round(fps / POSES_PAR_S))
    frames_poses = [f for f in frames if (f - prise) % pas == 0]
    if poses is not None:
        precises, _ = positions_terrain(frames_poses, player_tracks, court_keypoints,
                                        resultat.panier_a_droite, fps, camera, poses)
        positions.update(precises)
    if rebond.joueur not in positions:  # caché derrière un autre joueur au moment de la prise
        visibles = [f for f in range(prise, min(n, prise + round(ATTENTE_REBONDEUR_S * fps) + 1))
                    if rebond.joueur in player_tracks[f]]
        if poses is not None:  # sans squelette, ses bras levés fausseraient la position de ses pieds
            visibles = [f for f in visibles if rebond.joueur in associer(
                {i: j["bbox"] for i, j in player_tracks[f].items()}, poses(f)[0])] or visibles
        visibles = visibles[:demi + 1]
        ensuite, _ = positions_terrain(visibles, player_tracks, court_keypoints, resultat.panier_a_droite, fps,
                                       camera, poses)
        if rebond.joueur in ensuite:
            positions[rebond.joueur] = ensuite[rebond.joueur]
    if rebond.joueur not in positions:
        resultat.remarque = "rebondeur non placé sur le terrain"
        return resultat

    if camera is not None:
        positions = corriger_sauts(positions, prise, player_tracks, player_assignment, court_keypoints,
                                   resultat.panier_a_droite, fps, camera, poses)
    joueurs = {}
    for i, (x, y) in positions.items():
        equipe = rebond.equipe if i == rebond.joueur else (
            (equipes_lues or {}).get(i) or equipe_majoritaire(frames, player_assignment, i))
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

    prioritaires = [rebond.joueur] + sorted(set(resultat.identites) - {rebond.joueur})
    for i in doublons(resultat.positions, resultat.equipes, player_tracks, frames, prioritaires):
        for table in (joueurs, resultat.positions, resultat.equipes, resultat.identites):
            table.pop(i, None)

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
    if poses is not None and ball_positions is not None:
        s = resultat.situation
        proches = {i for i, j in joueurs.items() if any(j is a for a in s.adversaires_2m)}
        resultat.contestataires = mains_pres_du_ballon(proches, frames_poses, player_tracks, poses, ball_positions)
        au_contact = [joueurs[i] for i in sorted(resultat.contestataires)]
        s.adversaires_1m = s.adversaires_1m + au_contact
        s.adversaires_2m = [a for a in s.adversaires_2m if not any(a is j for j in au_contact)]
    resultat.valeur = valeur_rebond(resultat.situation)
    return resultat
