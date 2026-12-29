"""Pipeline d'analyse vidéo : `python -m analyse_video [video.mp4] [--sans-cache]`.

Étapes :
1. détection des repères du terrain et des paniers ;
2. détection et suivi des joueurs, des arbitres et du ballon ;
3. attribution des équipes / identités, possession, passes, interceptions ;
4. détection des tirs (réussis / ratés) puis des rebonds offensifs / défensifs ;
5. valeur de chaque rebond : joueurs placés en mètres par homographie sur les repères du
   terrain, joueurs reconnus par leur numéro de maillot (avec --effectif), score et temps restant
   lus sur le tableau de score, puis fonction du terrain virtuel ;
6. export des frames de tir / rebond, des valeurs (CSV + vue de dessus) et de la vidéo annotée.

Les résultats vont dans output_videos/<nom de la vidéo>/ et le cache des
détections dans stubs/<nom de la vidéo>_<taille>/ : chaque vidéo a les siens.
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config
from .affichage import (
    ArbitresDrawer,
    BallTracksDrawer,
    BasketDrawer,
    CourtKeypointDrawer,
    PlayerTracksDrawer,
    ReboundDrawer,
    TeamBallControlDrawer,
)
from .affichage.terminal import attention, champ, instant, plages, section, tableau, titre
from .affichage.vue_terrain import dessiner_vue_rebond, etiquette
from .detection import (
    BallTracker,
    BasketDetector,
    CourtKeypointDetector,
    DetecteurObjets,
    PorteurCache,
    PoseJoueurs,
    TeamAssigner,
    suivre,
    vues_du_ballon,
)
from .detection.ball_tracker import CONFIANCE_MIN, IMAGES_PAR_S, TAILLES_IMAGE
from .equipes import (
    EquipesParCouleur,
    couper_suivis_echanges,
    equipe_au_torse,
    equipes_a_corriger,
    frame_echange,
    separer_suivi,
)
from .geometrie import SuiviCamera, evaluer_rebond, frame_prise, moyennes_joueurs
from .evenements import (
    BallAcquisitionDetector,
    DetecteurTirs,
    PassAndInterceptionDetector,
    paniers_par_frame,
    retirer_possessions_en_vol,
)
from .identification import (
    LecteurNumeros,
    charger_effectif,
    effectif_par_equipe,
    equipe_du_numero,
    lectures_autour,
    numero_du_joueur,
)
from .tableau import LecteurTableau, creer_ocr, scores_par_equipe
from .utils.video_utils import lire_fps, read_video, save_video
from terrain_virtuel.export import ligne_export


def positions_ballon(ball_tracks):
    """Centre (x, y) du ballon pour chaque frame, ou (None, None) s'il n'est pas détecté."""
    ball_positions = []
    for frame_ball in ball_tracks:
        bbox = frame_ball.get(1, {}).get("bbox", None)
        if bbox:
            x1, y1, x2, y2 = bbox
            ball_positions.append(((x1 + x2) // 2, (y1 + y2) // 2))
        else:
            ball_positions.append((None, None))
    return ball_positions


def dossiers_pour_video(input_video_path):
    """(dossier de cache, dossier de sortie) propres à une vidéo.

    Le cache est identifié par le nom ET la taille du fichier, pour ne jamais
    relire les détections d'une autre vidéo portant le même nom.
    """
    chemin = Path(input_video_path)
    taille = chemin.stat().st_size if chemin.exists() else 0
    return config.DOSSIER_STUBS / f"{chemin.stem}_{taille}", config.DOSSIER_SORTIE / chemin.stem


def nombre_evenements(evenements_par_frame):
    """Nombre de frames où un événement (passe, interception) a eu lieu (-1 = aucun)."""
    return sum(1 for e in evenements_par_frame if e != -1)


def diametre_ballon(ball_tracks):
    """Diamètre médian du ballon en pixels (0 si jamais détecté)."""
    largeurs = [f[1]["bbox"][2] - f[1]["bbox"][0] for f in ball_tracks if f.get(1, {}).get("bbox")]
    return float(np.median(largeurs)) if largeurs else 0.0


def enregistrer_frames(video_frames, indices, dossier, prefixe):
    """Enregistre les frames `indices` en JPEG dans `dossier` (en retirant celles d'une analyse précédente)."""
    os.makedirs(dossier, exist_ok=True)
    for ancien in Path(dossier).glob(f"{prefixe}_*.jpg"):
        ancien.unlink()
    for idx in indices:
        cv2.imwrite(os.path.join(dossier, f"{prefixe}_{idx:04d}.jpg"), video_frames[idx])


def corriger_ballon_cache(rebond, video_frames, trajectoire, vues, player_tracks, player_assignment, possession,
                          poses, camera):
    """Remet d'accord le suivi, les équipes, la possession et le ballon avec un rebond trouvé par les poignets.

    Le ballon était perdu de vue : ce que le programme en disait alors (positions, possession) est faux.
    """
    revu, fin = min(rebond.ballon_cache), max(rebond.ballon_cache)
    derniere_vue = max((f for f in vues if f < revu), default=-1)
    equipe = equipe_au_torse(video_frames, sorted(rebond.ballon_cache), rebond.joueur, player_tracks,
                             player_assignment, poses)
    if equipe is not None and equipe != rebond.equipe:
        # Le suivi est passé d'un adversaire au rebondeur pendant la mêlée
        echange = frame_echange(player_tracks, rebond.joueur, max(0, derniere_vue), revu, camera.mouvement)
        rebond.joueur = separer_suivi(player_tracks, player_assignment, rebond.joueur, echange, equipe)
        rebond.equipe = equipe
        rebond.offensif = None if rebond.tir.equipe is None else equipe == rebond.tir.equipe
    for f in range(derniere_vue + 1, fin + 1):
        trajectoire.pop(f, None)
        possession[f] = rebond.joueur if f >= rebond.frame else -1
    trajectoire.update(rebond.ballon_cache)


def moteur_ocr():
    try:
        return creer_ocr()
    except ImportError:
        attention("rapidocr ou onnxruntime n'est pas installé (pip install -r requirements-video.txt), "
                  "tableau de score non lu")
        return None


def profil_des_joueurs(lectures, effectifs):
    """Fonction (id du suivi, équipe) -> joueur de l'effectif portant le numéro lu, ou None."""
    def profil(i, equipe):
        if i not in lectures or not effectifs:
            return None
        return numero_du_joueur(lectures[i], effectifs.get(equipe))[1]
    return profil


def numeros_retenus(lectures, resultat, effectifs):
    """{id du suivi: NumeroLu}, chaque joueur étant comparé à l'effectif de son équipe."""
    numeros = {}
    for i, compteur in lectures.items():
        lu, _ = numero_du_joueur(compteur, (effectifs or {}).get(resultat.equipes.get(i)))
        if lu is not None:
            numeros[i] = lu
    return numeros


def decrire_rebond(resultat, noms_equipes, numeros=None):
    """« rebond offensif de Jordan Walsh #27 (Celtics) », ou « ... du suivi n° 1 (Celtics) » si non reconnu."""
    rebond = resultat.rebond
    genre = {True: "rebond offensif", False: "rebond défensif", None: "rebond"}[rebond.offensif]
    equipe = noms_equipes[rebond.equipe - 1] if rebond.equipe in (1, 2) else "équipe inconnue"
    reconnu = resultat.identites.get(rebond.joueur)
    if reconnu is not None:
        return f"{genre} de {reconnu.nom_complet} #{reconnu.numero} ({equipe})"
    lu = (numeros or {}).get(rebond.joueur)
    return f"{genre} du suivi n° {rebond.joueur}" + (f", maillot #{lu.numero}" if lu else "") + f" ({equipe})"


def nom_equipe(equipe, noms_equipes):
    return noms_equipes[equipe - 1] if equipe in (1, 2) else "équipe inconnue"


def relatif(chemin):
    """Chemin depuis la racine du projet, plus court à lire."""
    chemin = Path(chemin)
    return chemin.relative_to(config.RACINE_PROJET) if chemin.is_relative_to(config.RACINE_PROJET) else chemin


def lignes_joueurs(numeros, resultat, noms_equipes):
    """Lignes du tableau des joueurs dont le numéro est lu."""
    lignes = []
    for i, lu in sorted(numeros.items()):
        reconnu = resultat.identites.get(i)
        lignes.append([i, f"#{lu.numero}", reconnu.nom_complet if reconnu is not None else "(pas reconnu)",
                       nom_equipe(resultat.equipes.get(i), noms_equipes),
                       "rebondeur" if i == resultat.rebond.joueur else ""])
    return lignes


def contexte_du_rebond(lecteur, video_frames, prise, fps, noms_equipes, score, temps_restant):
    """(score, temps restant, source du score, source du temps, lecture) au moment de la prise du ballon.

    lecture : {libellé: valeur} de ce qui est lu sur le tableau de score, pour l'affichage.

    --score / --temps priment ; sinon on lit le tableau de score autour de la prise ; sinon
    valeurs par défaut de evaluer_rebond (égalité, hors fin de match).
    """
    source_score = "--score" if score is not None else "défaut (égalité)"
    source_temps = "--temps" if temps_restant is not None else "défaut (hors fin de match)"
    if lecteur is None:
        return score, temps_restant, source_score, source_temps, {}
    lu = lecteur.lire_autour(video_frames, prise, fps)
    if lu is None:
        return score, temps_restant, source_score, source_temps, {"Tableau de score": "non trouvé"}
    lecture, accord, nb_lues = lu
    minutes, secondes = divmod(lecture.chrono, 60)
    chrono = f"{int(minutes)}:{int(secondes):02d}" if minutes else f"{secondes:.1f} s"
    lu = {"Période et chrono": f"période {lecture.periode}, {chrono}"}
    if temps_restant is None:
        temps_restant, source_temps = lecture.temps_restant, "tableau"
    par_equipe = scores_par_equipe(lecture, noms_equipes)
    if par_equipe is None:
        lu["Score"] = "illisible"
    else:
        (points_1, points_2), methode = par_equipe
        lu["Score"] = f"{noms_equipes[0]} {points_1} - {noms_equipes[1]} {points_2}"
        lu["Lecture du score"] = (f"affiché {lecture.scores[0]} - {lecture.scores[1]}, {methode}, "
                                  f"{accord} images d'accord sur {nb_lues}")
        if score is None:
            score, source_score = (points_1, points_2), f"tableau ({methode})"
    return score, temps_restant, source_score, source_temps, lu


def valeurs_des_rebonds(rebonds, video_frames, player_tracks, court_keypoints, player_assignment, fps,
                        decalage_possession, noms_equipes, output_dir, lecteur_numeros, camera, poses, ball_positions, score=None, temps_restant=None,
                        fichier_effectif=None):
    """Valeur de chaque rebond (fonction du terrain virtuel) : terminal, CSV et vue de dessus."""
    taille, rebonds_moyens = moyennes_joueurs(config.FICHIER_JOUEURS_NBA)
    dossier_vues = Path(output_dir) / "rebound_frames"
    dossier_vues.mkdir(parents=True, exist_ok=True)
    for ancienne in dossier_vues.glob("vue_terrain_*.png"):
        ancienne.unlink()

    ocr = moteur_ocr() if rebonds and (score is None or temps_restant is None) else None
    lecteur = LecteurTableau(ocr) if ocr is not None else None
    effectifs = None
    if fichier_effectif is not None:
        effectifs = effectif_par_equipe(charger_effectif(fichier_effectif), noms_equipes)
        for k, nom in enumerate(noms_equipes, start=1):
            champ(f"Effectif {nom}", f"{len(effectifs[k])} joueurs avec numéro")
            if not effectifs[k]:
                attention("aucune équipe du fichier d'effectif ne correspond, vérifier --equipes")
    lignes, resultats = [], []
    for rang, rebond in enumerate(rebonds, start=1):
        prise = frame_prise(rebond, decalage_possession)
        score_r, temps_r, source_score, source_temps, tableau_lu = contexte_du_rebond(
            lecteur, video_frames, prise, fps, noms_equipes, score, temps_restant)
        lectures = lectures_autour(lecteur_numeros, video_frames, player_tracks, prise, fps)
        equipes_lues = {i: equipe_du_numero(c, effectifs) for i, c in lectures.items()} if effectifs else {}
        if equipes_lues.get(rebond.joueur):  # numéro propre à une équipe : plus sûr que la couleur du maillot
            rebond.equipe = equipes_lues[rebond.joueur]
            if rebond.tir.equipe is not None:
                rebond.offensif = rebond.equipe == rebond.tir.equipe
        # Équipe des autres joueurs : numéro lu s'il est propre à une équipe, sinon torse s'il contredit la couleur
        equipes_sures = equipes_a_corriger(video_frames, prise, rebond.joueur, player_tracks, player_assignment,
                                           poses, fps)
        equipes_sures.update({i: e for i, e in equipes_lues.items() if e})
        r = evaluer_rebond(rebond, player_tracks, court_keypoints, player_assignment, fps, decalage_possession,
                           taille, rebonds_moyens, score=score_r, temps_restant=temps_r, camera=camera,
                           profil=profil_des_joueurs(lectures, effectifs), equipes_lues=equipes_sures, poses=poses,
                           ball_positions=ball_positions)
        numeros = numeros_retenus(lectures, r, effectifs)
        resultats.append(r)
        # Avec un effectif, un numéro qui n'y est pas est sans doute mal lu : pas dans le titre
        section(f"Rebond {rang} sur {len(rebonds)} : "
                f"{decrire_rebond(r, noms_equipes, None if effectifs else numeros)}")
        champ("Valeur", f"{r.valeur:.3f}" if r.valeur is not None else "non calculée")
        if r.remarque:
            champ("Remarque", r.remarque)
        champ("Ballon pris", instant(prise, fps))
        champ("Possession confirmée", instant(rebond.frame, fps))
        champ("Suivi du rebondeur", f"n° {rebond.joueur} (numéro affiché sous le joueur dans la vidéo)")
        for libelle, valeur in tableau_lu.items():
            champ(libelle, valeur)
        ligne = {"Frame_Rebond": rebond.frame, "Frame_Prise": r.frame_prise, "Joueur_Suivi": rebond.joueur,
                 "Equipe": noms_equipes[rebond.equipe - 1] if rebond.equipe in (1, 2) else "",
                 "Joueurs_Places": len(r.positions), "Frames_Ancres": " ".join(map(str, r.ancres)),
                 "Score_Equipe_1": score_r[0] if score_r else "", "Score_Equipe_2": score_r[1] if score_r else "",
                 "Source_Score": source_score, "Source_Temps": source_temps,
                 "Numero_Rebondeur": numeros[rebond.joueur].numero if rebond.joueur in numeros else "",
                 "Numeros_Lus": " ".join(f"{i}:#{lu.numero}" for i, lu in sorted(numeros.items())),
                 "Joueurs_Reconnus": len(r.identites), "Remarque": r.remarque}
        if r.valeur is not None:
            s = r.situation
            champ("Distance au panier", f"{s.distance_panier:.1f} m")
            # Les contestataires ont les pieds entre 1 et 2 m, mais comptent comme au contact
            contestataires = [etiquette(r, i, numeros) for i in sorted(r.contestataires)]
            champ("Adversaires proches", f"{len(s.adversaires_1m) - len(contestataires)} à moins de 1 m, "
                                         f"{len(s.adversaires_2m) + len(contestataires)} entre 1 et 2 m")
            au_contact = [etiquette(r, int(a.id.removeprefix("suivi_")), numeros) for a in s.adversaires_1m]
            au_contact = [nom for nom in au_contact if nom not in contestataires]
            if au_contact:
                champ("Au contact (< 1 m)", ", ".join(au_contact))
            champ("Rebond contesté", f"main près du ballon : {', '.join(contestataires)} (compte comme à moins de 1 m)"
                  if contestataires else "aucune main d'un adversaire entre 1 et 2 m près du ballon")
            ligne["Contestataires"] = " ".join(contestataires)
            champ("Joueurs placés", len(r.positions))
            champ("Images de référence", f"{plages(r.ancres)} (repères du terrain fiables)")
            ligne.update(ligne_export(s, r.valeur))
            cv2.imwrite(str(dossier_vues / f"vue_terrain_{rebond.frame:04d}.png"), dessiner_vue_rebond(r, noms_equipes, numeros))
        lignes.append(ligne)
        if numeros:
            print("\n  Numéros de maillot lus autour du rebond :")
            tableau(["Suivi", "Maillot", "Joueur", "Équipe", ""], lignes_joueurs(numeros, r, noms_equipes))

    fichier_csv = Path(output_dir) / "valeurs_rebonds.csv"
    if lignes:
        pd.DataFrame(lignes).to_csv(fichier_csv, index=False)
    elif fichier_csv.exists():
        fichier_csv.unlink()
    return resultats


def main(input_video_path=config.VIDEO_PAR_DEFAUT, utiliser_cache=True, attribution="couleur", noms_equipes=None,
         score=None, temps_restant=None, fichier_effectif=None):
    dossier_stubs, dossier_sortie = dossiers_pour_video(input_video_path)
    # Sous-dossier : les caches des anciens modèles ne sont pas relus
    output_dir, stubs_dir = str(dossier_sortie), str(dossier_stubs / "basketball_analysis")
    output_video_path = os.path.join(output_dir, "output_video.avi")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(stubs_dir, exist_ok=True)

    titre(f"ANALYSE DE {Path(input_video_path).name}")
    video_frames = read_video(str(input_video_path))
    if len(video_frames) == 0:
        print(f"  ERREUR : la vidéo n'a pas été chargée ({input_video_path})")
        return
    fps = lire_fps(str(input_video_path))
    champ("Vidéo", f"{len(video_frames)} images à {fps:.2f} images/s ({len(video_frames) / fps:.1f} s)")
    manquants = [m for m in (config.MODELE_OBJETS, config.MODELE_TERRAIN, config.MODELE_NUMEROS, config.MODELE_POSE)
                 if not m.exists()]
    if manquants:
        print(f"  ERREUR : modèles absents ({', '.join(m.name for m in manquants)}). "
              "Lancez : python -m analyse_video.telecharger_modeles")
        return
    detecteur_objets = DetecteurObjets(str(config.MODELE_OBJETS), classes=("Player", "Ref", "Ball"))
    court_keypoint_detector = CourtKeypointDetector(model_path=str(config.MODELE_TERRAIN))
    basket_detector = BasketDetector(model_path=str(config.MODELE_PANIER))
    lecteur_numeros = LecteurNumeros(str(config.MODELE_NUMEROS), read_from_stub=utiliser_cache,
                                     stub_path=os.path.join(stubs_dir, "numeros_stubs.pkl"))
    poses = PoseJoueurs(str(config.MODELE_POSE), video_frames, read_from_stub=utiliser_cache,
                        stub_path=os.path.join(stubs_dir, "poses_stubs.pkl"))
    champ("Modèles", "chargés")

    section("Étape 1/3 : terrain et paniers")
    stub_terrain = os.path.join(stubs_dir, "court_key_points_stubs.pkl")
    origine = "relus depuis le cache" if utiliser_cache and os.path.exists(stub_terrain) else "calculés"
    court_keypoints = court_keypoint_detector.get_court_keypoints(
        video_frames,
        read_from_stub=utiliser_cache,
        stub_path=stub_terrain,
        conf_threshold=config.SEUIL_CONFIANCE_TERRAIN
    )
    basket_detections = basket_detector.detect_baskets(
        video_frames, read_from_stub=utiliser_cache, stub_path=os.path.join(stubs_dir, "paniers_stubs.pkl"))

    nb_reperes = sum(len(kp) for kp in court_keypoints)
    champ("Repères du terrain", f"{nb_reperes} ({nb_reperes / len(video_frames):.1f} par image), "
                                f"{origine} pour {len(court_keypoints)} images")
    champ("Panier", f"détecté sur {sum(bool(b) for b in basket_detections)} images sur {len(video_frames)}")

    section("Étape 2/3 : joueurs, arbitres et ballon")
    objets = detecteur_objets.detecter(
        video_frames, read_from_stub=utiliser_cache, stub_path=os.path.join(stubs_dir, "objets_stubs.pkl"))
    player_tracks = suivre([o["Player"] for o in objets])
    arbitres = suivre([o["Ref"] for o in objets], min_frames=5)
    camera = SuiviCamera(video_frames, player_tracks)
    ball_tracker = BallTracker()
    frames_ballon = range(0, len(video_frames), max(1, round(fps / IMAGES_PAR_S)))
    candidats = detecteur_objets.candidats(
        video_frames, frames_ballon, "Ball", CONFIANCE_MIN, TAILLES_IMAGE,
        read_from_stub=utiliser_cache, stub_path=os.path.join(stubs_dir, "ballon_stubs.pkl"))
    personnes = {f: np.concatenate([objets[f]["Player"], objets[f]["Ref"]])[:, :4].tolist() for f in frames_ballon}
    trajectoire = ball_tracker.trajectoire(candidats, personnes, frames_ballon, fps, camera.mouvement)
    for libelle, suivis in (("Joueurs", player_tracks), ("Arbitres", arbitres)):
        champ(libelle, f"{sum(map(len, suivis)) / len(suivis):.1f} par image en moyenne")
    champ("Ballon", f"suivi sur {len(trajectoire)} images sur {len(frames_ballon)} analysées")
    vues = vues_du_ballon(trajectoire, personnes, frames_ballon)

    def ballon_par_frame():
        return ball_tracker.interpolate_ball_positions(
            [{1: {"bbox": trajectoire[f]}} if f in trajectoire else {} for f in range(len(video_frames))])

    ball_tracks = ballon_par_frame()

    section("Étape 3/3 : analyse du jeu")
    if attribution == "modele":
        # Modèles entraînés sur le match Celtics - Bucks uniquement (donne aussi le nom des joueurs)
        team_assigner = TeamAssigner(str(config.MODELE_EQUIPES), str(config.MODELE_IDENTITE_JOUEURS),
                                     str(config.FICHIER_JOUEURS))
        stub_equipes = "player_assignment_stubs.pkl"
        noms_equipes = noms_equipes or ("Bucks", "Celtics")
    else:
        # Couleur des maillots : fonctionne pour n'importe quel match
        player_tracks = couper_suivis_echanges(video_frames, player_tracks, fps)
        team_assigner = EquipesParCouleur()
        stub_equipes = "team_color_stubs.pkl"
        noms_equipes = noms_equipes or ("Équipe claire", "Équipe foncée")
    player_assignment = team_assigner.get_player_teams_across_frames(
        video_frames,
        player_tracks,
        read_from_stub=utiliser_cache,
        stub_path=os.path.join(stubs_dir, stub_equipes)
    )
    player_identity_map = team_assigner.get_player_identity_map()
    couleurs_equipes = getattr(team_assigner, "couleurs_equipes", {})
    for numero, nom in enumerate(noms_equipes, start=1):
        couleur = couleurs_equipes.get(numero)
        champ(f"Équipe {numero}", nom + (f" (couleur BGR du maillot : {couleur})" if couleur else ""))
    if attribution == "couleur" and not team_assigner.attribution_fiable():
        attention(f"maillots de couleurs proches (écart {team_assigner.ecart_couleurs:.0f}), "
                  "attribution des équipes peu fiable")

    detecteur_possession = BallAcquisitionDetector(fps)
    ball_acquisition = detecteur_possession.detect_ball_possession(player_tracks, ball_tracks)
    # Un tir en cloche qui passe au-dessus d'un joueur n'est pas une possession
    ball_positions = positions_ballon(ball_tracks)
    ball_acquisition = retirer_possessions_en_vol(
        ball_acquisition, ball_positions, diametre_ballon(ball_tracks), fps,
        decalage=detecteur_possession.min_frames - 1, mouvement=camera.mouvement)

    # --- Tirs et rebonds ---------------------------------------------------
    paniers = paniers_par_frame(basket_detections, ball_positions)
    if all(p is None for p in paniers):
        attention("aucun panier détecté dans la vidéo, tirs et rebonds non détectables")

    detecteur = DetecteurTirs(fps, diametre_ballon(ball_tracks))
    tirs, rebonds = detecteur.detecter(
        ball_positions, ball_acquisition, paniers, player_assignment, vues=vues,
        porteur_cache=PorteurCache(trajectoire, candidats, personnes, frames_ballon, player_tracks, poses, fps))
    for rebond in rebonds:
        if rebond.ballon_cache:
            corriger_ballon_cache(rebond, video_frames, trajectoire, vues, player_tracks, player_assignment,
                                  ball_acquisition, poses, camera)
    if any(rebond.ballon_cache for rebond in rebonds):
        ball_tracks = ballon_par_frame()
        ball_positions = positions_ballon(ball_tracks)

    pass_and_interception_detector = PassAndInterceptionDetector()
    passes = pass_and_interception_detector.detect_passes(ball_acquisition, player_assignment)
    interceptions = pass_and_interception_detector.detect_interceptions(ball_acquisition, player_assignment)

    for tir in tirs:
        tireur = (f"suivi n° {tir.tireur} ({nom_equipe(tir.equipe, noms_equipes)})" if tir.tireur is not None
                  else "tireur inconnu")
        issue = {True: "réussi", False: "raté", None: "issue inconnue (vidéo coupée)"}[tir.reussi]
        champ("Tir", f"{issue}, {instant(tir.depart, fps)}, {tireur}")

    shot_dir = os.path.join(output_dir, "shot_frames")
    enregistrer_frames(video_frames, [tir.depart for tir in tirs], shot_dir, "shot_frame")
    rebound_dir = os.path.join(output_dir, "rebound_frames")
    enregistrer_frames(video_frames, [rebond.frame for rebond in rebonds], rebound_dir, "rebound_frame")

    # --- Valeur des rebonds (fonction du terrain virtuel) ---------------------
    # La possession n'est confirmée qu'après min_frames frames : la prise du ballon est avant.
    valeurs = valeurs_des_rebonds(rebonds, video_frames, player_tracks, court_keypoints, player_assignment, fps,
                                  detecteur_possession.min_frames - 1, noms_equipes, output_dir, lecteur_numeros, camera, poses, ball_positions,
                                  score=score, temps_restant=temps_restant, fichier_effectif=fichier_effectif)

    # Pour l'affichage : équipe du rebondeur à la frame du rebond
    rebounds = [False] * len(video_frames)
    for rebond in rebonds:
        if rebond.equipe in (1, 2):
            rebounds[rebond.frame] = rebond.equipe

    # --- Vidéo annotée -------------------------------------------------------
    output_video_frames = video_frames.copy()
    output_video_frames = CourtKeypointDrawer().draw(output_video_frames, court_keypoints)
    output_video_frames = PlayerTracksDrawer(
        team_1_color=couleurs_equipes.get(1, (255, 255, 255)),
        team_2_color=couleurs_equipes.get(2, (0, 230, 0)),
    ).draw(output_video_frames, player_tracks, player_assignment,
                                                    ball_acquisition, player_identity_map)
    output_video_frames = ArbitresDrawer().draw(output_video_frames, arbitres)
    output_video_frames = BallTracksDrawer().draw(output_video_frames, ball_tracks)
    # output_video_frames = TeamBallControlDrawer().draw(output_video_frames, player_assignment, ball_acquisition)
    output_video_frames = ReboundDrawer(noms_equipes).draw(output_video_frames, rebounds)
    output_video_frames = BasketDrawer().draw(output_video_frames, basket_detections)

    save_video(output_video_frames, output_video_path, fps=fps)

    titre("RÉSUMÉ")
    reussis, rates, inconnus = (sum(tir.reussi is issue for tir in tirs) for issue in (True, False, None))
    par_equipe = [sum(1 for r in rebonds if r.equipe == e) for e in (1, 2)]
    champ("Tirs", f"{len(tirs)} (réussis : {reussis}, ratés : {rates}{f', issue inconnue : {inconnus}' if inconnus else ''})")
    champ("Rebonds", f"{len(rebonds)} ({noms_equipes[0]} : {par_equipe[0]}, {noms_equipes[1]} : {par_equipe[1]})")
    champ("Passes", nombre_evenements(passes))
    champ("Interceptions", nombre_evenements(interceptions))
    for v in valeurs:
        print(f"\n  {instant(v.rebond.frame, fps).capitalize()} : {decrire_rebond(v, noms_equipes)}")
        print("  Valeur du rebond : " + (f"{v.valeur:.3f}" if v.valeur is not None else f"non calculée ({v.remarque})"))

    section("Fichiers enregistrés")
    champ("Vidéo annotée", relatif(output_video_path))
    champ("Images des tirs", relatif(shot_dir))
    champ("Images des rebonds", f"{relatif(rebound_dir)} (avec la vue de dessus)")
    if valeurs:
        champ("Valeurs des rebonds", relatif(Path(output_dir) / "valeurs_rebonds.csv"))
    print()


def parse_args():
    parser = argparse.ArgumentParser(prog="python -m analyse_video", description=__doc__.splitlines()[0])
    parser.add_argument("video", nargs="?", default=config.VIDEO_PAR_DEFAUT,
                        help=f"vidéo à analyser (défaut : {config.VIDEO_PAR_DEFAUT.relative_to(config.RACINE_PROJET)})")
    parser.add_argument("--attribution", choices=["couleur", "modele"], default="couleur",
                        help="équipes par couleur des maillots (tout match, défaut) ou par les modèles "
                             "team.pt / JoueurEquipe.pt (match Celtics - Bucks uniquement)")
    parser.add_argument("--equipes", nargs=2, metavar=("EQUIPE_1", "EQUIPE_2"),
                        help="noms des équipes : avec --attribution couleur, l'équipe 1 est celle "
                             "au maillot le plus clair")
    parser.add_argument("--score", nargs=2, type=int, metavar=("POINTS_1", "POINTS_2"),
                        help="score au moment de l'action, équipe 1 puis équipe 2 (défaut : lu sur le tableau "
                             "de score de la vidéo, sinon égalité) ; sert à la valeur du rebond (bonus de fin "
                             "de match serré)")
    parser.add_argument("--temps", type=int, metavar="SECONDES",
                        help="secondes restantes dans le match au moment de l'action (défaut : lu sur le "
                             "tableau de score, sinon hors fin de match)")
    parser.add_argument("--effectif", metavar="FICHIER_CSV",
                        help="effectif du match (Equipe,Numero,Nom,Prenom,Taille,AverageRebond) : les joueurs "
                             "dont le numéro de maillot est lu reçoivent leur taille et leur moyenne de rebonds "
                             "(sinon : moyennes NBA)")
    parser.add_argument("--sans-cache", action="store_true",
                        help="recalcule les détections au lieu de relire les stubs pickle")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.video, utiliser_cache=not args.sans_cache, attribution=args.attribution, noms_equipes=args.equipes,
         score=args.score, temps_restant=args.temps, fichier_effectif=args.effectif)
