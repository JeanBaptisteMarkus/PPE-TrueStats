"""Pipeline d'analyse vidéo : `python -m analyse_video [video.mp4] [--sans-cache]`.

Étapes :
1. détection des repères du terrain et des paniers ;
2. suivi des joueurs et du ballon ;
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
    BallTracksDrawer,
    BasketDrawer,
    CourtKeypointDrawer,
    PlayerTracksDrawer,
    ReboundDrawer,
    TeamBallControlDrawer,
)
from .affichage.vue_terrain import dessiner_vue_rebond
from .detection import BallTracker, BasketDetector, CourtKeypointDetector, PlayerTracker, TeamAssigner
from .equipes import EquipesParCouleur
from .geometrie import SuiviCamera, evaluer_rebond, frame_prise, moyennes_joueurs
from .evenements import BallAcquisitionDetector, DetecteurTirs, PassAndInterceptionDetector, paniers_par_frame
from .identification import charger_effectif, effectif_par_equipe, normaliser_numero, numeros_autour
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


def moteur_ocr():
    try:
        return creer_ocr()
    except ImportError:
        print("⚠️ rapidocr_onnxruntime n'est pas installé (pip install -r requirements-video.txt) : "
              "ni tableau de score ni numéros de maillot lus.")
        return None


def profil_des_joueurs(numeros, effectifs):
    """Fonction (id du suivi, équipe) -> joueur de l'effectif portant le numéro lu, ou None."""
    def profil(i, equipe):
        lu = numeros.get(i)
        if lu is None or not effectifs:
            return None
        return effectifs.get(equipe, {}).get(normaliser_numero(lu.numero))
    return profil


def decrire_numeros(numeros, resultat, noms_equipes):
    """« 7 -> #9 Derrick White (Celtics), 1 -> #9 (pas dans l'effectif des Bucks) »."""
    morceaux = []
    for i, lu in sorted(numeros.items()):
        equipe = resultat.equipes.get(i)
        nom_equipe = noms_equipes[equipe - 1] if equipe in (1, 2) else "équipe inconnue"
        reconnu = resultat.identites.get(i)
        if reconnu is not None:
            morceaux.append(f"{i} -> #{lu.numero} {reconnu.nom_complet} ({nom_equipe})")
        else:
            morceaux.append(f"{i} -> #{lu.numero} ({nom_equipe}, pas reconnu)")
    return ", ".join(morceaux)


def contexte_du_rebond(lecteur, video_frames, prise, fps, noms_equipes, score, temps_restant):
    """(score, temps restant, source du score, source du temps) au moment de la prise du ballon.

    --score / --temps priment ; sinon on lit le tableau de score autour de la prise ; sinon
    valeurs par défaut de evaluer_rebond (égalité, hors fin de match).
    """
    source_score = "--score" if score is not None else "défaut (égalité)"
    source_temps = "--temps" if temps_restant is not None else "défaut (hors fin de match)"
    if lecteur is None:
        return score, temps_restant, source_score, source_temps
    lu = lecteur.lire_autour(video_frames, prise, fps)
    if lu is None:
        print(f"  📺 Tableau de score non trouvé autour de la frame {prise}")
        return score, temps_restant, source_score, source_temps
    lecture, accord, nb_lues = lu
    minutes, secondes = divmod(lecture.chrono, 60)
    chrono = f"{int(minutes)}:{int(secondes):02d}" if minutes else f"{secondes:.1f} s"
    texte = f"période {lecture.periode}, {chrono}"
    if temps_restant is None:
        temps_restant, source_temps = lecture.temps_restant, "tableau"
    par_equipe = scores_par_equipe(lecture, noms_equipes)
    if par_equipe is None:
        texte += ", scores illisibles"
    else:
        (points_1, points_2), methode = par_equipe
        texte += (f", affiché {lecture.scores[0]} - {lecture.scores[1]} -> {noms_equipes[0]} {points_1}, "
                  f"{noms_equipes[1]} {points_2} ({methode}, {accord}/{nb_lues} frames)")
        if score is None:
            score, source_score = (points_1, points_2), f"tableau ({methode})"
    print(f"  📺 Tableau autour de la frame {prise} : {texte}")
    return score, temps_restant, source_score, source_temps


def valeurs_des_rebonds(rebonds, video_frames, player_tracks, court_keypoints, player_assignment, fps,
                        decalage_possession, noms_equipes, output_dir, score=None, temps_restant=None,
                        fichier_effectif=None):
    """Valeur de chaque rebond (fonction du terrain virtuel) : terminal, CSV et vue de dessus."""
    taille, rebonds_moyens = moyennes_joueurs(config.FICHIER_JOUEURS_NBA)
    dossier_vues = Path(output_dir) / "rebound_frames"
    dossier_vues.mkdir(parents=True, exist_ok=True)
    for ancienne in dossier_vues.glob("vue_terrain_*.png"):
        ancienne.unlink()

    camera = SuiviCamera(video_frames, player_tracks)
    ocr = moteur_ocr() if rebonds else None
    lecteur = LecteurTableau(ocr) if ocr is not None and (score is None or temps_restant is None) else None
    effectifs = None
    if fichier_effectif is not None:
        effectifs = effectif_par_equipe(charger_effectif(fichier_effectif), noms_equipes)
        for k, nom in enumerate(noms_equipes, start=1):
            print(f"  Effectif {nom} : {len(effectifs[k])} joueurs avec numéro"
                  + ("" if effectifs[k] else " (aucune équipe du fichier ne correspond : vérifier --equipes)"))
    lignes, resultats = [], []
    for rebond in rebonds:
        prise = frame_prise(rebond, decalage_possession)
        score_r, temps_r, source_score, source_temps = contexte_du_rebond(
            lecteur, video_frames, prise, fps, noms_equipes, score, temps_restant)
        numeros = numeros_autour(ocr, video_frames, player_tracks, prise, fps) if ocr is not None else {}
        r = evaluer_rebond(rebond, player_tracks, court_keypoints, player_assignment, fps, decalage_possession,
                           taille, rebonds_moyens, score=score_r, temps_restant=temps_r, camera=camera,
                           profil=profil_des_joueurs(numeros, effectifs))
        resultats.append(r)
        if numeros:
            print(f"  👕 Numéros lus autour de la frame {prise} : {decrire_numeros(numeros, r, noms_equipes)}")
        ligne = {"Frame_Rebond": rebond.frame, "Frame_Prise": r.frame_prise, "Joueur_Suivi": rebond.joueur,
                 "Equipe": noms_equipes[rebond.equipe - 1] if rebond.equipe in (1, 2) else "",
                 "Joueurs_Places": len(r.positions), "Frames_Ancres": " ".join(map(str, r.ancres)),
                 "Score_Equipe_1": score_r[0] if score_r else "", "Score_Equipe_2": score_r[1] if score_r else "",
                 "Source_Score": source_score, "Source_Temps": source_temps,
                 "Numero_Rebondeur": numeros[rebond.joueur].numero if rebond.joueur in numeros else "",
                 "Numeros_Lus": " ".join(f"{i}:#{lu.numero}" for i, lu in sorted(numeros.items())),
                 "Joueurs_Reconnus": len(r.identites), "Remarque": r.remarque}
        if r.valeur is None:
            print(f"  ⚠️ Rebond frame {rebond.frame} : valeur non calculée ({r.remarque})")
        else:
            s = r.situation
            print(f"  💯 Rebond frame {rebond.frame} : valeur {r.valeur:.3f} — {len(s.adversaires_1m)} adversaire(s) "
                  f"à moins de 1 m, {len(s.adversaires_2m)} entre 1 et 2 m, {s.distance_panier:.1f} m du panier, "
                  f"{len(r.positions)} joueurs placés (ancres : frames {', '.join(map(str, r.ancres))})"
                  + (f" ({r.remarque})" if r.remarque else ""))
            ligne.update(ligne_export(s, r.valeur))
            cv2.imwrite(str(dossier_vues / f"vue_terrain_{rebond.frame:04d}.png"), dessiner_vue_rebond(r, noms_equipes, numeros))
        lignes.append(ligne)

    fichier_csv = Path(output_dir) / "valeurs_rebonds.csv"
    if lignes:
        pd.DataFrame(lignes).to_csv(fichier_csv, index=False)
        print(f"Valeurs des rebonds enregistrées dans : {fichier_csv}")
    elif fichier_csv.exists():
        fichier_csv.unlink()
    return resultats


def main(input_video_path=config.VIDEO_PAR_DEFAUT, utiliser_cache=True, attribution="couleur", noms_equipes=None,
         score=None, temps_restant=None, fichier_effectif=None):
    dossier_stubs, dossier_sortie = dossiers_pour_video(input_video_path)
    output_dir, stubs_dir = str(dossier_sortie), str(dossier_stubs)
    output_video_path = os.path.join(output_dir, "output_video.avi")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(stubs_dir, exist_ok=True)

    print("Lecture de la vidéo...")
    video_frames = read_video(str(input_video_path))
    if len(video_frames) == 0:
        print(f"Erreur : la vidéo n'a pas été chargée ({input_video_path}).")
        return
    fps = lire_fps(str(input_video_path))
    print(f"{len(video_frames)} frames à {fps:.2f} images/s")

    print("\nChargement des modèles...")
    player_tracker = PlayerTracker(model_path=str(config.MODELE_JOUEURS))
    ball_tracker = BallTracker(model_path=str(config.MODELE_BALLON))
    court_keypoint_detector = CourtKeypointDetector(model_path=str(config.MODELE_TERRAIN))
    basket_detector = BasketDetector(model_path=str(config.MODELE_PANIER))
    print("✓ Modèles chargés")

    print("\n🔍 ÉTAPE 1/3 - DÉTECTION DES KEYPOINTS DU TERRAIN")
    stub_path = os.path.join(stubs_dir, "court_key_points_stubs.pkl")
    if os.path.exists(stub_path):
        os.remove(stub_path)
    court_keypoints = court_keypoint_detector.get_court_keypoints(
        video_frames,
        read_from_stub=False,
        stub_path=stub_path,
        conf_threshold=config.SEUIL_CONFIANCE_TERRAIN
    )

    print("\n🏀 DÉTECTION DES PANIERS")
    basket_detections = basket_detector.detect_baskets(video_frames)

    print("\n👥 ÉTAPE 2/3 - DÉTECTION DES JOUEURS ET DE LA BALLE")
    player_tracks = player_tracker.get_objects_tracks(
        video_frames,
        read_from_stub=utiliser_cache,
        stub_path=os.path.join(stubs_dir, "player_track_stubs.pkl")
    )
    ball_tracks = ball_tracker.get_objects_tracks(
        video_frames,
        read_from_stub=utiliser_cache,
        stub_path=os.path.join(stubs_dir, "ball_track_stubs.pkl")
    )
    ball_tracks = ball_tracker.remove_wrong_detections(ball_tracks)
    ball_tracks = ball_tracker.interpolate_ball_positions(ball_tracks)

    print("\n📊 ÉTAPE 3/3 - ANALYSE DU JEU")
    if attribution == "modele":
        # Modèles entraînés sur le match Celtics - Bucks uniquement (donne aussi le nom des joueurs)
        team_assigner = TeamAssigner(str(config.MODELE_EQUIPES), str(config.MODELE_IDENTITE_JOUEURS),
                                     str(config.FICHIER_JOUEURS))
        stub_equipes = "player_assignment_stubs.pkl"
        noms_equipes = noms_equipes or ("Bucks", "Celtics")
    else:
        # Couleur des maillots : fonctionne pour n'importe quel match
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
        print(f"  Équipe {numero} = {nom}" + (f" (couleur BGR du maillot {couleur})" if couleur else ""))
    if attribution == "couleur" and not team_assigner.attribution_fiable():
        print(f"⚠️ Maillots de couleurs proches (écart {team_assigner.ecart_couleurs:.0f}) : "
              "attribution des équipes peu fiable.")

    detecteur_possession = BallAcquisitionDetector()
    ball_acquisition = detecteur_possession.detect_ball_possession(player_tracks, ball_tracks)
    pass_and_interception_detector = PassAndInterceptionDetector()
    passes = pass_and_interception_detector.detect_passes(ball_acquisition, player_assignment)
    interceptions = pass_and_interception_detector.detect_interceptions(ball_acquisition, player_assignment)

    # --- Tirs et rebonds ---------------------------------------------------
    ball_positions = positions_ballon(ball_tracks)
    paniers = paniers_par_frame(basket_detections, ball_positions)
    if all(p is None for p in paniers):
        print("⚠️ Aucun panier détecté dans la vidéo : tirs et rebonds non détectables.")

    detecteur = DetecteurTirs(fps, diametre_ballon(ball_tracks))
    tirs, rebonds = detecteur.detecter(ball_positions, ball_acquisition, paniers, player_assignment)

    def nom(equipe):
        return noms_equipes[equipe - 1] if equipe in (1, 2) else "équipe inconnue"

    for tir in tirs:
        tireur = f"joueur {tir.tireur} ({nom(tir.equipe)})" if tir.tireur is not None else "tireur inconnu"
        print(f"  🎯 Tir frame {tir.depart} par {tireur} : {'réussi' if tir.reussi else 'raté'}")
    for rebond in rebonds:
        genre = {True: "offensif", False: "défensif", None: "type inconnu"}[rebond.offensif]
        print(f"  🏀 Rebond frame {rebond.frame} : joueur {rebond.joueur} ({nom(rebond.equipe)}), {genre}")

    shot_dir = os.path.join(output_dir, "shot_frames")
    enregistrer_frames(video_frames, [tir.depart for tir in tirs], shot_dir, "shot_frame")
    print(f"Frames de tir enregistrées dans : {shot_dir}")

    rebound_frames = [rebond.frame for rebond in rebonds]
    rebound_dir = os.path.join(output_dir, "rebound_frames")
    enregistrer_frames(video_frames, rebound_frames, rebound_dir, "rebound_frame")
    print(f"Frames de rebond enregistrées dans : {rebound_dir}")

    reussis = sum(tir.reussi for tir in tirs)
    print(f"📊 Tirs : {len(tirs)} (réussis : {reussis}, ratés : {len(tirs) - reussis})")
    if rebonds:
        par_equipe = [sum(1 for r in rebonds if r.equipe == e) for e in (1, 2)]
        print(f"📊 Rebonds : {noms_equipes[0]}: {par_equipe[0]}, {noms_equipes[1]}: {par_equipe[1]}")

    # --- Valeur des rebonds (fonction du terrain virtuel) ---------------------
    # La possession n'est confirmée qu'après min_frames frames : la prise du ballon est avant.
    valeurs = valeurs_des_rebonds(rebonds, video_frames, player_tracks, court_keypoints, player_assignment, fps,
                                  detecteur_possession.min_frames - 1, noms_equipes, output_dir,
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
    output_video_frames = BallTracksDrawer().draw(output_video_frames, ball_tracks)
    # output_video_frames = TeamBallControlDrawer().draw(output_video_frames, player_assignment, ball_acquisition)
    output_video_frames = ReboundDrawer(noms_equipes).draw(output_video_frames, rebounds)
    output_video_frames = BasketDrawer().draw(output_video_frames, basket_detections)

    save_video(output_video_frames, output_video_path, fps=fps)

    print("\n✅ TRAITEMENT TERMINÉ AVEC SUCCÈS")
    print(f"📹 Vidéo: {output_video_path}")
    print(f"🎯 Keypoints détectés: {sum(len(kp) for kp in court_keypoints)}")
    print(f"🔄 Passes: {nombre_evenements(passes)}")
    print(f"🛑 Interceptions: {nombre_evenements(interceptions)}")
    print(f"🏀 Frames de rebond détectées : {rebound_frames}")
    for v in valeurs:
        valeur = f"{v.valeur:.3f}" if v.valeur is not None else f"non calculée ({v.remarque})"
        print(f"💯 Valeur du rebond frame {v.rebond.frame} : {valeur}")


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
