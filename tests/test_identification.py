"""Identification des joueurs : numéros de maillot (lecteurs factices) et effectif du match."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cv2")

from analyse_video.affichage.vue_terrain import sans_accents  # noqa: E402
from analyse_video.identification import (  # noqa: E402
    LecteurNumeros,
    NumeroLu,
    equipe_du_numero,
    charger_effectif,
    effectif_par_equipe,
    lectures_autour,
    normaliser_numero,
    numero_du_joueur,
)
from analyse_video.identification.creer_effectif import lignes_effectif, taille_cm  # noqa: E402
from analyse_video.identification.numeros import (  # noqa: E402
    filtrer_par_effectif,
    lectures_par_joueur,
    porteur,
    vote,
    zone_numero,
)

JOUEURS = {7: (100, 100, 160, 300), 9: (400, 100, 460, 300), 4: (430, 100, 490, 300)}


def test_porteur_du_numero():
    assert porteur((120, 150, 140, 170), JOUEURS) == 7
    assert porteur((120, 260, 140, 280), JOUEURS) is None   # au niveau des jambes
    assert porteur((435, 150, 455, 170), JOUEURS) is None   # joueurs superposés : 9 ou 4 ?
    assert porteur((800, 150, 820, 170), JOUEURS) is None   # hors des joueurs (public, publicité)


def test_lectures_par_joueur_ignore_les_lectures_peu_sures():
    tracks = [{i: {"bbox": b} for i, b in JOUEURS.items()}] * 2
    dos = (120, 150, 140, 170)
    numeros = {0: [(dos, "9", 0.95), (dos, "28", 0.5)], 1: [(dos, "9", 0.99)]}
    assert lectures_par_joueur(numeros, tracks) == {7: Counter({"9": 2})}


def test_zone_numero_reste_dans_l_image():
    image = np.zeros((100, 100, 3), np.uint8)
    assert zone_numero(image, (0, 0, 20, 10)).shape == (11, 22, 3)
    assert zone_numero(image, (90, 90, 100, 100)).shape == (11, 11, 3)


def test_vote():
    assert vote(Counter({"35": 4, "34": 1})) == NumeroLu("35", 4, 5)
    assert vote(Counter({"9": 1})) is None             # une seule lecture : pas assez sûr
    assert vote(Counter({"34": 2, "35": 2})) is None   # pas de majorité nette
    assert vote(Counter()) is None


def test_filtre_par_effectif():
    effectif = {"8", "27", "28", "13", "30"}
    # « 22 » impossible ; « 3 » contenu dans 13 et 30 : ambigu ; « 7 » vient forcément du 27
    lectures = Counter({"22": 3, "27": 2, "7": 2, "3": 1, "8": 1})
    assert filtrer_par_effectif(lectures, effectif) == Counter({"27": 4, "8": 1})


def test_numero_du_joueur_avec_et_sans_effectif():
    effectif = {"27": "Walsh", "9": "White"}
    assert numero_du_joueur(Counter({"22": 3, "27": 2}), effectif) == (NumeroLu("27", 2, 2), "Walsh")
    assert numero_du_joueur(Counter({"13": 3}), effectif) == (NumeroLu("13", 3, 3), None)  # lu, mais inconnu
    assert numero_du_joueur(Counter({"9": 3})) == (NumeroLu("9", 3, 3), None)


def test_lectures_mises_en_cache(tmp_path):
    chemin = str(tmp_path / "numeros.pkl")
    tracks = [{7: {"bbox": JOUEURS[7]}}] * 10
    appels = []

    class Factice(LecteurNumeros):
        def lire_image(self, image):
            appels.append(1)
            return [((120, 150, 140, 170), "9", 0.95)]

    attendu = {7: Counter({"9": 3})}
    frames = [None] * 10
    assert lectures_autour(Factice("m.pt", chemin), frames, tracks, 3, fps=2, fenetre_s=1.5) == attendu
    assert len(appels) == 3  # frames 0, 3 et 6
    assert lectures_autour(Factice("m.pt", chemin, True), frames, tracks, 3, fps=2, fenetre_s=1.5) == attendu
    assert len(appels) == 3  # relues dans le cache


def test_effectif_par_equipe(tmp_path):
    fichier = tmp_path / "effectif.csv"
    fichier.write_text("Equipe,Numero,Nom,Prenom,Taille,AverageRebond\n"
                       "BOS,9,White,Derrick,193,4.4\n"
                       "BOS,,Garza,Luka,208,\n"           # numéro inconnu : ignoré
                       "MIL,34,Antetokounmpo,Giannis,211,\n"
                       "MIL,09,Portis,Bobby,208,7.8\n"
                       "MIL,00,Sims,Jericho,208,\n", encoding="utf-8")
    joueurs = charger_effectif(fichier)
    assert len(joueurs) == 4
    effectifs = effectif_par_equipe(joueurs, ("Bucks", "Celtics"))  # équipe 1 = Bucks (maillot clair)
    assert sorted(effectifs[1]) == ["00", "34", "9"] and sorted(effectifs[2]) == ["9"]
    assert effectifs[1]["34"].taille == 211 and effectifs[1]["34"].rebonds is None
    # même numéro dans les deux équipes : c'est l'équipe du joueur qui tranche
    assert numero_du_joueur(Counter({"9": 3}), effectifs[1])[1].nom == "Portis"
    assert numero_du_joueur(Counter({"9": 3}), effectifs[2])[1].nom == "White"


def test_normaliser_numero_et_colonnes_manquantes(tmp_path):
    assert normaliser_numero("09") == "9" and normaliser_numero("00") == "00" and normaliser_numero(0) == "0"
    fichier = tmp_path / "mauvais.csv"
    fichier.write_text("Equipe,Nom\nBOS,White\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Numero"):
        charger_effectif(fichier)


def test_lignes_effectif_depuis_nba_com():
    assert taille_cm("6-11") == 211 and taille_cm("7-0") == 213
    effectif = pd.DataFrame({"PLAYER": ["Ron Harper Jr.", "Jericho Sims"], "NUM": ["13", "00"],
                             "HEIGHT": ["6-5", "6-10"], "PLAYER_ID": [1, 2]})
    stats = pd.DataFrame({"PLAYER_ID": [1], "REB": [1.7]})
    assert lignes_effectif("BOS", effectif, stats) == [
        ("BOS", "13", "Harper Jr.", "Ron", 196, 1.7), ("BOS", "00", "Sims", "Jericho", 208, None)]


def test_noms_sans_accents_pour_opencv():
    assert sans_accents("González") == "Gonzalez" and sans_accents("Vučević") == "Vucevic"


def test_rebondeur_nomme_dans_le_terminal():
    pytest.importorskip("ultralytics")
    from analyse_video.__main__ import decrire_rebond
    from analyse_video.evenements import Rebond
    from analyse_video.geometrie import ValeurRebond
    from analyse_video.identification import JoueurEffectif
    r = ValeurRebond(Rebond(frame=215, joueur=1, equipe=2, offensif=True, tir=None), frame_prise=203)
    equipes = ("Bucks", "Celtics")
    assert decrire_rebond(r, equipes) == "rebond offensif du suivi n° 1 (Celtics)"
    assert decrire_rebond(r, equipes, {1: NumeroLu("27", 3, 3)}) == "rebond offensif du suivi n° 1, maillot #27 (Celtics)"
    r.identites[1] = JoueurEffectif("BOS", "27", "Walsh", "Jordan")
    assert decrire_rebond(r, equipes) == "rebond offensif de Jordan Walsh #27 (Celtics)"


def test_equipe_du_numero():
    effectifs = {1: {"21": "Dieng", "9": "Portis", "30": "Ryan", "5": "Trent"}, 2: {"28": "González", "9": "White", "30": "Hauser", "55": "S"}}
    assert equipe_du_numero(Counter({"21": 12, "3": 3}), effectifs) == 1
    assert equipe_du_numero(Counter({"28": 9, "21": 2}), effectifs) == 2
    assert equipe_du_numero(Counter({"30": 40}), effectifs) is None   # porté dans les deux équipes
    assert equipe_du_numero(Counter({"5": 9}), effectifs) is None     # peut être un 55 vu de côté
    assert equipe_du_numero(Counter({"21": 1}), effectifs) is None    # pas assez de lectures
    assert equipe_du_numero(Counter({"21": 12}), {1: effectifs[1], 2: {}}) is None
