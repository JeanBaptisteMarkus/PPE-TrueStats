"""Identification des joueurs : numéros de maillot (faux OCR) et effectif du match."""
from collections import Counter

import numpy as np
import pytest

from analyse_video.identification import (
    NumeroLu,
    charger_effectif,
    effectif_par_equipe,
    identifier,
    normaliser_numero,
    numeros_des_joueurs,
)
from analyse_video.identification.numeros import lire_numero, recouvrement, vote


class FauxOCR:
    """Rend les textes de `lectures` (texte, part de la hauteur de la zone, confiance) pour chaque appel.

    La valeur des pixels de la zone donne l'id du joueur (voir frame_avec).
    """
    def __init__(self, lectures):
        self.lectures = lectures

    def __call__(self, image, use_cls=True):
        assert use_cls is False
        h = image.shape[0]
        resultat = []
        for texte, part, confiance in self.lectures.get(int(image[0, 0, 0]), []):
            resultat.append([[[0, 0], [10, 0], [10, part * h], [0, part * h]], texte, confiance])
        return resultat, None


def frame_avec(boites):
    """Image 720p où la boîte de chaque joueur est remplie de la valeur de son id."""
    frame = np.zeros((720, 1280, 3), np.uint8)
    for i, (x1, y1, x2, y2) in boites.items():
        frame[y1:y2, x1:x2] = i
    return frame


def test_lire_numero_ne_garde_que_les_gros_numeros():
    ocr = FauxOCR({7: [("9", 0.5, 0.95), ("WHITE", 0.15, 0.99), ("2", 0.1, 0.99), ("35", 0.5, 0.5)]})
    frame = frame_avec({7: (100, 100, 160, 300)})
    # « 2 » trop petit (logo, nom), « 35 » trop peu sûr, « WHITE » n'est pas un numéro
    assert lire_numero(ocr, frame, (100, 100, 160, 300)) == ["9"]
    assert lire_numero(ocr, frame, (100, 100, 160, 150)) == []  # joueur trop petit pour être lu


def test_vote():
    assert vote(Counter({"35": 4, "34": 1})) == NumeroLu("35", 4, 5)
    assert vote(Counter({"9": 1})) is None             # une seule lecture : pas assez sûr
    assert vote(Counter({"34": 2, "35": 2})) is None   # pas de majorité nette
    assert vote(Counter()) is None


def test_recouvrement():
    assert recouvrement((0, 0, 10, 10), [(5, 0, 20, 10)]) == pytest.approx(0.5)
    assert recouvrement((0, 0, 10, 10), [(20, 20, 30, 30)]) == 0.0


def test_numeros_des_joueurs_ignore_les_frames_ou_le_joueur_est_cache():
    boites = {7: (100, 100, 160, 300), 9: (400, 100, 460, 300), 4: (430, 120, 490, 320)}
    tracks = [{i: {"bbox": b} for i, b in boites.items()}] * 3
    frames = [frame_avec(boites)] * 3
    ocr = FauxOCR({7: [("9", 0.5, 0.95)], 9: [("35", 0.5, 0.95)], 4: [("28", 0.5, 0.95)]})
    numeros = numeros_des_joueurs(ocr, frames, tracks, range(3))
    # 9 et 4 se recouvrent : leurs lectures sont ignorées
    assert numeros == {7: NumeroLu("9", 3, 3)}


def test_effectif_et_identification(tmp_path):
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

    numeros = {1: NumeroLu("9", 3, 3), 7: NumeroLu("9", 5, 6), 13: NumeroLu("13", 2, 2)}
    identites = identifier(numeros, {1: 1, 7: 2, 13: 1}, effectifs)
    # même numéro dans les deux équipes : c'est l'équipe du joueur qui tranche ; #13 absent de l'effectif
    assert identites[1].nom == "Portis" and identites[7].nom == "White" and 13 not in identites


def test_normaliser_numero_et_colonnes_manquantes(tmp_path):
    assert normaliser_numero("09") == "9" and normaliser_numero("00") == "00" and normaliser_numero(0) == "0"
    fichier = tmp_path / "mauvais.csv"
    fichier.write_text("Equipe,Nom\nBOS,White\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Numero"):
        charger_effectif(fichier)
