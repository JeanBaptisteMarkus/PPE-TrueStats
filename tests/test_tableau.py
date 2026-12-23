"""Lecture du tableau de score : interprétation du texte (sans OCR) et lecteur avec un faux OCR."""
import numpy as np
import pytest

from analyse_video.tableau import LecteurTableau, LectureTableau, code_equipe, lire_jetons, scores_par_equipe
from analyse_video.tableau.texte import Jeton, combiner


def jetons(*elements):
    """(texte, x1, x2, hauteur) sur une ligne centrée en y = 675."""
    return [Jeton(t, x1, 675 - h / 2, x2, 675 + h / 2) for t, x1, x2, h in elements]


# Mises en page relevées sur nos vidéos (positions et hauteurs en pixels)
NBA = jetons(("40-20", 35, 79, 17), ("90", 177, 230, 33), ("26-33", 252, 297, 21), ("69", 398, 449, 31),
             ("4TH7:56", 464, 580, 27), (":06", 595, 634, 22), ("15", 751, 785, 24),
             ("OFFENSIVEREBOUNDS", 851, 1081, 23), ("7", 1153, 1163, 14))
ESPN = jetons(("QRSA 95", 580, 849, 49), ("MIA", 970, 1041, 35), ("92", 1062, 1131, 41),
              ("4TH", 1159, 1210, 29), ("12.2", 1255, 1328, 39), ("HONUS", 1068, 1125, 18))
ALTITUDE = jetons(("4th", 348, 412, 32), (":05.6", 403, 516, 31), ("0DET115DEN114", 527, 1002, 42))


def test_tableau_nba_avec_statistique_a_cote():
    lecture = lire_jetons(NBA)
    assert lecture.scores == (90, 69)
    assert (lecture.periode, lecture.chrono, lecture.temps_restant) == (4, 476, 476)


def test_tableau_espn_label_colle_au_logo():
    lecture = lire_jetons(ESPN)
    assert lecture.scores == (95, 92)
    assert lecture.chrono == pytest.approx(12.2)
    assert lecture.temps_restant == 12
    assert [code_equipe(label) for label in lecture.labels] == ["SAS", "MIA"]


def test_tableau_lu_d_un_bloc_avec_logo_lu_comme_un_zero():
    lecture = lire_jetons(ALTITUDE)
    assert lecture.scores == (115, 114)
    assert lecture.labels == ("DET", "DEN")
    assert lecture.chrono == pytest.approx(5.6)


def test_statistique_aussi_grosse_que_les_scores_de_l_autre_cote():
    lecture = lire_jetons(jetons(("90", 177, 230, 33), ("69", 398, 449, 33), ("4TH", 464, 507, 27),
                                 ("7:56", 510, 580, 27), ("15", 751, 785, 32), ("REBOUNDS", 851, 1081, 23)))
    assert lecture.scores == (90, 69)


def test_scores_empiles_sur_deux_lignes():
    mots = [Jeton("BOS", 20, 600, 80, 630), Jeton("90", 90, 600, 140, 630),
            Jeton("MIL", 20, 640, 80, 670), Jeton("69", 90, 640, 140, 670),
            Jeton("Q4", 160, 620, 200, 650), Jeton("7:56", 210, 620, 280, 650)]
    lecture = lire_jetons(mots)
    assert lecture.scores == (90, 69)
    assert lecture.labels == ("BOS", "MIL")


def test_score_illisible_le_temps_reste_lu():
    lecture = lire_jetons(jetons(("40-20", 35, 79, 17), ("4", 192, 214, 23), ("26-33", 252, 297, 21),
                                 ("1ST9:11:24", 467, 634, 27)))
    assert lecture.scores is None
    assert (lecture.periode, lecture.chrono, lecture.temps_restant) == (1, 551, 551 + 3 * 720)


def test_prolongation_et_pas_de_tableau():
    prolongation = lire_jetons(jetons(("100", 100, 160, 30), ("98", 200, 250, 30), ("OT", 300, 330, 25),
                                      ("2:00", 340, 400, 25)))
    assert (prolongation.periode, prolongation.temps_restant, prolongation.scores) == (5, 120, (100, 98))
    assert lire_jetons(jetons(("100", 100, 160, 30), ("98", 200, 250, 30), ("2OT1:05", 300, 400, 25))).periode == 6
    assert lire_jetons(jetons(("SCOTT", 100, 200, 30), ("5:00", 210, 270, 30))) is None
    assert lire_jetons(jetons(("90", 177, 230, 33), ("69", 398, 449, 31))) is None


def test_scores_par_equipe():
    lecture = LectureTableau(4, 30.0, (0, 0), scores=(95, 92), labels=("SA", "MIA"))
    assert scores_par_equipe(lecture, ("Heat", "Spurs")) == ((92, 95), "noms")
    assert scores_par_equipe(lecture, ("San Antonio", "Miami")) == ((95, 92), "noms")
    # Un seul label lisible suffit
    lecture.labels = (None, "MIA")
    assert scores_par_equipe(lecture, ("Spurs", "Heat")) == ((95, 92), "noms")
    # Sans nom reconnu : l'équipe affichée en second (qui reçoit) est l'équipe 1 (maillot clair)
    assert scores_par_equipe(lecture, ("Équipe claire", "Équipe foncée")) == ((92, 95), "convention")
    assert scores_par_equipe(lecture, None) == ((92, 95), "convention")
    lecture.scores = None
    assert scores_par_equipe(lecture, ("Heat", "Spurs")) is None


def test_combiner_vote_et_ignore_les_scores_manquants():
    lectures = [LectureTableau(4, c, (0, 0), scores=s) for c, s in
                ((476, (90, 69)), (475, (6, 69)), (475, None), (474, (90, 69)), (474, (90, 69)))]
    lecture, accord = combiner(lectures)
    assert (lecture.scores, accord, lecture.chrono) == ((90, 69), 3, 475)
    assert combiner([]) is None
    assert combiner([LectureTableau(1, 600, (0, 0))])[1] == 0


class FauxOCR:
    """Rend les jetons d'une scène 1280x720 vus dans l'image reçue (image entière ou bande, agrandie ou non).

    La valeur des pixels donne le numéro de la frame ; `scenes(frame)` donne ses jetons.
    """
    def __init__(self, scenes):
        self.scenes, self.lecteur, self.appels_image_entiere = scenes, None, 0

    def __call__(self, image, use_cls=True, **options):
        assert use_cls is False
        echelle = image.shape[1] / 1280
        hauteur = image.shape[0] / echelle
        dy = 0 if round(hauteur) == 720 else self.lecteur.bande[0]
        self.appels_image_entiere += dy == 0
        resultat = []
        for texte, x1, y1, x2, y2 in self.scenes(int(image[0, 0, 0])):
            if y1 >= dy and y2 <= dy + hauteur:
                boite = [[x * echelle, (y - dy) * echelle] for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
                resultat.append([boite, texte, 0.99])
        return resultat, None


def test_lecteur_repere_la_bande_puis_vote():
    def scenes(frame):
        score = "06" if frame == 5 else "90"  # erreur d'OCR isolée sur une frame
        return [(score, 177, 659, 230, 692), ("69", 398, 659, 449, 690), ("4TH", 464, 662, 507, 689),
                (f"7:{56 - frame // 4:02d}", 510, 662, 580, 689), ("JOHNSON", 340, 170, 390, 190)]
    ocr = FauxOCR(scenes)
    lecteur = LecteurTableau(ocr=ocr)
    ocr.lecteur = lecteur
    frames = [np.full((720, 1280, 3), i, np.uint8) for i in range(10)]
    lecture, accord, nb_lues = lecteur.lire_autour(frames, 5, fps=2, fenetre_s=2, nb=5)
    assert (lecture.scores, accord, nb_lues) == ((90, 69), 4, 5)
    assert lecture.temps_restant == 7 * 60 + 55
    assert ocr.appels_image_entiere == 1  # ensuite, seule la bande du tableau est relue
    assert lecteur.bande[0] < 659 and lecteur.bande[1] > 692
