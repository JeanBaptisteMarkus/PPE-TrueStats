"""Repères du terrain : conversion de la sortie du modèle de pose et dessin."""
import numpy as np
import pytest

pytest.importorskip("ultralytics")
cv2 = pytest.importorskip("cv2")

from analyse_video.affichage import CourtKeypointDrawer  # noqa: E402
from analyse_video.detection.court_keypoint_detector import reperes_depuis_pose  # noqa: E402


def test_garde_les_reperes_surs_avec_leur_numero():
    xy = [(10, 20), (30, 40), (50, 60)]
    reperes = reperes_depuis_pose(xy, [0.9, 0.3, 0.7], seuil=0.5)
    assert [r["indice"] for r in reperes] == [0, 2]
    assert (reperes[1]["x"], reperes[1]["y"]) == (50.0, 60.0)
    assert reperes[1]["name"] == "repere_2"


def test_ecarte_les_reperes_hors_champ():
    # YOLO renvoie (0, 0) pour un repère qu'il ne place pas, même avec une confiance élevée
    assert reperes_depuis_pose([(0, 0), (5, 0)], [0.9, 0.9], seuil=0.5)[0]["indice"] == 1


def test_dessin_ne_modifie_pas_les_frames_d_entree():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    sortie = CourtKeypointDrawer().draw([frame], [reperes_depuis_pose([(50, 50)], [1.0], 0.5)])
    assert frame.sum() == 0
    assert sortie[0].sum() > 0
