"""Utilitaires et dessins de l'analyse vidéo (les tests de dessin nécessitent OpenCV)."""
import os

import numpy as np
import pytest

from analyse_video.utils.stub_utils import read_stub, save_stub


def test_stub_aller_retour(tmp_path):
    chemin = tmp_path / "cache" / "tracks.pkl"
    save_stub(str(chemin), [{1: {"bbox": [0, 0, 1, 1]}}])
    assert read_stub(True, str(chemin)) == [{1: {"bbox": [0, 0, 1, 1]}}]


def test_stub_sans_chemin_ou_sans_dossier(tmp_path, monkeypatch):
    save_stub(None, [1, 2])  # ne doit pas planter
    monkeypatch.chdir(tmp_path)
    save_stub("tracks.pkl", [1, 2])
    assert os.path.exists(tmp_path / "tracks.pkl")


def frames(n=3):
    return [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(n)]


def test_rebound_drawer_garde_toutes_les_frames():
    pytest.importorskip("cv2")
    from analyse_video.affichage import ReboundDrawer
    entree = frames(4)
    assert len(ReboundDrawer().draw(entree, [False, 1, False, 2])) == 4


def test_ball_drawer_ne_modifie_pas_les_frames_d_entree():
    pytest.importorskip("cv2")
    from analyse_video.affichage import BallTracksDrawer
    entree = frames(1)
    sortie = BallTracksDrawer().draw(entree, [{1: {"bbox": [60, 60, 80, 80]}}])
    assert entree[0].sum() == 0 and sortie[0].sum() > 0


def test_video_de_sortie_garde_les_fps_de_la_source(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from analyse_video.utils.video_utils import lire_fps, save_video
    chemin = str(tmp_path / "sortie" / "video.avi")
    save_video(frames(10), chemin, fps=60.0)
    assert lire_fps(chemin) == pytest.approx(60.0)
    assert lire_fps(str(tmp_path / "inexistante.mp4")) == 24.0


def test_aucun_ballon_detecte_ne_plante_pas():
    pytest.importorskip("ultralytics")
    pytest.importorskip("supervision")
    from analyse_video.detection.ball_tracker import BallTracker
    tracker = BallTracker()
    assert tracker.interpolate_ball_positions([{}, {}, {}]) == [{}, {}, {}]
    partiel = tracker.interpolate_ball_positions([{}, {1: {"bbox": [0, 0, 2, 2]}}, {}])
    assert all(f[1]["bbox"] == [0, 0, 2, 2] for f in partiel)


def boite(x, y, confiance, r=10):
    return [x - r, y - r, x + r, y + r, confiance]


def test_trajectoire_prefere_un_ballon_peu_sur_mais_plausible():
    pytest.importorskip("ultralytics")
    from analyse_video.detection import BallTracker
    frames_ballon = range(20)
    joueur = [600, 300, 660, 480]
    candidats = {f: np.array([boite(100 + 8 * f, 200, 0.2),    # ballon en vol, peu sûr
                              boite(900, 350, 0.8),            # crâne d'un spectateur, immobile
                              boite(630, 310, 0.8)])           # crâne d'un joueur
                 for f in frames_ballon}
    candidats[7] = np.empty((0, 5))                            # ballon caché
    candidats[12] = np.array([boite(500, 600, 0.9)])           # fausse détection isolée, trop loin
    trouve = BallTracker().trajectoire(candidats, {f: [joueur] for f in frames_ballon}, frames_ballon, fps=30)
    assert sorted(trouve) == [f for f in frames_ballon if f not in (7, 12)]
    assert all((b[0] + b[2]) / 2 == 100 + 8 * f for f, b in trouve.items())


def test_trajectoire_sans_detection():
    pytest.importorskip("ultralytics")
    from analyse_video.detection import BallTracker
    vide = {f: np.empty((0, 5)) for f in range(3)}
    assert BallTracker().trajectoire(vide, {f: [] for f in range(3)}, range(3), fps=30) == {}


def test_suivi_garde_l_id_et_ecarte_les_suivis_courts():
    pytest.importorskip("ultralytics")
    from analyse_video.detection import suivre
    fixe, bref = [100, 100, 150, 250, 0.9], [600, 100, 650, 250, 0.9]
    frames_boites = [np.array([[*np.add(fixe[:4], 2 * t), 0.9]] + ([bref] if t < 3 else [])) for t in range(10)]
    frames_boites.append(np.empty((0, 5)))
    tracks = suivre(frames_boites, min_frames=5)
    assert len({i for f in tracks for i in f}) == 1 and len(tracks[9]) == 1 and tracks[10] == {}


def test_arbitres_drawer_ne_modifie_pas_les_frames_d_entree():
    pytest.importorskip("cv2")
    from analyse_video.affichage import ArbitresDrawer
    entree = frames(2)
    sortie = ArbitresDrawer().draw(entree, [{1: {"bbox": [60, 20, 80, 80]}}, {}])
    assert entree[0].sum() == 0 and sortie[0].sum() > 0 and sortie[1].sum() == 0
