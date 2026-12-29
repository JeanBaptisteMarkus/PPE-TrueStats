"""Un adversaire dont la main est près du ballon compte comme au contact, sans changer de place."""
import numpy as np
import pytest

pytest.importorskip("cv2")

from analyse_video.evenements import Rebond  # noqa: E402
from analyse_video.geometrie import evaluer_rebond  # noqa: E402
from analyse_video.geometrie.contestation import POIGNETS, mains_pres_du_ballon  # noqa: E402
from terrain_virtuel.calcul_rebond import valeur_rebond  # noqa: E402
from test_geometrie import scene_video  # noqa: E402

CADRE = [100, 100, 180, 320]  # 220 px pour 2,2 m : 100 px par mètre
BALLON = (300, 80)


def mains(ecart_px, confiance=0.9, images=(0, 1, 2), ballon=BALLON):
    points = np.zeros((17, 3))
    points[POIGNETS[0]] = [BALLON[0] - ecart_px, BALLON[1], confiance]
    loin = np.zeros((17, 3))
    poses = lambda f: (np.array([CADRE]), np.array([points if f in images else loin]))  # noqa: E731
    return mains_pres_du_ballon({7}, range(3), [{7: {"bbox": CADRE}}] * 3, poses, [ballon] * 3)


def test_main_pres_du_ballon():
    assert mains(80) == {7}
    assert mains(130) == set()                       # trop loin
    assert mains(80, confiance=0.3) == set()         # poignet mal vu
    assert mains(80, images=(1,)) == set()           # une seule image
    assert mains(80, ballon=(None, None)) == set()   # ballon non détecté


def evaluer(main_de, avec_ballon=True):
    """scene_video : adversaires 2 (à 0,5 m) et 3 (à 1,5 m), coéquipier 4 ; `main_de` touche le ballon."""
    _, _, tracks, assignation, kps = scene_video()
    ballon = (1500.0, 100.0)
    ids = list(tracks[0])
    squelettes = np.zeros((len(ids), 17, 3))
    if main_de is not None:
        squelettes[ids.index(main_de), POIGNETS[0]] = [*ballon, 0.9]
    pose = np.array([tracks[0][i]["bbox"] for i in ids]), squelettes
    rebond = Rebond(frame=20, joueur=1, equipe=1, offensif=False, tir=None)
    return evaluer_rebond(rebond, tracks, kps, assignation, 30, 12, 200, 5.0, poses=lambda f: pose,
                          ball_positions=[ballon] * len(tracks) if avec_ballon else None)


def test_le_contestataire_compte_comme_au_contact():
    sans, avec = evaluer(None), evaluer(3)
    assert sans.contestataires == set() and avec.contestataires == {3}
    assert [a.id for a in sans.situation.adversaires_2m] == ["suivi_3"]
    assert [a.id for a in avec.situation.adversaires_1m] == ["suivi_2", "suivi_3"]
    assert avec.situation.adversaires_2m == []
    assert avec.valeur == valeur_rebond(avec.situation) and avec.valeur > sans.valeur
    assert avec.positions == sans.positions  # ses pieds ne bougent pas


@pytest.mark.parametrize("joueur", [2, 4])
def test_pas_d_effet_pour_un_adversaire_au_contact_ou_un_coequipier(joueur):
    r = evaluer(joueur)
    assert r.contestataires == set() and r.valeur == evaluer(None).valeur


def test_sans_position_du_ballon_regle_des_pieds_seule():
    assert evaluer(3, avec_ballon=False).contestataires == set()
