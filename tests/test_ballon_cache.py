"""Ballon caché dans les mains d'un joueur, et équipe d'un joueur entouré (images et squelettes synthétiques)."""
import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("ultralytics")

from analyse_video.detection import PorteurCache, vues_du_ballon
from analyse_video.equipes import equipe_au_torse, equipes_a_corriger, frame_echange, separer_suivi

CADRES = {1: (100, 100, 180, 320), 2: (300, 100, 380, 320), 3: (500, 100, 580, 320)}  # 220 px : 100 px par mètre
FRAMES = range(20)


def squelette(cadre, main=None):
    x1, y1, x2, y2 = cadre
    s = np.zeros((17, 3))
    s[[5, 6, 11, 12]] = [(x2 - 20, y1 + 50, 1), (x1 + 20, y1 + 50, 1), (x2 - 20, y1 + 110, 1), (x1 + 20, y1 + 110, 1)]
    s[[9, 10]] = (*(main or (x1, y2 - 80)), 1)
    return s


def poses(mains=None):
    boites = np.array([[*c, 0.9, 0] for c in CADRES.values()])
    points = np.array([squelette(c, (mains or {}).get(i)) for i, c in CADRES.items()])
    return lambda f: (boites, points)


def suivis():
    return [{i: {"bbox": c} for i, c in CADRES.items()} for _ in FRAMES]


def ballon(x, y, confiance=0.4):
    return [x - 10, y - 10, x + 10, y + 10, confiance]


def chercher(detections, mains=None, derniere_vue=2, trajectoire=None):
    """detections : {frame: [ballons]}."""
    candidats = {f: np.array(detections.get(f, [])).reshape(-1, 5) for f in FRAMES}
    personnes = {f: list(CADRES.values()) for f in FRAMES}
    return PorteurCache(trajectoire or {}, candidats, personnes, FRAMES, suivis(), poses(mains), 30)(derniere_vue)


def test_ballon_dans_les_mains():
    joueur, boites, prise = chercher({f: [ballon(340, 200)] for f in (8, 10, 12)}, {2: (340, 220)})
    assert joueur == 2 and set(boites) == {8, 10, 12} and prise == 8


@pytest.mark.parametrize("derniere_position, attendue", [((350, 180), 2), ((450, 50), 8)])
def test_prise_a_la_derniere_vue_si_une_main_est_pres(derniere_position, attendue):
    prise = chercher({f: [ballon(340, 200)] for f in (8, 10, 12)}, {2: (340, 220)},
                     trajectoire={2: ballon(*derniere_position)[:4]})[2]
    assert prise == attendue


def test_frame_echange():
    tracks = suivis()
    for f in FRAMES[11:]:  # le cadre 2 saute sur le voisin à l'image 11
        tracks[f][2] = {"bbox": (360, 100, 440, 320)}
    del tracks[7][2]
    assert frame_echange(tracks, 2, 5, 15) == 11
    # Une caméra qui tourne déplace aussi les cadres : ce n'est pas un échange
    camera = {(f, f + 1): np.array([[1, 0, 60 if f == 10 else 0], [0, 1, 0], [0, 0, 1.0]]) for f in FRAMES}
    assert frame_echange(tracks, 2, 8, 15, lambda a, b: camera[a, b]) != 11


def test_ballon_loin_des_mains_ou_trop_peu_vu():
    assert chercher({f: [ballon(340, 160)] for f in (8, 10, 12)}) is None       # poignets à 90 cm
    assert chercher({f: [ballon(340, 200)] for f in (8, 10)}, {2: (340, 220)}) is None


def test_tete_ignoree():
    assert chercher({f: [ballon(340, 110)] for f in (8, 10, 12)}, {2: (340, 120)}) is None


def test_vues_du_ballon():
    personnes = {f: list(CADRES.values()) for f in FRAMES}
    personnes[5] = []  # le cadre du joueur manque sur une image : c'est quand même sa tête
    trajectoire = {1: ballon(450, 50)[:4], 5: ballon(340, 110)[:4], 6: ballon(340, 110)[:4]}
    assert vues_du_ballon(trajectoire, personnes, FRAMES) == {1}


def image(clartes, bras=()):
    """Torses unis ; pour les joueurs de `bras`, un bras foncé cache 60 % du torse."""
    img = np.full((400, 700, 3), 100, np.uint8)
    for i, (x1, y1, x2, y2) in CADRES.items():
        img[y1:y2, x1:x2] = clartes[i]
        if i in bras:
            img[y1:y2, x1:x1 + 20 + 24] = 40
    return img


@pytest.mark.parametrize("clarte, attendue", [(220, 1), (30, 2)])
def test_equipe_au_torse_malgre_un_bras(clarte, attendue):
    images = [image({1: 220, 2: clarte, 3: 30}, bras={2})] * len(FRAMES)
    equipes = [{1: 1, 2: 2, 3: 2} for _ in FRAMES]
    assert equipe_au_torse(images, [8, 9, 10], 2, suivis(), equipes, poses()) == attendue


def test_equipe_au_torse_ne_tranche_pas_sans_ecart():
    images = [image({1: 110, 2: 110, 3: 100})] * len(FRAMES)
    equipes = [{1: 1, 2: 2, 3: 2} for _ in FRAMES]
    assert equipe_au_torse(images, [8, 9, 10], 2, suivis(), equipes, poses()) is None


def test_equipes_a_corriger():
    """Le suivi 2 est rangé dans l'équipe foncée mais porte un maillot clair pendant la prise."""
    images = [image({1: 220, 2: 220, 3: 30})] * len(FRAMES)
    equipes = [{1: 1, 2: 2, 3: 2} for _ in FRAMES]

    def corriger(rebondeur, images=images):
        return equipes_a_corriger(images, 10, rebondeur, suivis(), equipes, poses(), 30)

    assert corriger(3) == {2: 1}
    assert corriger(2) == {}  # le rebondeur n'est jamais corrigé ainsi
    # Le torse ne contredit l'équipe que juste avant et après la prise : la fenêtre longue n'est pas d'accord
    normale = image({1: 220, 2: 30, 3: 30})
    assert corriger(3, [images[0] if 8 <= f <= 11 else normale for f in FRAMES]) == {}


def test_separer_suivi():
    tracks, equipes = suivis(), [{1: 1, 2: 2, 3: 2} for _ in FRAMES]
    assert separer_suivi(tracks, equipes, 2, 8, 1) == 4
    assert 2 in tracks[7] and equipes[7][2] == 2
    assert 2 not in tracks[8] and 4 in tracks[8] and equipes[8] == {1: 1, 3: 2, 4: 1}
