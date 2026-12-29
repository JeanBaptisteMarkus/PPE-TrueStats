"""Un ballon en vol qui passe près d'un joueur n'est pas une possession."""
import numpy as np
import pytest

from analyse_video.evenements import retirer_possessions_en_vol
from analyse_video.evenements.vol_libre import DIAMETRE_BALLON_M, PESANTEUR

DIAMETRE = 18.0


def en_vol(n, fps, vx=4.0):
    """Trajectoire en cloche filmée par une caméra fixe, avec un léger bruit de détection."""
    t = np.arange(n) / fps
    g = PESANTEUR * DIAMETRE / DIAMETRE_BALLON_M
    bruit = np.random.default_rng(0).normal(0, 0.4, (n, 2))
    return [(300 + vx * 60 * s + bx, 200 - 0.5 * g * s * (n / fps) + 0.5 * g * s * s + by)
            for s, (bx, by) in zip(t, bruit)]


@pytest.mark.parametrize("fps", [30, 60])
def test_ballon_en_cloche_au_dessus_d_un_joueur(fps):
    n = fps
    possession = [-1] * n
    possession[n // 2:n // 2 + 3] = [5] * 3
    resultat = retirer_possessions_en_vol(possession, en_vol(n, fps), DIAMETRE, fps, decalage=12)
    assert resultat == [-1] * n and possession[n // 2] == 5  # la liste d'origine n'est pas modifiée


def test_ballon_attrape_reste_une_possession():
    fps, n = 60, 60
    positions = en_vol(n, fps)
    positions[30:] = [positions[30]] * 30  # attrapé et gardé à partir de la frame 30
    possession = [-1] * 42 + [2] * 5 + [-1] * 13
    assert retirer_possessions_en_vol(possession, positions, DIAMETRE, fps, decalage=12) == possession


def test_ballon_tenu_immobile_ou_camera_perdue():
    possession = [-1] * 20 + [2] * 5 + [-1] * 35
    assert retirer_possessions_en_vol(possession, [(300, 200)] * 60, DIAMETRE, 60, decalage=12) == possession
    assert retirer_possessions_en_vol(possession, en_vol(60, 60), DIAMETRE, 60, 12, lambda a, b: None) == possession


def test_mouvement_de_la_camera_retire():
    fps, n = 60, 60
    decalage = 40 * np.sin(np.arange(n) / 6)  # la caméra balaie : la parabole n'est plus visible à l'image
    positions = [(x + d, y) for (x, y), d in zip(en_vol(n, fps), decalage)]

    def mouvement(a, b):
        return np.array([[1, 0, decalage[b] - decalage[a]], [0, 1, 0], [0, 0, 1.0]])

    possession = [-1] * 30 + [5] * 3 + [-1] * 27
    assert retirer_possessions_en_vol(possession, positions, DIAMETRE, fps, 12) == possession
    assert retirer_possessions_en_vol(possession, positions, DIAMETRE, fps, 12, mouvement) == [-1] * n
