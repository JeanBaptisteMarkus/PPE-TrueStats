"""Point au sol sous un joueur, d'après son squelette plutôt que le bas de son cadre."""
import numpy as np
import pytest

from analyse_video.geometrie.appuis import CHEVILLES, EPAULES, HANCHES, associer, points_au_sol
from analyse_video.geometrie.rebond import doublons

H = np.array([[0.02, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.002, 0.2]])  # horizon en y = -100
HAUTEUR = 0.25  # hauteur d'un joueur dans l'image, en part de sa distance à l'horizon


def joueur(x, sol, chevilles=0.9, corps=0.9):
    """(cadre, squelette) d'un joueur debout dont les pieds touchent le sol en (x, sol)."""
    taille = HAUTEUR * (sol + 100)
    cadre = [x - 30, sol - taille, x + 30, sol + 0.08 * taille]
    points = np.zeros((17, 3))
    points[EPAULES] = [[x - 10, sol - 0.8 * taille, corps], [x + 10, sol - 0.8 * taille, corps]]
    points[HANCHES] = [[x - 8, sol - 0.5 * taille, corps], [x + 8, sol - 0.5 * taille, corps]]
    points[CHEVILLES] = [[x - 9, sol - 0.0486 * taille, chevilles], [x + 9, sol - 0.0486 * taille, chevilles]]
    return cadre, points


def scene(**cache):
    joueurs = {i: joueur(200 * i, 500 + 40 * i) for i in range(1, 5)}
    joueurs[5] = joueur(1100, 600, **cache)
    cadres = {i: c for i, (c, _) in joueurs.items()}
    return cadres, (np.array(list(cadres.values())), np.array([p for _, p in joueurs.values()]))


def test_pieds_aux_chevilles_et_non_au_bas_du_cadre():
    cadres, pose = scene()
    sols = points_au_sol(cadres, pose, H)
    assert sols[1] == pytest.approx((200, 540), abs=1) and sols[5] == pytest.approx((1100, 600), abs=1)


def test_jambes_cachees_le_cadre_englobe_les_pieds_du_voisin():
    cadres, pose = scene(chevilles=0.3)
    cadres[5][3] += 60
    assert points_au_sol(cadres, pose, H)[5] == pytest.approx((1100, 600), abs=3)


def test_joueur_sans_squelette():
    cadres, (boites, squelettes) = scene()
    pose = boites[:4], squelettes[:4]
    assert points_au_sol(cadres, pose, H)[5] == pytest.approx((1100, 600), abs=3)
    cadres[5][3] += 60
    assert points_au_sol(cadres, pose, H)[5] == pytest.approx((1100, 600), abs=3)


def test_aucun_squelette():
    cadres, _ = scene()
    sols = points_au_sol(cadres, (np.zeros((0, 6)), np.zeros((0, 17, 3))), H)
    assert sols[5] == pytest.approx((1100, 600), abs=2)
    assert points_au_sol({}, (np.zeros((0, 6)), np.zeros((0, 17, 3))), H) == {}


def test_association_par_le_haut_du_cadre():
    """Deux joueurs superposés : le cadre du sauteur descend jusqu'aux pieds de son voisin."""
    sauteur, voisin = [100, 100, 180, 400], [105, 200, 185, 400]
    assert associer({7: sauteur, 8: voisin}, [voisin, [100, 100, 180, 300]]) == {7: 1, 8: 0}


def test_joueur_entoure_deux_fois():
    grand, dedans, a_cote = [100, 100, 200, 300], [130, 110, 210, 300], [180, 110, 260, 300]
    positions, frames = {1: (3.0, 8.0), 2: (3.5, 8.0)}, range(8)

    def ignores(cadre, vu, equipes):
        suivis = [{1: {"bbox": grand}, **({2: {"bbox": cadre}} if f in vu else {})} for f in frames]
        return doublons(positions, equipes, suivis, frames)

    assert ignores(dedans, {3, 4}, {1: 1, 2: 1}) == {2}
    assert ignores(dedans, {3, 4}, {1: 1, 2: 2}) == set()      # un adversaire
    assert ignores(dedans, frames, {1: 1, 2: 1}) == set()      # suivi tout du long : un vrai coéquipier
    assert ignores(a_cote, {3, 4}, {1: 1, 2: 1}) == set()


def test_bras_leves_sans_squelette_ne_deplacent_pas_les_pieds():
    """Les bras levés allongent le cadre vers le haut : les pieds restent en bas."""
    cadres, (boites, squelettes) = scene()
    cadres[5][1] -= 200
    x, y = points_au_sol(cadres, (boites[:4], squelettes[:4]), H)[5]
    assert x == pytest.approx(1100) and y == pytest.approx(600, abs=20)
