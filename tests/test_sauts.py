"""Un joueur en l'air est ramené au sol, entre son appui et sa réception."""
import numpy as np
import pytest

from analyse_video.geometrie.sauts import prolonger, trouver_saut

TAILLE = 200.0


def point_au_sol(*args):
    saut = trouver_saut(*args)
    return None if saut is None else saut[0]


def joueur(fps, hauteur=0.0, duree=0.6, vitesse=60.0, bas_seul=False):
    """Deux secondes de (frame, x, y pieds, y tête), saut centré à 1 s, `hauteur` en part de la taille."""
    t = np.arange(2 * fps + 1) / fps
    s = np.clip((t - 1) / (duree / 2), -1, 1)
    saut = hauteur * TAILLE * (1 - s ** 2)
    pieds = 500 - saut
    tete = 500 - TAILLE - (0 if bas_seul else saut)
    return np.column_stack([np.arange(len(t)), 300 + vitesse * t, pieds, np.broadcast_to(tete, t.shape)])


@pytest.mark.parametrize("fps", [30, 60])
def test_saut_ramene_au_sol(fps):
    x, y = point_au_sol(joueur(fps, hauteur=0.35), fps, round(0.1 * fps), fps)
    assert x == pytest.approx(360, abs=3) and y == pytest.approx(500, abs=6)


def test_joueur_au_sol_inchange():
    assert point_au_sol(joueur(30), 30, 3, 30) is None
    assert point_au_sol(joueur(30, hauteur=0.08), 30, 3, 30) is None       # petit saut
    assert point_au_sol(joueur(30, hauteur=0.3, bas_seul=True), 30, 3, 30) is None  # jambes cachées, tête fixe


def test_reception_non_visible_pas_de_correction():
    points = joueur(30, hauteur=0.35)
    assert point_au_sol(points[:31], 30, 3, 30) is None
    assert point_au_sol([], 30, 3, 30) is None


def test_joueur_qui_court_vers_le_fond_n_est_pas_un_saut():
    points = joueur(30)
    avance = np.clip(np.arange(len(points)) - 15, 0, 15) * 6.0  # il court, puis s'arrête : il ne redescend pas
    points[:, 2:] -= avance[:, None]
    assert point_au_sol(points, 30, 3, 30) is None


def test_montee_trop_rapide_pour_un_saut():
    """35 % de sa taille en 0,3 s : impossible, c'est le cadre qui a changé."""
    assert point_au_sol(joueur(60, hauteur=0.35, duree=0.3), 60, 6, 60) is None


def test_saut_en_courant():
    x, y = point_au_sol(joueur(60, hauteur=0.35, vitesse=300.0), 60, 6, 60)
    assert x == pytest.approx(600, abs=5) and y == pytest.approx(500, abs=12)


def test_reception_retrouvee_dans_un_autre_suivi():
    points = [tuple(p) for p in joueur(60, hauteur=0.35)]
    debut, fin = points[:66], points[67:]           # le suivi change d'identifiant pendant le saut
    voisin = [(f, x + 150, y, h) for f, x, y, h in fin]
    assert point_au_sol(debut, 60, 3, 60) is None
    assert prolonger(debut, [voisin], 60) == debut  # trop loin : un autre joueur
    complet = prolonger(debut, [voisin, fin], 60)
    assert complet == debut + fin and prolonger(fin, [debut], 60) == debut + fin
    assert point_au_sol(complet, 60, 3, 60)[1] == pytest.approx(500, abs=6)
    assert prolonger([], [fin], 60) == []
