"""Homographie sur les repères du terrain et valeur d'un rebond de la vidéo."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from analyse_video.evenements import Rebond  # noqa: E402
from analyse_video.geometrie import REPERES_TERRAIN, SuiviCamera, evaluer_rebond, homographie, vers_terrain  # noqa: E402
from analyse_video.geometrie.terrain import LARGEUR, LONGUEUR, vers_demi_terrain  # noqa: E402
from terrain_virtuel.calcul_rebond import valeur_rebond  # noqa: E402
from terrain_virtuel.joueurs import Joueur  # noqa: E402
from terrain_virtuel.situation import analyser_situation  # noqa: E402

# Caméra fictive : terrain (m) -> image (px), avec de la perspective
TERRAIN_VERS_IMAGE = np.array([[40.0, 8.0, 100.0], [0.0, 25.0, 200.0], [0.0, 0.01, 1.0]])
REPERES_DROITE = [6, 7, 8, 9, 10, 11, 12, 13, 2, 5]


def en_image(x, y):
    return tuple(cv2.perspectiveTransform(np.array([[[x, y]]], np.float32), TERRAIN_VERS_IMAGE)[0, 0])


def reperes(indices, decalages=None):
    decalages = decalages or {}
    out = []
    for i in indices:
        u, v = en_image(*REPERES_TERRAIN[i])
        du, dv = decalages.get(i, (0, 0))
        out.append({"indice": i, "x": u + du, "y": v + dv})
    return out


def test_homographie_retrouve_les_positions():
    H, gardes = homographie(reperes(REPERES_DROITE))
    assert sorted(gardes) == sorted(REPERES_DROITE)
    point = vers_terrain(H, [en_image(20.0, 9.0)])[0]
    assert point == pytest.approx((20.0, 9.0), abs=1e-2)


def test_ransac_ecarte_un_repere_mal_place():
    H, gardes = homographie(reperes(REPERES_DROITE, decalages={9: (80, -60)}))
    assert 9 not in gardes
    assert vers_terrain(H, [en_image(25.0, 4.0)])[0] == pytest.approx((25.0, 4.0), abs=1e-2)


def test_moins_de_quatre_reperes():
    assert homographie(reperes([6, 7, 8]))[0] is None


def test_panier_de_droite_ramene_au_repere_du_terrain_virtuel():
    assert vers_demi_terrain(LONGUEUR - 2.0, 3.0, panier_a_droite=True) == pytest.approx((2.0, LARGEUR - 3.0))
    assert vers_demi_terrain(2.0, 3.0, panier_a_droite=False) == (2.0, 3.0)


def scene_video(nb_frames=25):
    """Rebondeur (1) près du panier de droite, adversaires à 0,5 m (2) et 1,5 m (3), coéquipier (4)."""
    places = {1: (LONGUEUR - 3.0, 7.62), 2: (LONGUEUR - 3.5, 7.62), 3: (LONGUEUR - 3.0, 9.12),
              4: (LONGUEUR - 5.0, 6.0)}
    equipes = {1: 1, 2: 2, 3: 2, 4: 1}
    tracks, assignation = [], []
    for _ in range(nb_frames):
        frame = {}
        for j, (x, y) in places.items():
            u, v = en_image(x, y)
            frame[j] = {"bbox": [u - 10, v - 120, u + 10, v]}  # pieds = milieu du bas de la boîte
        tracks.append(frame)
        assignation.append(dict(equipes))
    return places, equipes, tracks, assignation, [reperes(REPERES_DROITE)] * nb_frames


def test_valeur_du_rebond_identique_au_terrain_virtuel():
    places, equipes, tracks, assignation, kps = scene_video()
    rebond = Rebond(frame=20, joueur=1, equipe=1, offensif=False, tir=None)
    r = evaluer_rebond(rebond, tracks, kps, assignation, fps=30, decalage_possession=12,
                       taille_moyenne=200, rebonds_moyens=5.0, score=(80, 75), temps_restant=600)

    assert r.frame_prise == 8 and r.panier_a_droite
    assert [a.id for a in r.situation.adversaires_1m] == ["suivi_2"]
    assert [a.id for a in r.situation.adversaires_2m] == ["suivi_3"]
    assert r.situation.distance_panier == pytest.approx(3.0 - 1.6, abs=0.05)

    # même situation construite à la main dans le repère du terrain virtuel
    joueurs = {}
    for j, (x, y) in places.items():
        joueurs[j] = Joueur(f"suivi_{j}", str(j), "Joueur", 200, 5.0, equipes[j])
        joueurs[j].position = list(vers_demi_terrain(x, y, True))
    attendu = valeur_rebond(analyser_situation(
        joueurs[1], [joueurs[1], joueurs[4]], [joueurs[2], joueurs[3]], 80, 75, 600, offensif=False))
    assert r.valeur == pytest.approx(attendu, abs=1e-3)


def test_sans_reperes_pas_de_valeur():
    _, _, tracks, assignation, _ = scene_video()
    rebond = Rebond(frame=20, joueur=1, equipe=1, offensif=False, tir=None)
    r = evaluer_rebond(rebond, tracks, [[]] * len(tracks), assignation, 30, 12, 200, 5.0)
    assert r.valeur is None and "repère" in r.remarque


def test_equipe_du_rebondeur_inconnue():
    _, _, tracks, assignation, kps = scene_video()
    rebond = Rebond(frame=20, joueur=1, equipe=None, offensif=None, tir=None)
    r = evaluer_rebond(rebond, tracks, kps, assignation, 30, 12, 200, 5.0)
    assert r.valeur is None and "équipe" in r.remarque


def test_reperes_de_l_autre_panier_ignores():
    """Le modèle donne parfois des numéros du panier de gauche sur une scène du panier de droite."""
    places, _, tracks, assignation, kps = scene_video()
    faux = [{"indice": i, "x": 300.0 + 37 * i, "y": 250.0 + 11 * i} for i in (14, 15, 16, 17, 18)]
    kps = [k + faux for k in kps]
    rebond = Rebond(frame=20, joueur=1, equipe=1, offensif=False, tir=None)
    r = evaluer_rebond(rebond, tracks, kps, assignation, 30, 12, 200, 5.0)
    assert r.panier_a_droite
    assert r.positions[1] == pytest.approx(vers_demi_terrain(*places[1], True), abs=0.05)


def test_homographie_propagee_quand_la_camera_bouge():
    """Repères seulement sur la frame 0 ; ensuite la caméra se décale de (4, 2) px par frame."""
    rng = np.random.default_rng(0)
    decor = cv2.GaussianBlur((rng.random((900, 1500)) * 255).astype(np.uint8), (5, 5), 0)
    decalage = np.array([4.0, 2.0])
    nb = 20
    frames, tracks, assignation = [], [], []
    places = {1: (LONGUEUR - 3.0, 7.62), 2: (LONGUEUR - 3.5, 7.62)}
    for t in range(nb):
        T = np.float32([[1, 0, decalage[0] * t], [0, 1, decalage[1] * t]])
        frames.append(cv2.cvtColor(cv2.warpAffine(decor, T, (1500, 900), borderMode=cv2.BORDER_REFLECT),
                                   cv2.COLOR_GRAY2BGR))
        frame = {}
        for j, (x, y) in places.items():
            u, v = np.array(en_image(x, y)) + decalage * t  # le décor (et le terrain) bouge avec la caméra
            frame[j] = {"bbox": [u - 10, v - 120, u + 10, v]}
        tracks.append(frame)
        assignation.append({1: 1, 2: 2})
    kps = [reperes(REPERES_DROITE)] + [[]] * (nb - 1)
    rebond = Rebond(frame=15, joueur=1, equipe=1, offensif=False, tir=None)

    sans_camera = evaluer_rebond(rebond, tracks, kps, assignation, 30, 3, 200, 5.0)
    assert sans_camera.valeur is None  # la frame 12 n'a aucun repère

    r = evaluer_rebond(rebond, tracks, kps, assignation, 30, 3, 200, 5.0, camera=SuiviCamera(frames, tracks))
    assert r.ancres == [0]
    for j in places:
        assert r.positions[j] == pytest.approx(vers_demi_terrain(*places[j], True), abs=0.1)


def test_joueur_reconnu_garde_sa_taille_et_ses_rebonds():
    from analyse_video.identification import JoueurEffectif
    places, equipes, tracks, assignation, kps = scene_video()
    rebond = Rebond(frame=20, joueur=1, equipe=1, offensif=False, tir=None)
    grand = JoueurEffectif("MIL", "34", "Antetokounmpo", "Giannis", taille=211, rebonds=None)
    adversaire = JoueurEffectif("BOS", "9", "White", "Derrick", taille=193, rebonds=4.4)
    profils = {(1, 1): grand, (2, 2): adversaire}
    r = evaluer_rebond(rebond, tracks, kps, assignation, 30, 12, 200, 5.0,
                       profil=lambda i, equipe: profils.get((i, equipe)))

    assert r.identites == {1: grand, 2: adversaire}
    assert r.situation.rebondeur.nom_complet == "Giannis Antetokounmpo"
    assert (r.situation.rebondeur.taille, r.situation.rebondeur.stat_rebond) == (211, 5.0)  # rebonds inconnus : moyenne
    adv = {a.id: a for a in r.situation.adversaires_1m}
    assert (adv["suivi_2"].taille, adv["suivi_2"].stat_rebond) == (193, 4.4)
    sans_profil = evaluer_rebond(rebond, tracks, kps, assignation, 30, 12, 200, 5.0)
    assert r.valeur != sans_profil.valeur  # taille et stats réelles changent la valeur
