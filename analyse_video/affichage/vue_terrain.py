"""Vue de dessus du demi-terrain au moment d'un rebond (repère du terrain virtuel)."""
import unicodedata

import cv2
import numpy as np

from terrain_virtuel.config import (
    LARGEUR_TERRAIN,
    LONGUEUR_TERRAIN,
    POSITION_PANIER,
    RAYON_ADVERSAIRES_1M,
    RAYON_ADVERSAIRES_2M,
)

ECHELLE = 40   # pixels par mètre
MARGE = 30     # pixels autour du terrain
BANDEAU = 70   # pixels sous le terrain pour le texte
COULEUR_LIGNES = (60, 60, 60)
COULEUR_EQUIPE_REBONDEUR = (200, 120, 0)  # BGR : bleu
COULEUR_ADVERSAIRES = (40, 40, 220)       # BGR : rouge


def _px(x, y):
    """Point du terrain (x depuis la ligne de fond, y en largeur) -> pixel. Ligne de fond en haut."""
    return int(MARGE + y * ECHELLE), int(MARGE + x * ECHELLE)


def _fond_terrain():
    largeur = int(2 * MARGE + LARGEUR_TERRAIN * ECHELLE)
    hauteur = int(2 * MARGE + LONGUEUR_TERRAIN * ECHELLE) + BANDEAU
    img = np.full((hauteur, largeur, 3), (215, 235, 245), dtype=np.uint8)
    cv2.rectangle(img, _px(0, 0), _px(LONGUEUR_TERRAIN, LARGEUR_TERRAIN), COULEUR_LIGNES, 2)
    cv2.rectangle(img, _px(0, 5.18), _px(5.79, 10.06), COULEUR_LIGNES, 2)          # raquette
    cv2.circle(img, _px(5.79, LARGEUR_TERRAIN / 2), int(1.83 * ECHELLE), COULEUR_LIGNES, 1)  # cercle des lancers
    cv2.line(img, _px(1.22, 6.71), _px(1.22, 8.53), COULEUR_LIGNES, 3)              # planche
    cv2.circle(img, _px(*POSITION_PANIER), int(0.23 * ECHELLE), (0, 100, 255), 2)   # panier
    # ligne à 3 points : deux segments droits puis l'arc de 7,24 m autour du panier
    x_fin_droit = POSITION_PANIER[0] + np.sqrt(7.24 ** 2 - (LARGEUR_TERRAIN / 2 - 0.91) ** 2)
    for y in (0.91, LARGEUR_TERRAIN - 0.91):
        cv2.line(img, _px(0, y), _px(x_fin_droit, y), COULEUR_LIGNES, 2)
    angles = np.linspace(-np.arcsin((LARGEUR_TERRAIN / 2 - 0.91) / 7.24),
                         np.arcsin((LARGEUR_TERRAIN / 2 - 0.91) / 7.24), 60)
    arc = [_px(POSITION_PANIER[0] + 7.24 * np.cos(a), POSITION_PANIER[1] + 7.24 * np.sin(a)) for a in angles]
    cv2.polylines(img, [np.array(arc, dtype=np.int32)], False, COULEUR_LIGNES, 2)
    return img


def sans_accents(texte):
    """« González » -> « Gonzalez » : les polices d'OpenCV n'ont pas les lettres accentuées."""
    return unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()


def etiquette(resultat, joueur, numeros):
    """« #9 White » (reconnu), « 4 #35 » (numéro lu, absent de l'effectif) ou « 4 » (id du suivi)."""
    reconnu = resultat.identites.get(joueur)
    if reconnu is not None:
        return f"#{reconnu.numero} {sans_accents(reconnu.nom)}"
    lu = numeros.get(joueur) if numeros else None
    return f"{joueur} #{lu.numero}" if lu is not None else str(joueur)


def dessiner_vue_rebond(resultat, noms_equipes, numeros=None):
    """Image du demi-terrain avec les joueurs placés, les cercles de 1 m et 2 m et la valeur du rebond.

    numeros : {id du suivi: NumeroLu} pour afficher les numéros lus (facultatif).
    """
    img = _fond_terrain()
    rebond = resultat.rebond
    centre = resultat.positions[rebond.joueur]
    for rayon in (RAYON_ADVERSAIRES_1M, RAYON_ADVERSAIRES_2M):
        cv2.circle(img, _px(*centre), int(rayon * ECHELLE), COULEUR_EQUIPE_REBONDEUR, 1)

    for joueur, (x, y) in resultat.positions.items():
        couleur = COULEUR_EQUIPE_REBONDEUR if resultat.equipes[joueur] == rebond.equipe else COULEUR_ADVERSAIRES
        rayon = 11 if joueur == rebond.joueur else 8
        cv2.circle(img, _px(x, y), rayon, couleur, cv2.FILLED)
        if joueur == rebond.joueur:
            cv2.circle(img, _px(x, y), rayon + 4, (0, 0, 0), 2)
        cx, cy = _px(x, y)
        nom = etiquette(resultat, joueur, numeros)
        if joueur in resultat.contestataires:  # main près du ballon : compte comme à moins de 1 m
            cv2.circle(img, (cx, cy), rayon + 4, couleur, 2)
            nom += " (conteste)"
        cv2.putText(img, nom, (cx + 12, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    couleur, 2)

    genre = {True: "offensif", False: "defensif", None: "type inconnu"}[rebond.offensif]
    equipe = noms_equipes[rebond.equipe - 1]
    y_texte = int(2 * MARGE + LONGUEUR_TERRAIN * ECHELLE) + 5
    lignes = [
        f"Rebond {genre} (frame {rebond.frame}) : {etiquette(resultat, rebond.joueur, numeros)}, {equipe}",
        f"Valeur du rebond : {resultat.valeur:.3f}   (bleu : {equipe}, rouge : adversaires)",
    ]
    for k, texte in enumerate(lignes):
        cv2.putText(img, texte, (MARGE, y_texte + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return img
