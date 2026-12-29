"""Identification des joueurs : numéro de maillot lu dans la vidéo + effectif du match."""
from .effectif import JoueurEffectif, charger_effectif, effectif_par_equipe, normaliser_numero
from .numeros import LecteurNumeros, NumeroLu, equipe_du_numero, lectures_autour, numero_du_joueur

__all__ = ["JoueurEffectif", "LecteurNumeros", "NumeroLu", "charger_effectif", "effectif_par_equipe",
           "equipe_du_numero", "lectures_autour", "normaliser_numero", "numero_du_joueur"]
