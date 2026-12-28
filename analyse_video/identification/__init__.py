"""Identification des joueurs : numéro de maillot lu dans la vidéo + effectif du match."""
from .effectif import JoueurEffectif, charger_effectif, effectif_par_equipe, identifier, normaliser_numero
from .numeros import NumeroLu, numeros_autour, numeros_des_joueurs

__all__ = ["JoueurEffectif", "NumeroLu", "charger_effectif", "effectif_par_equipe", "identifier",
           "normaliser_numero", "numeros_autour", "numeros_des_joueurs"]
