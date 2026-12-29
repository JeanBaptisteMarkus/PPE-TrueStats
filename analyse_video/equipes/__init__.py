"""Attribution des joueurs à leur équipe, sans modèle propre à un match."""
from .couleur_maillot import EquipesParCouleur, couleur_maillot, kmeans_pondere
from .echanges import couper_suivis_echanges
from .torse import equipe_au_torse, equipes_a_corriger, frame_echange, separer_suivi
