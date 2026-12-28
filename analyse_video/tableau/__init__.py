"""Score et temps restant lus sur le tableau de score de la retransmission."""
from .lecteur import LecteurTableau, creer_ocr
from .texte import LectureTableau, code_equipe, lire_jetons, scores_par_equipe

__all__ = ["LecteurTableau", "creer_ocr", "LectureTableau", "code_equipe", "lire_jetons", "scores_par_equipe"]
