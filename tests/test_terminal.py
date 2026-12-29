"""Mise en forme des résultats dans le terminal."""
import re
from pathlib import Path

from analyse_video.affichage.terminal import instant, plages, tableau

RACINE = Path(__file__).resolve().parent.parent
SYMBOLES = re.compile("[\u2300-\u23ff\u2600-\u27bf\u2b00-\u2bff\ufe0f\U0001f000-\U0001faff]")


def test_plages_et_instant():
    assert plages([197, 198, 199, 205]) == "197 à 199, 205" and plages([]) == ""
    assert instant(215, 59.94) == "image 215 (3.6 s)"


def test_tableau_aligne(capsys):
    tableau(["Suivi", "Joueur"], [[1, "Jordan Walsh"], [13, "Hugo González"]])
    assert capsys.readouterr().out == ("  Suivi  Joueur\n  -----  -------------\n"
                                       "  1      Jordan Walsh\n  13     Hugo González\n")


def test_aucun_emoji_dans_le_code():
    fichiers = [f for d in ("analyse_video", "terrain_virtuel") for f in (RACINE / d).rglob("*.py")]
    assert fichiers and [f.name for f in fichiers if SYMBOLES.search(f.read_text(encoding="utf-8"))] == []
