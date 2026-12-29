"""Téléchargement des modèles : notre copie d'abord, puis l'auteur, avec vérification de l'empreinte."""
import io
import zipfile

import pytest

from analyse_video import config
from analyse_video import telecharger_modeles as tm


def faux_reseau(monkeypatch, fichiers):
    """Remplace le réseau par {url: contenu} ; retourne la liste des URL demandées."""
    demandes = []

    def lire(url):
        demandes.append(url)
        if url not in fichiers:
            raise OSError("404")
        return fichiers[url]

    monkeypatch.setattr(tm, "lire_url", lire)
    return demandes


def test_notre_copie_d_abord(monkeypatch):
    demandes = faux_reseau(monkeypatch, {"nous/m.pt": b"bon", "auteur/m.pt": b"bon"})
    assert tm.recuperer("m.pt", tm.empreinte(b"bon"), ("nous/", "auteur/")) == b"bon"
    assert demandes == ["nous/m.pt"]


@pytest.mark.parametrize("notre_copie", [{}, {"nous/m.pt": b"abime"}])
def test_auteur_si_notre_copie_manque_ou_est_abimee(monkeypatch, notre_copie):
    faux_reseau(monkeypatch, {**notre_copie, "auteur/m.pt": b"bon"})
    assert tm.recuperer("m.pt", tm.empreinte(b"bon"), ("nous/", "auteur/")) == b"bon"


def test_empreinte_inattendue_refusee_partout(monkeypatch):
    faux_reseau(monkeypatch, {"nous/m.pt": b"abime", "auteur/m.pt": b"autre"})
    with pytest.raises(RuntimeError, match="empreinte inattendue"):
        tm.recuperer("m.pt", tm.empreinte(b"bon"), ("nous/", "auteur/"))


def test_code_parseq_range_une_seule_fois(monkeypatch, tmp_path):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("hubconf.py", "x = 1")
    contenu = archive.getvalue()
    monkeypatch.setattr(config, "DOSSIER_CODE_PARSEQ", tmp_path / "parseq")
    monkeypatch.setattr(tm, "EMPREINTE_CODE_PARSEQ", tm.empreinte(contenu))
    demandes = faux_reseau(monkeypatch, {tm.NOTRE_COPIE + tm.CODE_PARSEQ: contenu})
    tm.telecharger_code_parseq()
    tm.telecharger_code_parseq()
    assert (tmp_path / "parseq" / "hubconf.py").read_text() == "x = 1" and len(demandes) == 1


def test_code_parseq_absent_ne_bloque_pas(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DOSSIER_CODE_PARSEQ", tmp_path / "parseq")
    faux_reseau(monkeypatch, {})
    tm.telecharger_code_parseq()
    assert not (tmp_path / "parseq").exists()
