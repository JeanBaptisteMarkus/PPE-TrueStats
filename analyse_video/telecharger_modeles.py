"""Télécharge les modèles utilisés : `python -m analyse_video.telecharger_modeles`.

Chaque fichier est d'abord cherché dans la Release « modeles-v1 » de notre dépôt GitHub (notre copie : elle
reste disponible si un auteur retire la sienne), puis chez son auteur :
- basketball_analysis (AGPL-3.0) : https://github.com/ROBERT-ADDO-ASANTE-DARKO/basketball_analysis
- modèle de pose d'Ultralytics (AGPL-3.0) : https://github.com/ultralytics/assets
- PARSeq (Apache-2.0) : https://github.com/baudm/parseq

Les versions sont figées et chaque fichier est vérifié par son empreinte SHA-256 : un fichier .pt peut
exécuter du code à son chargement, on n'accepte donc que ceux déjà contrôlés.
"""
import hashlib
import io
import shutil
import urllib.request
import zipfile

from . import config

NOTRE_COPIE = "https://github.com/JeanBaptisteMarkus/PPE-TrueStats/releases/download/modeles-v1/"
BASKETBALL_ANALYSIS = ("https://raw.githubusercontent.com/ROBERT-ADDO-ASANTE-DARKO/basketball_analysis/"
                       "7d9d2e49673465df8f480242110855a3095167a5/models/")
ULTRALYTICS = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
PARSEQ = "https://github.com/baudm/parseq/releases/download/v1.0.0/"

# fichier -> (dossier de l'auteur, empreinte SHA-256)
MODELES = {
    config.MODELE_OBJETS: (BASKETBALL_ANALYSIS, "b34e35c45bf3f56be6e36826c2b4de90eaef209f608dbff7a09caf78a9d74525"),
    config.MODELE_TERRAIN: (BASKETBALL_ANALYSIS, "f1440d9196bd2fbabe026c3becd1278cde756c1b160d7cb52d097ce6cea64c97"),
    config.MODELE_NUMEROS: (BASKETBALL_ANALYSIS, "87d5e08ddeeccbd66bf5a7873fca6490de44919ed05206c341d3fa799d92c5f5"),
    config.MODELE_POSE: (ULTRALYTICS, "29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2"),
    config.MODELE_PARSEQ: (PARSEQ, "bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00"),
}
# Code de PARSeq (commit 1902db0, sans les images de démonstration), pour charger le modèle sans réseau
CODE_PARSEQ = "parseq-code.zip"
EMPREINTE_CODE_PARSEQ = "e79066f8aa159614103764d0879fb66b973326605b5a22c9b402a1469d666423"


def empreinte(contenu):
    return hashlib.sha256(contenu).hexdigest()


def lire_url(url):
    with urllib.request.urlopen(url, timeout=120) as reponse:
        return reponse.read()


def recuperer(nom, attendue, dossiers):
    """Contenu du fichier `nom`, depuis le premier des `dossiers` (URL) qui donne la bonne empreinte."""
    echecs = []
    for dossier in dossiers:
        try:
            contenu = lire_url(dossier + nom)
        except OSError as erreur:  # réseau coupé, fichier retiré...
            echecs.append(f"{dossier + nom} : {erreur}")
            continue
        if empreinte(contenu) == attendue:
            return contenu
        echecs.append(f"{dossier + nom} : empreinte inattendue, fichier refusé")
    raise RuntimeError(f"{nom} n'a pas pu être téléchargé.\n  " + "\n  ".join(echecs))


def telecharger():
    for fichier, (auteur, attendue) in MODELES.items():
        if fichier.exists() and empreinte(fichier.read_bytes()) == attendue:
            print(f"{fichier.name} déjà présent")
            continue
        print(f"Téléchargement de {fichier.name}...")
        contenu = recuperer(fichier.name, attendue, (NOTRE_COPIE, auteur))
        fichier.parent.mkdir(parents=True, exist_ok=True)
        fichier.write_bytes(contenu)
        print(f"{fichier}")
    telecharger_code_parseq()


def telecharger_code_parseq():
    """Range le code de PARSeq dans models/parseq/. S'il manque, l'analyse le prendra chez son auteur."""
    dossier = config.DOSSIER_CODE_PARSEQ
    version = dossier / "empreinte.txt"  # écrit en dernier : le dossier est complet
    if version.exists() and version.read_text() == EMPREINTE_CODE_PARSEQ:
        print("Code de PARSeq déjà présent")
        return
    print("Téléchargement du code de PARSeq...")
    try:
        contenu = recuperer(CODE_PARSEQ, EMPREINTE_CODE_PARSEQ, (NOTRE_COPIE,))
    except RuntimeError as erreur:
        print(f"{erreur}\nLa première analyse le téléchargera chez son auteur.")
        return
    shutil.rmtree(dossier, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(contenu)) as archive:
        archive.extractall(dossier)
    version.write_text(EMPREINTE_CODE_PARSEQ)
    print(f"{dossier}")


if __name__ == "__main__":
    telecharger()
