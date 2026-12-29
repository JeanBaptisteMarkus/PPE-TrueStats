"""Télécharge les modèles publics utilisés : `python -m analyse_video.telecharger_modeles`.

Sources (licence AGPL-3.0) : https://github.com/ROBERT-ADDO-ASANTE-DARKO/basketball_analysis et le
modèle de pose d'Ultralytics. Les versions sont figées et chaque fichier est vérifié par son empreinte SHA-256 : un
fichier .pt peut exécuter du code à son chargement, on n'accepte donc que ceux déjà contrôlés.
"""
import hashlib
import urllib.request

from . import config

COMMIT = "7d9d2e49673465df8f480242110855a3095167a5"
URL = "https://raw.githubusercontent.com/ROBERT-ADDO-ASANTE-DARKO/basketball_analysis/{commit}/models/{nom}"
URL_POSE = "https://github.com/ultralytics/assets/releases/download/v8.4.0/{nom}"
EMPREINTES = {
    config.MODELE_OBJETS: "b34e35c45bf3f56be6e36826c2b4de90eaef209f608dbff7a09caf78a9d74525",
    config.MODELE_TERRAIN: "f1440d9196bd2fbabe026c3becd1278cde756c1b160d7cb52d097ce6cea64c97",
    config.MODELE_NUMEROS: "87d5e08ddeeccbd66bf5a7873fca6490de44919ed05206c341d3fa799d92c5f5",
    config.MODELE_POSE: "29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2",
}


def empreinte(contenu):
    return hashlib.sha256(contenu).hexdigest()


def telecharger():
    for fichier, attendue in EMPREINTES.items():
        if fichier.exists() and empreinte(fichier.read_bytes()) == attendue:
            print(f"{fichier.name} déjà présent")
            continue
        print(f"Téléchargement de {fichier.name}...")
        url = URL_POSE if fichier == config.MODELE_POSE else URL
        with urllib.request.urlopen(url.format(commit=COMMIT, nom=fichier.name), timeout=120) as reponse:
            contenu = reponse.read()
        if empreinte(contenu) != attendue:
            raise ValueError(f"{fichier.name} : empreinte inattendue, fichier refusé")
        fichier.parent.mkdir(parents=True, exist_ok=True)
        fichier.write_bytes(contenu)
        print(f"{fichier}")


if __name__ == "__main__":
    telecharger()
