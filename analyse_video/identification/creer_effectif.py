"""Crée l'effectif d'un match depuis les statistiques officielles de NBA.com (sans clé) :

    python -m analyse_video.identification.creer_effectif --equipes MIL BOS --saison 2025-26

Le fichier obtenu se donne ensuite à `python -m analyse_video --effectif <fichier>`.

Limite : NBA.com donne l'effectif actuel (ou de fin de saison). Un joueur parti en cours de
saison n'y est pas ; ajoutez-le à la main si besoin.
"""
import argparse

import pandas as pd

from .. import config
from ..tableau import code_equipe
from .effectif import COLONNES

DELAI_S = 30


def taille_cm(taille):
    """« 6-11 » (pieds-pouces) -> 211."""
    pieds, pouces = str(taille).split("-")
    return round((int(pieds) * 12 + int(pouces)) * 2.54)


def lignes_effectif(code, effectif, stats):
    """Lignes du CSV à partir des tableaux de NBA.com (effectif d'une équipe, moyennes par match)."""
    rebonds = dict(zip(stats["PLAYER_ID"], stats["REB"]))
    lignes = []
    for _, j in effectif.iterrows():
        prenom, _, nom = j["PLAYER"].partition(" ")
        lignes.append((code, j["NUM"], nom or prenom, prenom if nom else "", taille_cm(j["HEIGHT"]),
                       rebonds.get(j["PLAYER_ID"])))
    return lignes


def telecharger_effectif(equipes, saison):
    from nba_api.stats.endpoints import commonteamroster, leaguedashplayerstats
    from nba_api.stats.static import teams

    stats = leaguedashplayerstats.LeagueDashPlayerStats(
        season=saison, per_mode_detailed="PerGame", timeout=DELAI_S).get_data_frames()[0]
    lignes = []
    for nom in equipes:
        code = code_equipe(nom)
        equipe = teams.find_team_by_abbreviation(code) if code else None
        if equipe is None:
            raise ValueError(f"équipe inconnue : {nom}")
        effectif = commonteamroster.CommonTeamRoster(
            team_id=equipe["id"], season=saison, timeout=DELAI_S).get_data_frames()[0]
        lignes += lignes_effectif(code, effectif, stats)
    return pd.DataFrame(lignes, columns=COLONNES)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--equipes", nargs=2, required=True, metavar=("EQUIPE_1", "EQUIPE_2"))
    parser.add_argument("--saison", required=True, help="par exemple 2025-26")
    args = parser.parse_args()
    df = telecharger_effectif(args.equipes, args.saison)
    codes = "_".join(code_equipe(e).lower() for e in args.equipes)
    fichier = config.RACINE_PROJET / "data" / "effectifs" / f"{codes}_{args.saison}.csv"
    fichier.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(fichier, index=False)
    print(df.to_string(index=False))
    print(f"{len(df)} joueurs : {fichier}")


if __name__ == "__main__":
    main()
