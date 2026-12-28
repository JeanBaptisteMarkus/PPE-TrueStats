"""Effectif d'un match : numéro de maillot -> joueur (nom, taille, moyenne de rebonds).

Fichier CSV, mêmes colonnes que data/joueurs_nba.csv plus le numéro :
    Equipe,Numero,Nom,Prenom,Taille,AverageRebond
- Equipe : abréviation NBA (BOS, MIL...) ou nom (« Celtics ») ; elle est rapprochée des
  noms donnés avec --equipes ;
- Taille (cm) et AverageRebond peuvent rester vides : on prend alors la moyenne NBA.

Les effectifs changent d'une saison à l'autre (transferts, numéros) : il faut un fichier
par match, vérifié sur la feuille de match officielle.
"""
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ..tableau import code_equipe

COLONNES = ("Equipe", "Numero", "Nom", "Prenom", "Taille", "AverageRebond")


@dataclass
class JoueurEffectif:
    equipe: str
    numero: str
    nom: str
    prenom: str
    taille: Optional[float] = None    # cm
    rebonds: Optional[float] = None   # rebonds par match

    @property
    def nom_complet(self):
        return f"{self.prenom} {self.nom}".strip()


def normaliser_numero(numero):
    """« 09 » -> « 9 » ; « 00 » reste « 00 » (numéro distinct de « 0 » en NBA)."""
    texte = str(numero).strip()
    if texte == "00" or not texte.isdigit():
        return texte
    return str(int(texte))


def charger_effectif(fichier):
    df = pd.read_csv(fichier, dtype={"Numero": str})
    manquantes = [c for c in COLONNES if c not in df.columns]
    if manquantes:
        raise ValueError(f"{fichier} : colonnes manquantes {manquantes} (attendu : {', '.join(COLONNES)})")
    joueurs = []
    for _, ligne in df.iterrows():
        if pd.isna(ligne["Numero"]) or not str(ligne["Numero"]).strip():
            continue  # numéro inconnu : le joueur ne peut pas être reconnu
        joueurs.append(JoueurEffectif(
            equipe=str(ligne["Equipe"]).strip(),
            numero=normaliser_numero(ligne["Numero"]),
            nom=str(ligne["Nom"]).strip(),
            prenom="" if pd.isna(ligne["Prenom"]) else str(ligne["Prenom"]).strip(),
            taille=None if pd.isna(ligne["Taille"]) else float(ligne["Taille"]),
            rebonds=None if pd.isna(ligne["AverageRebond"]) else float(ligne["AverageRebond"]),
        ))
    return joueurs


def meme_equipe(a, b):
    code_a, code_b = code_equipe(a), code_equipe(b)
    if code_a is not None and code_b is not None:
        return code_a == code_b
    return a.strip().lower() == b.strip().lower()


def effectif_par_equipe(joueurs, noms_equipes):
    """{1: {numéro: JoueurEffectif}, 2: {...}} : équipes du fichier rapprochées de --equipes."""
    return {
        k: {j.numero: j for j in joueurs if meme_equipe(j.equipe, nom)}
        for k, nom in enumerate(noms_equipes, start=1)
    }


def identifier(numeros, equipes, effectifs):
    """{id du suivi: JoueurEffectif} : numéro lu cherché dans l'effectif de l'équipe du joueur.

    numeros : {id: NumeroLu} ; equipes : {id: 1 ou 2}.
    """
    identites = {}
    for i, lu in numeros.items():
        joueur = effectifs.get(equipes.get(i), {}).get(normaliser_numero(lu.numero))
        if joueur is not None:
            identites[i] = joueur
    return identites
