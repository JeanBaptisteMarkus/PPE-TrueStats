"""Mise en forme des résultats dans le terminal : titres, champs alignés et tableaux (texte simple)."""

LARGEUR = 78
LARGEUR_LIBELLE = 24


def titre(texte):
    print(f"\n{'=' * LARGEUR}\n{texte}\n{'=' * LARGEUR}")


def section(texte):
    print(f"\n{texte}\n{'-' * len(texte)}")


def champ(libelle, valeur):
    print(f"  {libelle:<{LARGEUR_LIBELLE}}: {valeur}")


def attention(texte):
    print(f"  ATTENTION : {texte}")


def tableau(entetes, lignes):
    """Tableau aligné ; `lignes` : listes de valeurs, une par colonne."""
    lignes = [[str(v) for v in ligne] for ligne in lignes]
    largeurs = [max(len(v) for v in colonne) for colonne in zip(entetes, *lignes)]
    for ligne in (entetes, ["-" * l for l in largeurs], *lignes):
        print("  " + "  ".join(v.ljust(l) for v, l in zip(ligne, largeurs)).rstrip())


def plages(nombres):
    """[1, 2, 3, 7] -> « 1 à 3, 7 »."""
    groupes = []
    for n in sorted(nombres):
        if groupes and n == groupes[-1][1] + 1:
            groupes[-1][1] = n
        else:
            groupes.append([n, n])
    return ", ".join(str(a) if a == b else f"{a} à {b}" for a, b in groupes)


def instant(frame, fps):
    """« image 215 (3.6 s) »"""
    return f"image {frame} ({frame / fps:.1f} s)"
