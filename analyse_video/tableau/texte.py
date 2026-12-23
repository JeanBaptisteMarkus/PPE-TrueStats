"""Interprétation du texte lu sur le tableau de score d'une retransmission (sans OCR ici).

Le lecteur (lecteur.py) fournit des « jetons » : un texte et sa boîte dans l'image. On y
cherche :
- la période et le chronomètre du match, côte à côte (« 4TH 7:56 », « 1ST7:38:16 »,
  « 4th :05.6 », « Q4 12.2 »...) : c'est ce qui repère le tableau dans l'image ;
- les deux scores, sur la ligne du chronomètre : ce sont les nombres écrits le plus gros.
  Les bilans « 40-20 », le temps de possession « :06 » ou « 4.4 » et les fractions « 1/5 »
  sont écartés. Si une statistique affichée à côté (« 15 OFFENSIVE REBOUNDS 7 ») est presque
  aussi grosse, on garde les deux nombres situés du même côté du chronomètre, puis, s'il en
  reste trop (logo lu comme un « 0 »), ceux précédés d'un label (« DET 115 »).

Fonctionne avec plusieurs mises en page (scores à gauche ou à droite du chronomètre, sur
une ligne ou sur deux) sans connaître la chaîne de télévision. Si les scores ne sont pas
lisibles (un score d'un seul chiffre échappe parfois à l'OCR), on garde le temps.
"""
import re
from collections import Counter
from dataclasses import dataclass
from statistics import median
from typing import Optional

DUREE_PERIODE = 720           # s : quart-temps NBA (seule la dernière minute du match compte pour le bonus clutch)
MARGE_LIGNE = 1.5             # demi-hauteur de la bande des scores, en hauteurs du chronomètre
RATIO_HAUTEUR_SCORES = 0.75   # un score fait au moins 75 % de la hauteur du plus grand nombre de la ligne
SCORE_MAX = 199
DISTANCE_LABEL = 3.0          # label d'un score : texte à moins de 3 hauteurs de chiffre à sa gauche

PERIODE = r"(?:(?P<num>[1-4])\s?(?:ST|ND|RD|TH)|Q\s?(?P<q>[1-4])|(?<![A-Z0-9])(?P<ot>\d?OT)(?![A-Z]))"
HORLOGE = r"(?:(?P<min>\d{1,2}):(?P<sec>[0-5]\d)(?:\.\d)?(?!\d)|:?(?P<sec2>[0-5]?\d)\.(?P<dix>\d)(?!\d))"
RE_PERIODE_HORLOGE = (re.compile(PERIODE + r"\s*" + HORLOGE), re.compile(HORLOGE + r"\s*" + PERIODE))
RE_MOT = re.compile(r"\d?OT(?![A-Z])|[A-Z]+|[0-9:.\-/]+")   # « 115DEN114 » -> 115, DEN, 114 ; « 2OT » reste entier
RE_SCORE = re.compile(r"\d{1,3}")

# Abréviations des équipes NBA (et variantes des chaînes) -> noms reconnus dans --equipes
EQUIPES_NBA = {
    "ATL": ("ATLANTA", "HAWKS"), "BOS": ("BOSTON", "CELTICS"), "BKN": ("BRK", "BROOKLYN", "NETS"),
    "CHA": ("CHO", "CHARLOTTE", "HORNETS"), "CHI": ("CHICAGO", "BULLS"), "CLE": ("CLEVELAND", "CAVALIERS", "CAVS"),
    "DAL": ("DALLAS", "MAVERICKS", "MAVS"), "DEN": ("DENVER", "NUGGETS"), "DET": ("DETROIT", "PISTONS"),
    "GSW": ("GS", "GOLDEN STATE", "WARRIORS"), "HOU": ("HOUSTON", "ROCKETS"), "IND": ("INDIANA", "PACERS"),
    "LAC": ("CLIPPERS",), "LAL": ("LAKERS",), "MEM": ("MEMPHIS", "GRIZZLIES"), "MIA": ("MIAMI", "HEAT"),
    "MIL": ("MILWAUKEE", "BUCKS"), "MIN": ("MINNESOTA", "TIMBERWOLVES", "WOLVES"),
    "NOP": ("NO", "NOLA", "NEW ORLEANS", "PELICANS"), "NYK": ("NY", "NEW YORK", "KNICKS"),
    "OKC": ("OKLAHOMA CITY", "THUNDER"), "ORL": ("ORLANDO", "MAGIC"), "PHI": ("PHILADELPHIA", "76ERS", "SIXERS"),
    "PHX": ("PHO", "PHOENIX", "SUNS"), "POR": ("PORTLAND", "TRAIL BLAZERS", "BLAZERS"),
    "SAC": ("SACRAMENTO", "KINGS"), "SAS": ("SA", "SAN ANTONIO", "SPURS"), "TOR": ("TORONTO", "RAPTORS"),
    "UTA": ("UTAH", "JAZZ"), "WAS": ("WSH", "WASHINGTON", "WIZARDS"),
}


@dataclass
class Jeton:
    """Un morceau de texte lu par l'OCR et sa boîte (pixels)."""
    texte: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self):
        return (self.x1 + self.x2) / 2

    @property
    def cy(self):
        return (self.y1 + self.y2) / 2

    @property
    def h(self):
        return self.y2 - self.y1


@dataclass
class LectureTableau:
    """Ce qu'on a lu : période, chronomètre et, si lisibles, scores dans l'ordre d'affichage."""
    periode: int                     # 1 à 4, 5 et plus pour les prolongations
    chrono: float                    # secondes restantes dans la période
    ligne: tuple                     # (y1, y2) du chronomètre dans l'image
    scores: Optional[tuple] = None   # (premier affiché, second affiché) : à gauche / en haut d'abord
    labels: tuple = (None, None)     # texte affiché devant chaque score (« MIA », « 40-20 »...)

    @property
    def temps_restant(self):
        """Secondes restantes dans le match (prolongation : dans la prolongation)."""
        return int(self.chrono) + max(0, 4 - self.periode) * DUREE_PERIODE


def normaliser(texte):
    return texte.upper().strip()


def decouper(jetons):
    """Sépare lettres et nombres lus d'un bloc (« DET115 » -> « DET », « 115 ») ; boîtes au prorata des caractères."""
    mots = []
    for j in jetons:
        texte = normaliser(j.texte)
        largeur = (j.x2 - j.x1) / max(1, len(texte))
        for m in RE_MOT.finditer(texte):
            mots.append(Jeton(m.group(), j.x1 + m.start() * largeur, j.y1, j.x1 + m.end() * largeur, j.y2))
    return mots


def lignes(mots):
    """Regroupe les mots par ligne (recouvrement vertical), chaque ligne triée de gauche à droite."""
    groupes = []
    for j in sorted(mots, key=lambda j: j.cy):
        for g in groupes:
            y1, y2 = min(t.y1 for t in g), max(t.y2 for t in g)
            if y1 <= j.cy <= y2 or j.y1 <= (y1 + y2) / 2 <= j.y2:
                g.append(j)
                break
        else:
            groupes.append([j])
    return [sorted(g, key=lambda j: j.x1) for g in groupes]


def periode_et_chrono(ligne):
    """(période, secondes, mots utilisés) si la ligne contient période + chronomètre, sinon None."""
    texte, debuts = "", []
    for j in ligne:
        if texte:
            texte += " "
        debuts.append(len(texte))
        texte += j.texte
    for motif in RE_PERIODE_HORLOGE:
        m = motif.search(texte)
        if m is None:
            continue
        g = m.groupdict()
        if g["num"] or g["q"]:
            periode = int(g["num"] or g["q"])
        else:
            chiffres = re.sub(r"\D", "", g["ot"])
            periode = 4 + (int(chiffres) if chiffres else 1)
        chrono = int(g["min"]) * 60 + int(g["sec"]) if g["min"] else int(g["sec2"]) + int(g["dix"]) / 10
        utilises = [j for j, d in zip(ligne, debuts) if d < m.end() and d + len(j.texte) > m.start()]
        return periode, chrono, utilises
    return None


def label_de(nombre, proches, exclus):
    """Mot écrit juste à gauche d'un nombre (« MIA », « 40-20 »...), ou None."""
    a_gauche = [t for t in proches if nombre.x1 - DISTANCE_LABEL * nombre.h <= t.x2 <= nombre.x1 + 2
                and abs(t.cy - nombre.cy) < nombre.h and all(t is not e for e in exclus)]
    return max(a_gauche, key=lambda t: t.x2).texte if a_gauche else None


def scores_lus(mots, chrono):
    """Les deux scores près du chronomètre : [(n, label), (n, label)] dans l'ordre d'affichage, ou None."""
    cy = sum(j.cy for j in chrono) / len(chrono)
    h = max(j.h for j in chrono)
    gauche_chrono, droite_chrono = min(j.x1 for j in chrono), max(j.x2 for j in chrono)
    proches = [j for j in mots if j not in chrono and abs(j.cy - cy) <= MARGE_LIGNE * h]
    nombres = [j for j in proches if RE_SCORE.fullmatch(j.texte) and int(j.texte) <= SCORE_MAX]
    if not nombres:
        return None
    hauteur_max = max(j.h for j in nombres)
    grands = [j for j in nombres if j.h >= RATIO_HAUTEUR_SCORES * hauteur_max]
    if len(grands) > 2:
        # Une statistique presque aussi grosse : les deux scores sont du même côté du chronomètre
        cotes = [[j for j in grands if j.cx < gauche_chrono], [j for j in grands if j.cx > droite_chrono]]
        cotes = [c for c in cotes if len(c) >= 2]
        if len(cotes) != 1:
            return None
        grands = cotes[0]
    if len(grands) > 2:
        # Encore trop de nombres (logo lu comme un chiffre) : on garde ceux précédés d'un label
        etiquetes = [j for j in grands if label_de(j, proches, grands) is not None]
        distance = lambda j: min(abs(j.cx - gauche_chrono), abs(j.cx - droite_chrono))
        grands = etiquetes if len(etiquetes) == 2 else sorted(grands, key=distance)[:2]
    if len(grands) != 2:
        return None
    a, b = grands
    empiles = abs(a.cy - b.cy) > 0.5 * min(a.h, b.h)
    a, b = sorted((a, b), key=(lambda j: j.cy) if empiles else (lambda j: j.cx))
    return [(int(j.texte), label_de(j, proches, (a, b))) for j in (a, b)]


def lire_jetons(jetons):
    """LectureTableau à partir des jetons d'une image (ou d'une bande d'image), sinon None.

    Scores à None si la période et le chronomètre sont lus mais pas les scores.
    """
    mots = decouper(jetons)
    sans_scores = None
    for ligne in lignes(mots):
        trouve = periode_et_chrono(ligne)
        if trouve is None:
            continue
        periode, chrono, utilises = trouve
        lecture = LectureTableau(periode, chrono, (min(j.y1 for j in utilises), max(j.y2 for j in utilises)))
        scores = scores_lus(mots, utilises)
        if scores is None:
            sans_scores = sans_scores or lecture
            continue
        lecture.scores = (scores[0][0], scores[1][0])
        lecture.labels = (scores[0][1], scores[1][1])
        return lecture
    return sans_scores


def combiner(lectures):
    """Lecture retenue sur plusieurs frames : (LectureTableau, nombre de frames d'accord sur le score) ou None.

    Période : la plus fréquente ; chronomètre : médiane ; score : le plus fréquent parmi les
    frames où il est lu ; labels : les plus fréquents, position par position.
    """
    if not lectures:
        return None
    periode = Counter(l.periode for l in lectures).most_common(1)[0][0]
    chrono = median(l.chrono for l in lectures if l.periode == periode)
    resultat = LectureTableau(periode, chrono, lectures[0].ligne)
    avec_scores = [l for l in lectures if l.scores is not None]
    if not avec_scores:
        return resultat, 0
    resultat.scores, accord = Counter(l.scores for l in avec_scores).most_common(1)[0]
    retenues = [l for l in avec_scores if l.scores == resultat.scores]
    resultat.labels = tuple(
        next(iter(Counter(l.labels[k] for l in retenues if l.labels[k]).most_common(1)), (None,))[0]
        for k in (0, 1)
    )
    return resultat, accord


def code_equipe(texte):
    """Abréviation NBA reconnue dans un nom ou un label (« Heat », « MIA », « QRSA » -> SAS), sinon None."""
    if not texte:
        return None
    t = re.sub(r"[^A-Z0-9 ]", "", normaliser(texte)).strip()
    for code, noms in EQUIPES_NBA.items():
        if t == code or t in noms:
            return code
    # Label collé à un logo mal lu (« QRSA ») : on accepte une abréviation en fin de texte
    for code, noms in EQUIPES_NBA.items():
        if any(t.endswith(n) for n in (code, *noms) if " " not in n):
            return code
    return None


def scores_par_equipe(lecture, noms_equipes=None):
    """((score de l'équipe 1, score de l'équipe 2), méthode), ou None si les scores n'ont pas été lus.

    - « noms » : un nom de --equipes correspond à une équipe écrite sur le tableau ;
    - « convention » : sinon, on suit l'usage des retransmissions américaines : l'équipe qui
      reçoit est affichée en second, et elle porte en général le maillot clair (équipe 1).
    """
    if lecture.scores is None:
        return None
    premier, second = lecture.scores
    demandes = [code_equipe(nom) for nom in noms_equipes or ()]
    if len(demandes) == 2 and None not in demandes and demandes[0] != demandes[1]:
        # Un seul label reconnu suffit : l'autre score est celui de l'autre équipe
        for position, label in enumerate(lecture.labels):
            code = code_equipe(label)
            if code in demandes:
                equipe = demandes.index(code)  # 0 : équipe 1
                scores = [None, None]
                scores[equipe], scores[1 - equipe] = lecture.scores[position], lecture.scores[1 - position]
                return tuple(scores), "noms"
    return (second, premier), "convention"
