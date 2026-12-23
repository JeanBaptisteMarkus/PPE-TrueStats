"""Géométrie du terrain : pixels -> mètres (homographie) et valeur des rebonds de la vidéo.

Ce sous-package dépend d'OpenCV et de numpy, pas de YOLO.
"""
from .camera import SuiviCamera
from .rebond import ValeurRebond, evaluer_rebond, frame_prise, moyennes_joueurs
from .terrain import REPERES_TERRAIN, homographie, vers_terrain
