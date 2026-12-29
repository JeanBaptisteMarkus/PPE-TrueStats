"""Suivi des personnes (joueurs ou arbitres) d'une frame à l'autre avec ByteTrack."""
import warnings
from collections import Counter

import numpy as np
import supervision as sv


def suivre(boites_par_frame, min_frames=1):
    """Une entrée par frame : {id du suivi: {"bbox": [x1, y1, x2, y2]}}.

    boites_par_frame : un tableau N x 5 (x1, y1, x2, y2, confiance) par frame, d'une seule
    classe : un joueur ne peut donc pas hériter de l'id d'un arbitre ou du ballon.
    min_frames : les suivis plus courts sont écartés.
    """
    with warnings.catch_warnings():
        # Avertissement de fin de vie de sv.ByteTrack : la version de supervision est bornée dans requirements-video.txt
        warnings.simplefilter("ignore", FutureWarning)
        tracker = sv.ByteTrack()
    tracks = []
    for boites in boites_par_frame:
        boites = np.asarray(boites, dtype=np.float32).reshape(-1, 5)
        suivies = tracker.update_with_detections(sv.Detections(
            xyxy=boites[:, :4], confidence=boites[:, 4], class_id=np.zeros(len(boites), dtype=int)))
        tracks.append({int(i): {"bbox": b.tolist()} for b, i in zip(suivies.xyxy, suivies.tracker_id)})
    durees = Counter(i for frame in tracks for i in frame)
    return [{i: info for i, info in frame.items() if durees[i] >= min_frames} for frame in tracks]
