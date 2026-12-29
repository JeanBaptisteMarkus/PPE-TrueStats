"""Squelettes des joueurs (modèle de pose), calculés seulement sur les frames demandées."""
from ultralytics import YOLO

from ..utils.stub_utils import read_stub, save_stub

CONFIANCE_MIN = 0.2  # un joueur à moitié caché a un score faible


class PoseJoueurs:
    def __init__(self, model_path, video_frames, read_from_stub=False, stub_path=None):
        self.model_path, self.frames, self.stub_path = model_path, video_frames, stub_path
        self.model = None
        self.poses = read_stub(read_from_stub, stub_path) or {}

    def __call__(self, f):
        """(boîtes N x 6, squelettes N x 17 x 3 (x, y, confiance)) des personnes de la frame `f`."""
        if f not in self.poses:
            self.model = self.model or YOLO(self.model_path)
            r = self.model.predict(self.frames[f], imgsz=self.frames[f].shape[1], conf=CONFIANCE_MIN,
                                   verbose=False)[0]
            self.poses[f] = (r.boxes.data.cpu().numpy(), r.keypoints.data.cpu().numpy())
            save_stub(self.stub_path, self.poses)
        return self.poses[f]
