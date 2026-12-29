"""Boîtes des joueurs, des arbitres et du ballon trouvées par un modèle YOLO, en un seul passage."""
import numpy as np
from ultralytics import YOLO

from ..utils.stub_utils import read_stub, save_stub

CONFIANCE_MIN = 0.5
TAILLE_LOT = 20


class DetecteurObjets:
    def __init__(self, model_path, classes):
        self.model = YOLO(model_path)
        self.classes = classes
        absentes = set(classes) - set(self.model.names.values())
        if absentes:
            raise ValueError(f"{model_path} : classes absentes du modèle : {', '.join(sorted(absentes))}")

    def detecter(self, frames, read_from_stub=False, stub_path=None):
        """Une entrée par frame : {classe: tableau N x 5 (x1, y1, x2, y2, confiance)}."""
        objets = read_stub(read_from_stub, stub_path)
        if objets is not None and len(objets) == len(frames):
            return objets
        numeros = {nom: k for k, nom in self.model.names.items()}
        objets = []
        for i in range(0, len(frames), TAILLE_LOT):
            for r in self.model.predict(frames[i:i + TAILLE_LOT], conf=CONFIANCE_MIN, verbose=False):
                boites = np.column_stack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()])
                classes = r.boxes.cls.cpu().numpy()
                objets.append({nom: boites[classes == numeros[nom]] for nom in self.classes})
        save_stub(stub_path, objets)
        return objets

    def candidats(self, frames, indices, classe, confiance_min, tailles, read_from_stub=False, stub_path=None):
        """{frame: tableau N x 5} : toutes les détections de `classe`, même peu sûres, à plusieurs tailles d'image."""
        indices = list(indices)
        trouves = read_stub(read_from_stub, stub_path)
        if trouves is not None and list(trouves) == indices:
            return trouves
        numero = next(k for k, nom in self.model.names.items() if nom == classe)
        trouves = {}
        for f in indices:
            boites = [self.model.predict(frames[f], conf=confiance_min, imgsz=taille, classes=[numero],
                                         verbose=False)[0].boxes.data.cpu().numpy()[:, :5] for taille in tailles]
            trouves[f] = np.concatenate(boites)
        save_stub(stub_path, trouves)
        return trouves
