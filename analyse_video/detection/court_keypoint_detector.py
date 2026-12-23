"""Repères du terrain : un modèle YOLO de pose détecte le terrain et place ses repères.

Le modèle (`models/court_keypoint.pt`, voir entrainement/kaggle/kaggle_reperes_terrain.py)
a une seule classe, `court`, et 22 repères numérotés (coins, raquette...) : leur numéro est
toujours le même point du terrain, ce qui permettra de calculer une homographie image -> terrain.
"""
from ultralytics import YOLO

from .. import config
from ..utils.stub_utils import read_stub, save_stub


def reperes_depuis_pose(xy, confiances, seuil):
    """Repères d'un terrain détecté, sans ceux dont la confiance est sous `seuil`.

    `xy` : liste de (x, y) en pixels, un par repère ; `confiances` : liste de même longueur.
    Un repère hors champ revient en (0, 0) dans YOLO : on l'écarte aussi.
    """
    reperes = []
    for indice, ((x, y), confiance) in enumerate(zip(xy, confiances)):
        if confiance < seuil or (x == 0 and y == 0):
            continue
        reperes.append({
            "indice": indice,
            "x": float(x),
            "y": float(y),
            "confidence": float(confiance),
            "name": f"repere_{indice}",
            "estimated": False,
        })
    return reperes


class CourtKeypointDetector:

    def __init__(self, model_path):
        self.model = YOLO(model_path)
        if self.model.task != "pose":
            raise ValueError(f"{model_path} n'est pas un modèle de pose (tâche « {self.model.task} ») : "
                             "réentraînez-le avec entrainement/kaggle/kaggle_reperes_terrain.py")

    def detecter_frame(self, frame, conf_threshold, seuil_repere):
        """Repères du terrain le plus sûr de la frame (liste vide si aucun terrain)."""
        r = self.model(frame, conf=conf_threshold, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            return []
        meilleur = int(r.boxes.conf.argmax())
        xy = r.keypoints.xy[meilleur].cpu().tolist()
        if r.keypoints.conf is not None:
            confiances = r.keypoints.conf[meilleur].cpu().tolist()
        else:  # modèle sans visibilité des repères : confiance de la détection du terrain
            confiances = [float(r.boxes.conf[meilleur])] * len(xy)
        return reperes_depuis_pose(xy, confiances, seuil_repere)

    def get_court_keypoints(self, frames, read_from_stub=False, stub_path=None, conf_threshold=0.1,
                            seuil_repere=config.SEUIL_CONFIANCE_REPERES):
        """Une liste de repères par frame (voir `reperes_depuis_pose` pour leur format)."""
        court_keypoints = read_stub(read_from_stub, stub_path)
        if court_keypoints is not None and len(court_keypoints) == len(frames):
            print(f"✓ Repères du terrain chargés depuis le stub : {len(court_keypoints)} frames")
            return court_keypoints

        court_keypoints = [self.detecter_frame(frame, conf_threshold, seuil_repere) for frame in frames]

        if stub_path:
            save_stub(stub_path, court_keypoints)
        return court_keypoints
