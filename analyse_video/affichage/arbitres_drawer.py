import cv2

from .formes import draw_ellipse


class ArbitresDrawer:
    """Dessine les arbitres suivis, sans les confondre avec les joueurs."""

    def __init__(self, couleur=(0, 215, 255)):
        self.couleur = couleur  # BGR

    def draw(self, frames, arbitres):
        sortie = []
        for frame, presents in zip(frames, arbitres):
            frame = frame.copy()
            for info in presents.values():
                x1, _, x2, y2 = (int(v) for v in info["bbox"])
                draw_ellipse(frame, info["bbox"], self.couleur)
                cv2.putText(frame, "ARB", ((x1 + x2) // 2 - 16, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            self.couleur, 2)
            sortie.append(frame)
        return sortie
