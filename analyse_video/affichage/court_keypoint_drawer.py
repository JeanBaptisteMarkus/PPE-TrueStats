import cv2


class CourtKeypointDrawer:
    """Dessine les repères du terrain : un point et son numéro (toujours le même point du terrain)."""

    def __init__(self, couleur=(255, 120, 0), rayon=6):
        self.couleur = couleur  # BGR
        self.rayon = rayon

    def draw(self, frames, court_keypoints):
        output_frames = []
        for i, frame in enumerate(frames):
            frame = frame.copy()
            for kp in court_keypoints[i] if i < len(court_keypoints) else []:
                centre = (int(kp["x"]), int(kp["y"]))
                cv2.circle(frame, centre, self.rayon, self.couleur, cv2.FILLED)
                cv2.circle(frame, centre, self.rayon, (0, 0, 0), 1)
                cv2.putText(frame, str(kp.get("indice", "")), (centre[0] + 8, centre[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.couleur, 2)
            output_frames.append(frame)
        return output_frames
