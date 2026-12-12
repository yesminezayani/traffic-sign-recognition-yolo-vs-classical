"""BF2 - Pretraitement (partage avec l'Approche 1)."""
import cv2

MIN_LONG_SIDE = 960     # une petite video est agrandie jusqu'a ce cote
MAX_LONG_SIDE = 1280    # une grande video (HD/4K) est reduite jusqu'a ce cote


def resize_for_detection(frame):
    """Redimensionne SANS deformer le ratio : le plus grand cote est ramene
    dans [MIN_LONG_SIDE, MAX_LONG_SIDE]. Les seuils de classical.py sont des
    fractions de la surface de l'image, donc valables pour toute resolution."""
    h, w = frame.shape[:2]
    long_side = max(h, w)
    target = min(max(long_side, MIN_LONG_SIDE), MAX_LONG_SIDE)
    if target == long_side:
        return frame
    s = target / long_side
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(frame, (round(w * s), round(h * s)), interpolation=interp)


def preprocess(frame):
    """Flou gaussien 3x3 + CLAHE sur le canal L (espace LAB)."""
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
