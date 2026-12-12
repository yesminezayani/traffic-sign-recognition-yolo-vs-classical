"""Approche 2 - Vision classique (v3) : couleur -> contours -> FORME -> chiffres -> sens.

Par frame : segmentation HSV (rouge/bleu/jaune) -> contours -> enveloppe convexe
(ferme les anneaux casses) -> classification de forme (cercle/ellipse, triangle,
rectangle, octogone) -> lecture de la vitesse par chiffres templates (classique)
-> label. Le vote temporel est dans tracker.py.
Sortie : liste de {box, shape, color, label, speed, confidence}.
"""
import itertools

import cv2
import numpy as np

# --- Seuils HSV (a calibrer avec tune_hsv.py, qui affiche le bloc a copier) --
HSV_RANGES = {
    "rouge": [((0, 85, 55), (10, 255, 255)),
              ((172, 85, 55), (180, 255, 255))],
    "bleu":  [((100, 120, 50), (130, 255, 255))],
    "jaune": [((18, 100, 100), (35, 255, 255))],
}
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
VALID_SPEEDS = {"20", "30", "40", "50", "60", "70", "80", "90",
                "100", "110", "120", "130"}

# --- Filtres (tailles = fractions de la surface de l'image -> toute resolution)
MIN_AREA_FRAC = 0.0002      # aire minimale de l'enveloppe (panneau lointain)
MAX_AREA_FRAC = 0.06        # aire maximale (panneau tres proche)
MIN_SIDE_PX = 12            # cote minimal de la boite englobante
MIN_ASPECT, MAX_ASPECT = 0.5, 1.8   # largeur/hauteur de la boite
MIN_FILL = 0.10             # part de la forme qui a bien la couleur cible
MIN_OCTAGON_FILL = 0.60     # un STOP est PLEIN de rouge ; un anneau (fill ~0.5) est un cercle
MAX_CENTER_RED = 0.30       # un vrai panneau rouge a le CENTRE blanc ; une voiture rouge est rouge partout
MAX_RED_FILL = 0.85         # cercle/triangle rouge PLEIN = feu arriere, ballon, pas un panneau
IGNORE_BOTTOM = 0.0         # part du bas de l'image ignoree (0 = toute l'image)
RING_INNER_RATIO = 0.75     # diametre du disque blanc interieur / diametre du panneau

# --- Validation des trous (find_ring_holes) : un VRAI panneau rond a un
# interieur blanc circulaire, un anneau rouge vif et regulier. Une fenetre ou
# une zone claire sur facade rouge satisfait "trou clair entoure de rouge" ->
# ces seuils exigent des preuves de plus que la simple couleur environnante.
RING_HOLE_MIN_CIRC = 0.84        # circularite du contour du trou (mesure >=0.87 sur vrais panneaux)
RING_HOLE_MIN_ELL = 0.90         # part de l'aire expliquee par l'ellipse ajustee
RING_HOLE_MIN_AXIS = 0.60        # axe mineur/majeur de l'ellipse (perspective autorisee)
RING_HOLE_MAX_EXTENT = 0.88      # aire / aire du minAreaRect : ~0.79 ellipse, ~1.0 rectangle
RING_HOLE_MIN_VERTS = 7          # sommets a epsilon 2% : cercle/ellipse >=8, rectangle 4-6
RING_HOLE_MAX_BRIGHT = 0.90      # fraction de pixels "blancs" dans le trou : un panneau a
                                 # un symbole/chiffres sombres (~0.75-0.83), une vitre non
RING_VIVID_S = 170               # saturation min d'un rouge "panneau" (facade ternie ~167)
RING_VIVID_MIN = 0.5             # fraction min de l'anneau dans ce rouge vif (S>=170, V>=60)
RING_SECTORS = 12                # anneau decoupe en 12 secteurs angulaires
RING_SECTOR_MIN = 8              # secteurs sufficiently couverts de rouge pour valider
RING_SECTOR_FILL = 0.35          # couverture rouge min par secteur
RING_MAX_OFFSET = 0.30           # ecart max centre trou / centre anneau (fraction de min(bw,bh))

# --- Garde "contenu" pour le bleu : un vrai panneau bleu porte un symbole ou
# une bordure CLAIRE (S faible) a l'interieur ; un objet bleu sombre uni
# (pilier de caisse, facade, vitre fumee) n'en a pas. La fraction de pixels
# peu satures est invariant a la lumiere (S est un ratio) -> marche aussi la nuit.
BLUE_PALE_S = 100                # S HSV < 100 = pixel "clair" (blanc/gris)
BLUE_MIN_PALE = 0.05             # fraction min de pixels clairs dans la forme (mesure ~0.15 sur panneaux, ~0.00 sur objets sombres)
MAX_OCR_PER_FRAME = 2       # nb max de cercles rouges lus par OCR et par frame
OCR_REFRESH = 8             # frames entre 2 relectures d'un panneau deja lu (test_classical)
MIN_OCR_SIZE = 22           # taille minimale (px) d'un cercle pour tenter l'OCR

# combinaisons forme/couleur qui existent reellement (le reste = faux positif)
ALLOWED_SHAPES = {
    "rouge": {"cercle", "triangle", "octogone"},
    "bleu":  {"cercle", "rectangle"},
    "jaune": {"triangle", "rectangle"},
}

GENERIC_RED_CIRCLE = "Panneau rond rouge"   # lecture impossible : valeur inconnue
PROHIBITION = "Interdiction"                # panneau lu mais aucune vitesse trouvee

# --- Lecture de la valeur : chiffres par templates (vision classique, sans OCR)
OCR_AVAILABLE = True                        # toujours actif : pas de dependance externe
OCR_MESSAGE = "Lecteur de chiffres classique actif (template matching)"

DIGIT_W, DIGIT_H = 20, 30        # taille normalisee d'un chiffre
DIGIT_PAD = 3                    # bord blanc autour du chiffre normalise
MIN_DIGIT_SCORE = 0.45           # score minimal (dice) pour accepter un chiffre
TOP_K = 3                        # candidats conserves par position (correction)
OCR_ROI_RATIO = 0.70             # recadrage central = 70% de la boite (disque blanc)
OCR_NORM = 100                   # cote de la normalisation carree (corrige la perspective)
MIN_COMP_H = 0.12                # hauteur min d'un chiffre (fraction de la ROI normalisee)
MAX_COMP_H = 0.80


def _build_digit_templates():
    """Modeles 0-9 generes avec cv2.putText : plusieurs polices Hershey et
    epaisseurs. Chaque chiffre est recadre sur son empreinte puis normalise
    en DIGIT_W x DIGIT_H. Retourne [(caractere, ndarray float32 0/1, ink_count)]."""
    fonts = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_DUPLEX,
             cv2.FONT_HERSHEY_COMPLEX)
    out = []
    for font in fonts:
        for th in (1, 2, 3):
            for d in "0123456789":
                img = np.zeros((120, 90), np.uint8)
                cv2.putText(img, d, (20, 105), font, 2.1, 255, th, cv2.LINE_AA)
                ys, xs = np.nonzero(img)
                if not len(xs):
                    continue
                crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                n = cv2.resize(crop, (DIGIT_W, DIGIT_H), interpolation=cv2.INTER_AREA)
                _, n = cv2.threshold(n, 100, 255, cv2.THRESH_BINARY)
                t = (n > 0).astype(np.float32)
                out.append((d, t, float(t.sum())))
    return out


DIGIT_TEMPLATES = _build_digit_templates()


# --- Couleur ----------------------------------------------------------------
def color_masks(frame, ignore_bottom=IGNORE_BOTTOM, ranges=None):
    """Masques binaires rouge/bleu/jaune (HSV + ouverture/fermeture)."""
    ranges = HSV_RANGES if ranges is None else ranges
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    masks = {}
    for name, rngs in ranges.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in rngs:
            mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
        if ignore_bottom > 0:
            mask[int(mask.shape[0] * (1 - ignore_bottom)):] = 0
        masks[name] = mask
    return masks


# --- Forme ------------------------------------------------------------------
def classify_shape(hull, allow_octagon=True):
    """(forme, score 0..1) avec forme in cercle|triangle|rectangle|octogone|None.
    Le cercle peut etre une ELLIPSE (panneau vu de cote -> perspective)."""
    area = cv2.contourArea(hull)
    peri = cv2.arcLength(hull, True)
    if peri == 0 or len(hull) < 5:
        return None, 0.0
    circularity = 4 * np.pi * area / peri ** 2
    (_, _), (d1, d2), _ = cv2.fitEllipse(hull)
    if min(d1, d2) <= 0:
        return None, 0.0
    axis = min(d1, d2) / max(d1, d2)                    # 1 = rond, <1 = ellipse
    ell_ratio = area / (np.pi * d1 * d2 / 4)            # ~1 = ressemble a une ellipse
    (_, _), r = cv2.minEnclosingCircle(hull)
    ratio = area / (np.pi * r ** 2 + 1e-6)              # ~1 cercle, ~0.9 octogone
    n = len(cv2.approxPolyDP(hull, 0.03 * peri, True))
    n_fine = len(cv2.approxPolyDP(hull, 0.01 * peri, True))   # octogone ~8 ; ellipse >= 12
    if allow_octagon and n == 8 and n_fine <= 10 and axis >= 0.85 and 0.78 <= ratio <= 0.93:
        return "octogone", float(np.clip(1 - abs(ratio - 0.9) * 5, 0, 1))
    if ell_ratio >= 0.88 and circularity >= 0.70 and axis >= 0.5:
        return "cercle", float(min(1.0, ell_ratio) * min(1.0, circularity / 0.9))
    if n == 3:
        return "triangle", 0.8
    if n == 4:
        return "rectangle", 0.8
    return None, 0.0


def center_red_ratio(roi_mask):
    """Part de pixels de la couleur dans l'ellipse centrale (44% de la boite)."""
    h, w = roi_mask.shape
    inner = np.zeros((h, w), np.uint8)
    cv2.ellipse(inner, (w // 2, h // 2), (max(int(w * 0.22), 1), max(int(h * 0.22), 1)), 0, 0, 360, 255, -1)
    return cv2.countNonZero(cv2.bitwise_and(roi_mask, inner)) / max(cv2.countNonZero(inner), 1)


def evaluate_contour(c, mask, color, frame_area, frame):
    """Applique TOUS les filtres a un contour. Utilise par find_shapes ET par
    debug_frame.py (les deux restent donc toujours coherents).
    Retourne (hull, shape, score, down, reason) ; shape None => reason = rejet."""
    hull = cv2.convexHull(c)            # ferme les anneaux casses (arc en C -> disque)
    area = cv2.contourArea(hull)
    lo, hi = MIN_AREA_FRAC * frame_area, MAX_AREA_FRAC * frame_area
    if not (lo <= area <= hi):
        return hull, None, 0.0, False, f"aire {area:.0f} hors [{lo:.0f},{hi:.0f}]"
    x, y, w, h = cv2.boundingRect(hull)
    if min(w, h) < MIN_SIDE_PX:
        return hull, None, 0.0, False, f"cote {min(w, h)}px < {MIN_SIDE_PX}"
    aspect = w / h
    if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
        return hull, None, 0.0, False, f"ratio l/h {aspect:.2f}"
    filled = np.zeros((h, w), np.uint8)
    cv2.drawContours(filled, [(hull - np.array([x, y])).astype(np.int32)], -1, 255, -1)
    fill = cv2.countNonZero(cv2.bitwise_and(mask[y:y + h, x:x + w], filled)) / max(area, 1)
    if fill < MIN_FILL:
        return hull, None, 0.0, False, f"couleur {fill:.2f} < {MIN_FILL}"
    shape, score = classify_shape(hull, allow_octagon=(color == "rouge" and fill >= MIN_OCTAGON_FILL))
    if shape is None:
        n = len(cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True))
        return hull, None, 0.0, False, f"forme inconnue (n={n})"
    if shape not in ALLOWED_SHAPES[color]:
        return hull, None, 0.0, False, f"{shape} {color} non autorise"
    if color == "rouge" and shape == "cercle":
        centre = center_red_ratio(mask[y:y + h, x:x + w])
        if centre > MAX_CENTER_RED:
            return hull, None, 0.0, False, f"centre rouge ({centre:.2f}) : objet plein (voiture...)"
    if color == "rouge" and shape in ("cercle", "triangle") and fill > MAX_RED_FILL:
        return hull, None, 0.0, False, f"{shape} rouge plein ({fill:.2f})"
    if color == "jaune" and shape == "rectangle" and not (0.35 <= area / (w * h) <= 0.70):
        return hull, None, 0.0, False, "rectangle jaune non losange (taxi, mur...)"
    if color == "bleu":
        # un vrai panneau bleu contient un symbole/bordure clair ; un objet
        # bleu sombre uni (pilier, vitre) est rejete ici (cf. BLUE_MIN_PALE)
        hsv = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
        pale = float((hsv[..., 1][filled > 0] < BLUE_PALE_S).mean())
        if pale < BLUE_MIN_PALE:
            return hull, None, 0.0, False, f"bleu sans contenu clair (pale {pale:.2f} < {BLUE_MIN_PALE}) : objet sombre"
    down = False
    if shape == "triangle":
        m = cv2.moments(hull)
        down = m["m00"] > 0 and (m["m01"] / m["m00"]) < (y + h / 2)  # masse en haut = pointe en bas
    return hull, shape, score, down, "OK"


def find_shapes(mask, color, frame_area, frame):
    """Contours de la couleur -> formes valides."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        hull, shape, score, down, _ = evaluate_contour(c, mask, color, frame_area, frame)
        if shape is None:
            continue
        x, y, w, h = cv2.boundingRect(hull)
        out.append({"box": (x, y, x + w, y + h), "shape": shape, "color": color,
                    "down": down, "score": score})
    return out


def _ring_hole_eval(c, mask, frame, frame_area):
    """Evalue UN trou (contour non-rouge entoure de rouge) comme interieur de
    panneau rond. Retourne (result, reason, metrics) :
      result  = {"box","shape","color","down","score"} si accepte, sinon None ;
      reason  = texte de decision (pour le debug) ;
      metrics = toutes les mesures (pour le debug).
    """
    met = {}
    x, y, w, h = cv2.boundingRect(c)
    met.update(bbox=(x, y, w, h), w=w, h=h)
    if min(w, h) < MIN_SIDE_PX * RING_INNER_RATIO:
        return None, f"trou trop petit ({min(w, h)}px < {MIN_SIDE_PX * RING_INNER_RATIO:.0f})", met
    cx, cy = x + w / 2, y + h / 2
    k = 1.0 / RING_INNER_RATIO
    bw, bh = w * k, h * k
    est_area = np.pi / 4 * bw * bh
    if not (MIN_AREA_FRAC * frame_area <= est_area <= MAX_AREA_FRAC * frame_area):
        return None, f"panneau estime {est_area:.0f}px hors [{MIN_AREA_FRAC * frame_area:.0f},{MAX_AREA_FRAC * frame_area:.0f}]", met

    # --- 1. geometrie du trou : disque/ellipse, pas rectangle ni blob ---------
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    circ = 4 * np.pi * area / peri ** 2 if peri else 0.0
    (_, _), (d1, d2), _ = cv2.fitEllipse(c)
    ell = area / (np.pi * d1 * d2 / 4) if d1 > 0 and d2 > 0 else 0.0
    axis = min(d1, d2) / max(d1, d2) if max(d1, d2) > 0 else 0.0
    r = cv2.minAreaRect(c)
    extent = area / (r[1][0] * r[1][1]) if r[1][0] * r[1][1] > 0 else 0.0
    n_verts = len(cv2.approxPolyDP(c, 0.02 * peri, True))
    met.update(circularity=round(float(circ), 3), ell_fit=round(float(ell), 3),
               axis=round(float(axis), 3), extent=round(float(extent), 3), verts=n_verts)
    if circ < RING_HOLE_MIN_CIRC:
        return None, f"trou peu circulaire ({circ:.2f} < {RING_HOLE_MIN_CIRC})", met
    if ell < RING_HOLE_MIN_ELL:
        return None, f"trou mal ajuste par une ellipse ({ell:.2f} < {RING_HOLE_MIN_ELL})", met
    if axis < RING_HOLE_MIN_AXIS:
        return None, f"trou trop allonge ({axis:.2f} < {RING_HOLE_MIN_AXIS})", met
    if extent > RING_HOLE_MAX_EXTENT:
        return None, f"trou rectangulaire (extent {extent:.2f} > {RING_HOLE_MAX_EXTENT})", met
    if n_verts < RING_HOLE_MIN_VERTS:
        return None, f"trou polygonal ({n_verts} sommets < {RING_HOLE_MIN_VERTS})", met

    # --- 2. interieur : clair MAIS avec du contenu (symbole/chiffres sombres)
    hole = np.zeros((h, w), np.uint8)
    cv2.drawContours(hole, [c - np.array([x, y])], -1, 255, -1)
    hsv = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
    hv, hs = hsv[..., 2][hole > 0], hsv[..., 1][hole > 0]
    v_med, s_med = float(np.median(hv)), float(np.median(hs))
    bright = float(((hv > 140) & (hs < 140)).mean())
    met.update(V_med=round(v_med), S_med=round(s_med), bright_frac=round(bright, 2))
    if v_med < 110 or s_med > 110:
        return None, f"interieur pas clair (V={v_med:.0f}, S={s_med:.0f})", met
    if bright > RING_HOLE_MAX_BRIGHT:
        return None, (f"interieur uniformement blanc ({bright:.0%} > {RING_HOLE_MAX_BRIGHT:.0%}) : "
                      "vitre/facade, pas de symbole de panneau"), met

    # --- 3. anneau rouge estime : couverture, vividite, regularite, centre ---
    H, W = frame.shape[:2]
    x1, y1 = max(int(cx - bw / 2), 0), max(int(cy - bh / 2), 0)
    x2, y2 = min(int(cx + bw / 2), W), min(int(cy + bh / 2), H)
    ring = np.zeros((y2 - y1, x2 - x1), np.uint8)
    cv2.ellipse(ring, (int(cx - x1), int(cy - y1)), (int(bw / 2), int(bh / 2)), 0, 0, 360, 255, -1)
    cv2.drawContours(ring, [c - np.array([x1, y1])], -1, 0, -1)
    red_ring = cv2.bitwise_and(mask[y1:y2, x1:x2], ring)
    ring_px = max(cv2.countNonZero(ring), 1)
    fill = cv2.countNonZero(red_ring) / ring_px
    met.update(ring_fill=round(float(fill), 2))
    if fill < 0.6:
        return None, f"anneau rouge incomplet ({fill:.0%} < 60%)", met

    rhsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    rp = red_ring > 0
    vivid = float(((rhsv[..., 1][rp] >= RING_VIVID_S) & (rhsv[..., 2][rp] >= 60)).mean()) if rp.any() else 0.0
    met.update(vivid_frac=round(vivid, 2))
    if vivid < RING_VIVID_MIN:
        return None, (f"anneau pas rouge vif ({vivid:.0%} < {RING_VIVID_MIN:.0%}, S>={RING_VIVID_S}) : "
                      "facade/objet terni"), met

    # regularite angulaire : le rouge doit entourer le trou de facon continue
    ry, rx = np.nonzero(ring)
    sec = (((np.arctan2(ry + y1 - cy, rx + x1 - cx) + np.pi) / (2 * np.pi)) * RING_SECTORS).astype(int) % RING_SECTORS
    tot = np.bincount(sec, minlength=RING_SECTORS).astype(float)
    red = np.bincount(sec, weights=(red_ring[ry, rx] > 0).astype(float), minlength=RING_SECTORS)
    good = int(((tot >= 3) & (red / np.maximum(tot, 1) >= RING_SECTOR_FILL)).sum())
    met.update(sectors_ok=good)
    if good < RING_SECTOR_MIN:
        return None, f"anneau irregular ({good}/{RING_SECTORS} secteurs, min {RING_SECTOR_MIN})", met

    # concentricite : le trou doit etre au centre de son anneau rouge
    m = cv2.moments(c)
    if m["m00"] > 0:
        hx, hy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        ry2, rx2 = np.nonzero(red_ring)
        if len(rx2):
            ox, oy = rx2.mean() + x1 - cx, ry2.mean() + y1 - cy
            off = float(np.hypot(hx - cx - ox, hy - cy - oy)) / max(min(bw, bh) / 2, 1)
            met.update(offset=round(off, 2))
            if off > RING_MAX_OFFSET:
                return None, f"trou excentre par rapport a l'anneau ({off:.2f} > {RING_MAX_OFFSET})", met

    score = float(np.clip(0.9 * circ / 0.9, 0, 1) * np.clip(ell / 0.95, 0, 1))
    result = {"box": (x1, y1, x2, y2), "shape": "cercle", "color": "rouge",
              "down": False, "score": score}
    return result, "OK", met


def ring_hole_report(mask, frame, frame_area):
    """Diagnostic : pour chaque trou du masque rouge, la decision et les mesures.
    Utilise par debug_frame.py."""
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    report = []
    if hier is None:
        return report
    for i, c in enumerate(cnts):
        if hier[0][i][3] < 0 or len(c) < 5:           # on ne garde que les trous
            continue
        result, reason, met = _ring_hole_eval(c, mask, frame, frame_area)
        report.append({"ok": result is not None, "reason": reason, "metrics": met,
                       "box": result["box"] if result else None,
                       "score": result["score"] if result else 0.0})
    return report


def find_ring_holes(mask, frame, frame_area):
    """Panneaux ronds rouges COLLES a un grand objet rouge (mur de briques,
    voiture) : leur anneau fusionne avec lui dans le masque, mais le disque
    blanc interieur reste un TROU rond entoure de rouge -> on le detecte.
    Chaque candidat doit passer _ring_hole_eval (forme, contenu, anneau)."""
    return [{"box": r["box"], "shape": "cercle", "color": "rouge",
             "down": False, "score": r["score"]}
            for r in ring_hole_report(mask, frame, frame_area) if r["ok"]]


# --- Lecture de la valeur -----------------------------------------------------
def _match_digit(dig):
    """Score chaque chiffre 0-9 contre tous les templates (coefficient de Dice
    par meilleur decalage). Retourne les TOP_K (caractere, score) tries."""
    canvas = np.zeros((DIGIT_H + 2 * DIGIT_PAD, DIGIT_W + 2 * DIGIT_PAD), np.float32)
    canvas[DIGIT_PAD:DIGIT_PAD + DIGIT_H, DIGIT_PAD:DIGIT_PAD + DIGIT_W] = dig
    ink_a = float(dig.sum()) + 1e-6
    best = {}
    for ch, tmpl, ink_t in DIGIT_TEMPLATES:
        res = cv2.matchTemplate(canvas, tmpl, cv2.TM_CCORR)
        inter = float(res.max())
        score = 2.0 * inter / (ink_a + ink_t)
        if ch not in best or score > best[ch]:
            best[ch] = score
    return sorted(((ch, s) for ch, s in best.items()), key=lambda t: -t[1])[:TOP_K]


def _segment_digits(binimg, roi_h):
    """Composantes connexes des chiffres (tri de gauche a droite).
    Retourne les vignettes normalisees 20x30 (float32, encre = 1)."""
    num, lab, stats, _ = cv2.connectedComponentsWithStats(binimg, 8)
    comps = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if h < MIN_COMP_H * roi_h or h > MAX_COMP_H * roi_h:
            continue
        if w < 2 or w > 0.6 * binimg.shape[1] or area < 15:
            continue
        if not (0.15 <= w / h <= 1.3):                # un chiffre est plus haut que large
            continue
        comps.append((x, y, w, h))
    comps.sort()
    out = []
    for x, y, w, h in comps:
        pad = 2
        x0, x1 = max(x - pad, 0), min(x + w + pad, binimg.shape[1])
        y0, y1 = max(y - pad, 0), min(y + h + pad, binimg.shape[0])
        crop = binimg[y0:y1, x0:x1]
        n = cv2.resize(crop, (DIGIT_W, DIGIT_H), interpolation=cv2.INTER_LINEAR)
        out.append((n > 100).astype(np.float32))
    return out


def _valid_speed(per_pos):
    """Meilleure vitesse de VALID_SPEEDS = somme max des scores par position.
    Retourne (score, valeur int) ou None si aucune combinaison valide ne passe."""
    best = None
    for combo in itertools.product(*per_pos):
        text = "".join(ch for ch, _ in combo)
        if text not in VALID_SPEEDS:
            continue
        if min(s for _, s in combo) < MIN_DIGIT_SCORE:
            continue
        score = sum(s for _, s in combo)
        if best is None or score > best[0]:
            best = (score, int(text))
    return None if best is None else (best[0], best[1])


def read_value(frame, box, info=None):
    """Lit la vitesse au centre d'un panneau rond. None si illisible.
    info (optionnel) : dict rempli avec chiffres segmentes, scores et decision
    (utilise par debug_frame.py)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if min(w, h) < MIN_OCR_SIZE:
        return None
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    H, W = frame.shape[:2]
    rw, rh = int(w * OCR_ROI_RATIO), int(h * OCR_ROI_RATIO)
    x0, y0 = max(int(cx - rw / 2), 0), max(int(cy - rh / 2), 0)
    x1r, y1r = min(x0 + rw, W), min(y0 + rh, H)
    roi = frame[y0:y1r, x0:x1r]
    if roi.size == 0 or min(roi.shape[:2]) < 8:
        return None
    # recadrage carree -> defait l'ecrasement en ellipse (perspective)
    norm = cv2.resize(roi, (OCR_NORM, OCR_NORM), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # masque circulaire : exclut l'anneau rouge residuel et le fond
    circ = np.zeros((OCR_NORM, OCR_NORM), np.uint8)
    cv2.circle(circ, (OCR_NORM // 2, OCR_NORM // 2), int(OCR_NORM * 0.44), 255, -1)
    vals = gray[circ > 0]
    if vals.size == 0:
        return None
    thr = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    dark = np.where((gray < thr) & (circ > 0), 255, 0).astype(np.uint8)
    digits = _segment_digits(dark, OCR_NORM)
    if info is not None:
        info.update(digits=digits, per_pos=None, value=None, reason="")
    if not (2 <= len(digits) <= 3):
        if info is not None:
            info["reason"] = f"{len(digits)} composantes (2 ou 3 attendues)"
        return None
    per_pos = [_match_digit(d) for d in digits]
    if info is not None:
        info["per_pos"] = per_pos
    got = _valid_speed(per_pos)
    if got is None:
        if info is not None:
            info["reason"] = "aucune vitesse valide au-dessus du score minimal"
        return None
    if info is not None:
        info["value"], info["reason"] = got[1], f"OK (score {got[0]:.2f})"
    return got[1]


def interpret(shape, color, value, down, ocr_on):
    """(forme, couleur, valeur) -> (label, vitesse)."""
    if shape == "cercle":
        if color == "rouge":
            if value:
                return f"Limite {value} km/h", int(value)
            return (PROHIBITION if ocr_on else GENERIC_RED_CIRCLE), None
        return "Obligation", None
    if shape == "triangle":
        if color == "rouge" and down:
            return "Cedez le passage", None
        return "Danger", None
    if shape == "octogone":
        return "STOP", None
    if shape == "rectangle":
        return ("Indication" if color == "bleu" else "Priorite"), None
    return f"{shape} {color}", None


# --- Utilitaires + pipeline d'une frame ---------------------------------------
def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _nms(items, key, thr=0.5):
    """Supprime les doublons (meme panneau vu par 2 couleurs/contours)."""
    kept = []
    for d in sorted(items, key=lambda d: d[key], reverse=True):
        if all(box_iou(d["box"], k["box"]) < thr for k in kept):
            kept.append(d)
    return kept


def _known_speed(box, known):
    """Vitesse deja lue par le tracker pour un panneau tout proche (sinon None)."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    size = max(box[2] - box[0], box[3] - box[1])
    for k in known:
        if k.get("speed") is not None and k["label"].startswith("Limite"):
            kx, ky = (k["box"][0] + k["box"][2]) / 2, (k["box"][1] + k["box"][3]) / 2
            if abs(cx - kx) < size and abs(cy - ky) < size:
                return str(k["speed"])
    return None


def detect_classical(frame, ignore_bottom=IGNORE_BOTTOM, use_ocr=True, known=(), refresh=False):
    """Frame pretraitee -> liste de detections (1 frame, sans vote).
    known   : panneaux deja confirmes (tracker.confirmed()) -> on reutilise leur vitesse
              au lieu de relire les chiffres a chaque frame ; refresh=True force une relecture."""
    frame_area = frame.shape[0] * frame.shape[1]
    masks = color_masks(frame, ignore_bottom)
    cands = []
    for color, mask in masks.items():
        cands += find_shapes(mask, color, frame_area, frame)
    cands += find_ring_holes(masks["rouge"], frame, frame_area)
    cands = _nms(cands, "score")                      # avant la lecture des chiffres (couteuse)

    ocr_on = use_ocr and OCR_AVAILABLE
    values = {}
    if ocr_on:
        reds = [i for i, s in enumerate(cands) if s["shape"] == "cercle" and s["color"] == "rouge"]
        reds.sort(key=lambda i: -(cands[i]["box"][2] - cands[i]["box"][0]))
        budget = MAX_OCR_PER_FRAME
        for i in reds:
            cached = None if refresh else _known_speed(cands[i]["box"], known)
            if cached:
                values[i] = cached
            elif budget > 0:
                values[i] = read_value(frame, cands[i]["box"])
                budget -= 1
        ocr_on = ocr_on and OCR_AVAILABLE      # l'OCR peut s'etre coupe en cours de route

    results = []
    for i, s in enumerate(cands):
        value = values.get(i)
        label, speed = interpret(s["shape"], s["color"], value, s["down"], ocr_on)
        conf = 0.45 + 0.35 * s["score"] + (0.20 if value else 0.0)
        results.append({"box": s["box"], "shape": s["shape"], "color": s["color"],
                        "label": label, "speed": speed, "confidence": float(min(conf, 1.0))})
    return results
