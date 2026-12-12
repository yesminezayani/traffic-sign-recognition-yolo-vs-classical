"""Suivi + vote temporel (BNF4).
Chaque panneau suivi : position predite (vitesse), taille, historique de labels.
- association par distance entre centre PREDIT et detection (meme forme+couleur),
  tolerante aux deplacements rapides et aux changements d'echelle ;
- un panneau manque quelques frames est conserve (MAX_MISSED) et affiche a sa
  position predite (HOLD) ;
- label affiche = vote majoritaire sur WINDOW frames, valide si >= MIN_VOTES.
"""
import math
from collections import Counter, deque

from classical import GENERIC_RED_CIRCLE, PROHIBITION, box_iou

WINDOW = 7            # nombre de frames dans le vote
MIN_VOTES = 3         # votes minimum pour valider un label
MAX_MISSED = 8        # frames sans detection avant d'oublier le panneau
HOLD = 3              # frames pendant lesquelles un panneau manque reste affiche
MAX_DIST_FACTOR = 1.5  # distance max d'association (x taille du panneau)
SCALE_RANGE = (0.4, 2.5)   # variation de taille tolerée entre 2 frames
GENERIC = {PROHIBITION, GENERIC_RED_CIRCLE}


def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _size(b):
    return max(b[2] - b[0], b[3] - b[1], 1)


class Track:
    _next = 0

    def __init__(self, det):
        Track._next += 1
        self.uid = Track._next
        self.group = (det.get("shape"), det.get("color"))
        self.box = det["box"]
        self.vel = (0.0, 0.0)
        self.missed = 0
        self.history = deque(maxlen=WINDOW)     # (label, confiance, vitesse)
        self.history.append((det["label"], det["confidence"], det["speed"]))

    def predicted_center(self):
        cx, cy = _center(self.box)
        k = self.missed + 1
        return cx + self.vel[0] * k, cy + self.vel[1] * k

    def update(self, det):
        ox, oy = _center(self.box)
        nx, ny = _center(det["box"])
        k = self.missed + 1
        self.vel = (0.6 * self.vel[0] + 0.4 * (nx - ox) / k,
                    0.6 * self.vel[1] + 0.4 * (ny - oy) / k)
        self.box = det["box"]
        self.missed = 0
        self.history.append((det["label"], det["confidence"], det["speed"]))

    def display_box(self):
        if self.missed == 0:
            return self.box
        dx, dy = round(self.vel[0] * self.missed), round(self.vel[1] * self.missed)
        x1, y1, x2, y2 = self.box
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    def vote(self):
        """(label, vitesse, confiance) ou None si pas encore stable."""
        score, count = Counter(), Counter()
        for label, conf, _ in self.history:
            score[label] += conf
            count[label] += 1
        label = score.most_common(1)[0][0]
        if label in GENERIC:
            # OCR intermittent : une limite precise vue >= 2 fois l'emporte
            specific = [l for l in count if l.startswith("Limite") and count[l] >= 2]
            if specific:
                generic_votes = sum(count[g] for g in GENERIC)
                label = max(specific, key=lambda l: count[l])
                count[label] += generic_votes
        if count[label] < MIN_VOTES:
            return None
        entries = [(c, s) for l, c, s in self.history if l == label]
        speeds = [s for _, s in entries if s is not None]
        mean_conf = sum(c for c, _ in entries) / len(entries) if entries else 0.5
        stability = min(1.0, count[label] / max(len(self.history), MIN_VOTES))
        return label, (speeds[-1] if speeds else None), 0.6 * mean_conf + 0.4 * stability


class Tracker:
    def __init__(self):
        self.tracks = []

    def update(self, dets):
        pairs = []
        for ti, t in enumerate(self.tracks):
            px, py = t.predicted_center()
            for di, d in enumerate(dets):
                if (d.get("shape"), d.get("color")) != t.group:
                    continue
                dx, dy = _center(d["box"])
                ref = max(_size(t.box), _size(d["box"]))
                ratio = _size(d["box"]) / _size(t.box)
                dist = math.hypot(dx - px, dy - py)
                if dist <= MAX_DIST_FACTOR * ref + 6 * t.missed and SCALE_RANGE[0] <= ratio <= SCALE_RANGE[1]:
                    pairs.append((dist / ref, ti, di))
        pairs.sort()
        used_t, used_d = set(), set()
        for _, ti, di in pairs:                      # association gloutonne
            if ti in used_t or di in used_d:
                continue
            self.tracks[ti].update(dets[di])
            used_t.add(ti)
            used_d.add(di)
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1
        for di, d in enumerate(dets):                # nouveaux panneaux
            if di in used_d:
                continue
            if any(box_iou(d["box"], t.display_box()) > 0.5 for t in self.tracks):
                continue                              # doublon d'un panneau deja suivi
            self.tracks.append(Track(d))
        self.tracks = [t for t in self.tracks if t.missed <= MAX_MISSED]
        self._drop_duplicates()

    def _drop_duplicates(self):
        keep = []
        for t in sorted(self.tracks, key=lambda t: -len(t.history)):
            if all(not (t.group == k.group and box_iou(t.display_box(), k.display_box()) > 0.6)
                   for k in keep):
                keep.append(t)
        self.tracks = keep

    def confirmed(self):
        """Panneaux stables a afficher : [{id, box, label, speed, confidence}]."""
        out = []
        for t in self.tracks:
            if t.missed > HOLD:
                continue
            v = t.vote()
            if v:
                out.append({"id": t.uid, "box": t.display_box(), "label": v[0],
                            "speed": v[1], "confidence": v[2]})
        return out
