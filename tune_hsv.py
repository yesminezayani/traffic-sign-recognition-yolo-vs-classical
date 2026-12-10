"""Calibrage HSV sur une IMAGE ou une VIDEO.

  python tune_hsv.py --source videos/cv.mp4
  python tune_hsv.py --source videos/sign.jpg

Fenetre "controles" : Frame (video) | Couleur (0 rouge, 1 bleu, 2 jaune) |
Plage (rouge = 2 plages : 0 et 1) | Hmin Hmax Smin Smax Vmin Vmax.
Fenetres : original (formes detectees en vert) | masque | resultat.
Touches : a/d = frame -1/+1 | j/l = frame -15/+15 | p = afficher le bloc a copier |
          r = remettre la couleur aux valeurs de classical.py | Echap/q = quitter
Le bloc HSV_RANGES affiche (et ecrit dans hsv_calibration.txt) se colle dans classical.py.
"""
import argparse
import copy
import os

import cv2
import numpy as np

import classical as C
from preprocess import preprocess, resize_for_detection

CTRL = "controles"
COLORS = ["rouge", "bleu", "jaune"]
SLIDERS = ["Hmin", "Hmax", "Smin", "Smax", "Vmin", "Vmax"]
SLIDER_MAX = {"H": 180, "S": 255, "V": 255}


def format_ranges(ranges):
    """Bloc Python a coller dans classical.py."""
    lines = ["HSV_RANGES = {"]
    for name in COLORS:
        items = ", ".join(f"(({lo[0]}, {lo[1]}, {lo[2]}), ({hi[0]}, {hi[1]}, {hi[2]}))"
                          for lo, hi in ranges[name])
        lines.append(f'    "{name}": [{items}],')
    lines.append("}")
    return "\n".join(lines)


def union_mask(hsv, rngs):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in rngs:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    return mask


def to_sliders(lo, hi):
    return {"Hmin": lo[0], "Hmax": hi[0], "Smin": lo[1], "Smax": hi[1], "Vmin": lo[2], "Vmax": hi[2]}


def fit(img, max_h, max_w):
    s = min(max_h / img.shape[0], max_w / img.shape[1], 1.0)
    return cv2.resize(img, None, fx=s, fy=s) if s < 1 else img


def screen_size():
    try:
        import ctypes
        u = ctypes.windll.user32
        u.SetProcessDPIAware()
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1366, 768


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", "--image", dest="source", default="videos/sign.jpg",
                    help="image ou video")
    ap.add_argument("--raw", action="store_true",
                    help="calibre sur l'image brute (par defaut : apres preprocess, comme la detection)")
    args = ap.parse_args()

    is_image = args.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    if not os.path.isfile(args.source):
        raise SystemExit(f"Fichier introuvable : {args.source}")
    cap, still, total = None, None, 1
    if is_image:
        still = cv2.imread(args.source)
        if still is None:
            raise SystemExit(f"Image illisible : {args.source}")
    else:
        cap = cv2.VideoCapture(args.source)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not cap.isOpened() or total <= 0:
            raise SystemExit(f"Video illisible : {args.source}")

    sw, sh = screen_size()
    max_h, max_w = int(sh * 0.62), int(sw * 0.33)
    ranges = copy.deepcopy(C.HSV_RANGES)

    cv2.namedWindow(CTRL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CTRL, 420, 440)
    nothing = lambda v: None
    if cap is not None:
        cv2.createTrackbar("Frame", CTRL, 0, max(total - 1, 1), nothing)
    cv2.createTrackbar("Couleur", CTRL, 0, 2, nothing)
    cv2.createTrackbar("Plage", CTRL, 0, 1, nothing)
    for s in SLIDERS:
        cv2.createTrackbar(s, CTRL, 0, SLIDER_MAX[s[0]], nothing)

    def load_sliders(color, plage):
        lo, hi = ranges[color][plage]
        for k, v in to_sliders(lo, hi).items():
            cv2.setTrackbarPos(k, CTRL, int(v))

    load_sliders("rouge", 0)
    last_sel = ("rouge", 0)
    cached_idx, base = -1, None
    first_print = False

    def dump():
        text = format_ranges(ranges)
        print("\n# --- a copier dans classical.py (remplace HSV_RANGES) ---\n" + text + "\n")
        with open("hsv_calibration.txt", "w", encoding="utf-8") as f:
            f.write(text + "\n")

    while True:
        idx = cv2.getTrackbarPos("Frame", CTRL) if cap is not None else 0
        if idx != cached_idx:
            if cap is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    cv2.setTrackbarPos("Frame", CTRL, max(idx - 1, 0))
                    continue
            else:
                frame = still
            frame = resize_for_detection(frame)
            base = frame if args.raw else preprocess(frame)
            hsv_img = cv2.cvtColor(base, cv2.COLOR_BGR2HSV)
            cached_idx = idx

        color = COLORS[cv2.getTrackbarPos("Couleur", CTRL)]
        plage = min(cv2.getTrackbarPos("Plage", CTRL), len(ranges[color]) - 1)
        if plage != cv2.getTrackbarPos("Plage", CTRL):
            cv2.setTrackbarPos("Plage", CTRL, plage)
        if (color, plage) != last_sel:             # changement de couleur/plage : charge ses valeurs
            load_sliders(color, plage)
            last_sel = (color, plage)
        else:                                      # sinon : les sliders modifient la plage courante
            g = lambda n: cv2.getTrackbarPos(n, CTRL)
            ranges[color][plage] = ((g("Hmin"), g("Smin"), g("Vmin")), (g("Hmax"), g("Smax"), g("Vmax")))

        raw_mask = union_mask(hsv_img, ranges[color])
        result = cv2.bitwise_and(base, base, mask=raw_mask)
        clean = C.color_masks(base, ranges={color: ranges[color]})[color]   # masque comme la detection
        shown = base.copy()
        for s in C.find_shapes(clean, color, base.shape[0] * base.shape[1], base):
            x1, y1, x2, y2 = s["box"]
            cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(shown, s["shape"], (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(shown, f"{color} plage {plage}  frame {idx}/{total - 1}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("original (formes detectees)", fit(shown, max_h, max_w))
        cv2.imshow("masque", fit(raw_mask, max_h, max_w))
        cv2.imshow("resultat", fit(result, max_h, max_w))
        if not first_print:
            cv2.moveWindow("original (formes detectees)", 440, 0)
            first_print = True

        k = cv2.waitKey(30) & 0xFF
        if k in (27, ord("q")):
            dump()
            break
        if k == ord("p"):
            dump()
        elif k == ord("r"):
            ranges[color] = copy.deepcopy(C.HSV_RANGES[color])
            plage = 0
            cv2.setTrackbarPos("Plage", CTRL, 0)
            load_sliders(color, 0)
            last_sel = (color, 0)
        elif cap is not None and k in (ord("a"), ord("d"), ord("j"), ord("l")):
            step = {ord("a"): -1, ord("d"): 1, ord("j"): -15, ord("l"): 15}[k]
            cv2.setTrackbarPos("Frame", CTRL, int(np.clip(idx + step, 0, total - 1)))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
