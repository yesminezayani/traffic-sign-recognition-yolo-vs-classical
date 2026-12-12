"""Diagnostic : pourquoi un panneau n'est pas detecte sur UNE frame.
  python debug_frame.py --source videos/cv.mp4 --frame 190
  python debug_frame.py --source videos/sign.jpg
Pour chaque couleur : pixels trouves + decision de CHAQUE contour (memes filtres
que classical.py). Sauvegarde debug_out.png (candidats + masques).
"""
import argparse

import cv2
import numpy as np

import classical as C
from preprocess import preprocess, resize_for_detection

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--frame", type=int, default=0)
ap.add_argument("--ignore-bottom", type=float, default=C.IGNORE_BOTTOM)
ap.add_argument("--no-display", action="store_true")
args = ap.parse_args()

if args.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
    img = cv2.imread(args.source)
else:
    cap = cv2.VideoCapture(args.source)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, img = cap.read()
    if not ok:
        raise SystemExit(f"Frame {args.frame} introuvable dans {args.source}")
if img is None:
    raise SystemExit(f"Source introuvable : {args.source}")

img = resize_for_detection(img)
pre = preprocess(img)
masks = C.color_masks(pre, args.ignore_bottom)
frame_area = img.shape[0] * img.shape[1]
view = img.copy()

print(f"Image {img.shape[1]}x{img.shape[0]} | ignore_bottom={args.ignore_bottom} | {C.OCR_MESSAGE}")
for name, mask in masks.items():
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=lambda c: cv2.contourArea(cv2.convexHull(c)), reverse=True)
    print(f"\n[{name}] pixels={cv2.countNonZero(mask)}  contours={len(cnts)}")
    for c in cnts[:8]:
        hull, shape, score, _, reason = C.evaluate_contour(c, mask, name, frame_area, pre)
        x, y, w, h = cv2.boundingRect(hull)
        print(f"  box=({x},{y},{w}x{h}) : {reason}" + (f" -> {shape}" if shape else ""))
        col = (0, 255, 0) if shape else (0, 0, 255)
        cv2.rectangle(view, (x, y), (x + w, y + h), col, 2)
        cv2.putText(view, (shape or reason)[:24], (x, max(y - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

report = C.ring_hole_report(masks["rouge"], pre, frame_area)
if report:
    print(f"\n[trous du masque rouge] candidats={len(report)}")
    for r in report:
        m = r["metrics"]
        print(f"  box={r['box']} : {r['reason']}"
              + ("" if r["ok"] else "")
              + f"  | circ={m.get('circularity')} ell={m.get('ell_fit')} axis={m.get('axis')}"
                f" extent={m.get('extent')} verts={m.get('verts')} bright={m.get('bright_frac')}"
                f" ringFill={m.get('ring_fill')} vivid={m.get('vivid_frac')} sect={m.get('sectors_ok')}"
                f" off={m.get('offset')}")
        if r["box"]:
            cv2.rectangle(view, r["box"][:2], r["box"][2:], (255, 0, 255), 2)
            cv2.putText(view, "trou OK", (r["box"][0], max(r["box"][1] - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

# --- Lecture des chiffres sur les cercles rouges detectes -------------------
dets = C.detect_classical(pre, args.ignore_bottom, use_ocr=False)
red_circles = [d for d in dets if d["shape"] == "cercle" and d["color"] == "rouge"]
digit_tiles = []
if red_circles:
    print(f"\n[lecture des chiffres] cercles rouges={len(red_circles)}")
    for d in red_circles:
        info = {}
        value = C.read_value(pre, d["box"], info)
        print(f"  box={tuple(int(v) for v in d['box'])} -> {value} | {info.get('reason', '')}")
        for i, pp in enumerate(info.get("per_pos") or []):
            print(f"    chiffre {i}: " + "  ".join(f"{c}:{s:.2f}" for c, s in pp))
        cv2.rectangle(view, d["box"][:2], d["box"][2:], (0, 255, 255), 2)
        cv2.putText(view, f"{value} km/h" if value else "illisible",
                    (d["box"][0], max(d["box"][1] - 20, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        for dig in info.get("digits") or []:
            tile = (dig * 255).astype(np.uint8)
            tile = cv2.copyMakeBorder(tile, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
            digit_tiles.append(cv2.resize(tile, (56, 76), interpolation=cv2.INTER_NEAREST))
if digit_tiles:
    row = np.hstack(digit_tiles)
    cv2.imwrite("debug_digits.png", row)
    print("-> debug_digits.png sauvegarde (chiffres segmentes, de gauche a droite)")

mask_bgr = cv2.merge([masks["bleu"], masks["jaune"], masks["rouge"]])
out = np.hstack([view, mask_bgr])
cv2.imwrite("debug_out.png", out)
print("\n-> debug_out.png sauvegarde (vert = accepte, rouge = rejete)")
if not args.no_display:
    s = min(700 / out.shape[0], 1500 / out.shape[1], 1.0)
    cv2.imshow("gauche: candidats | droite: masques (R=rouge B=bleu J=jaune)",
               cv2.resize(out, None, fx=s, fy=s))
    cv2.waitKey(0)
  """hh"""
