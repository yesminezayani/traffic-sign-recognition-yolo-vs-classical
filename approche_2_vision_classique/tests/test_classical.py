"""Approche 2 : detection de panneaux sur une video / webcam / image.

  python test_classical.py --source videos/cv.mp4
  python test_classical.py --source videos/cv.mp4 --delay 100       (ralenti)
  python test_classical.py --source videos/cv.mp4 --no-display --save out.mp4
  python test_classical.py --source 0                                (webcam)
  python test_classical.py --source videos/sign.jpg

Touches : Echap quitter | ESPACE pause | + / - vitesse | d detections brutes | m masques
"""
import argparse
import os
import time
from collections import Counter

import cv2
import numpy as np

import classical
from classical import color_masks, detect_classical
from preprocess import preprocess, resize_for_detection
from tracker import Tracker

WIN = "Approche 2"
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")
PANEL_W = 200             # largeur du panneau lateral (zoom dernier panneau)
PANEL_CROP_W = 170        # largeur max du crop du panneau dans le panneau


def screen_size():
    """Taille reelle de l'ecran (Windows) ; sinon valeur par defaut."""
    try:
        import ctypes
        u = ctypes.windll.user32
        u.SetProcessDPIAware()
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1366, 768


SCREEN_W, SCREEN_H = screen_size()


def fit(frame, max_h=int(SCREEN_H * 0.80), max_w=int(SCREEN_W * 0.90)):
    """Reduit l'AFFICHAGE pour que la video tienne en entier a l'ecran."""
    h, w = frame.shape[:2]
    s = min(max_h / h, max_w / w, 1.0)
    return cv2.resize(frame, None, fx=s, fy=s) if s < 1.0 else frame.copy()


def put(frame, box, text, color, scale=0.7):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, text, (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def draw_panel(img, current, events, info="", scale=1.0):
    """Bandeau haut : panneaux detectes MAINTENANT ; bas : historique."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    lh = int(26 * scale)
    lines = ([f'DETECTE : {d["label"]} ({d["confidence"]:.0%})' for d in current]
             or ["Aucun panneau stable"])
    over = img.copy()
    cv2.rectangle(over, (0, 0), (img.shape[1], 12 + lh * len(lines)), (0, 0, 0), -1)
    cv2.addWeighted(over, 0.6, img, 0.4, 0, img)
    col = (0, 255, 0) if current else (200, 200, 200)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (10, int(28 * scale) + lh * i), font, 0.7 * scale, col, 2)
    if info:
        cv2.putText(img, info, (10, 12 + lh * len(lines) + int(18 * scale)),
                    font, 0.5 * scale, (0, 120, 255), 1)
    if events:
        last = events[-4:]
        step = int(24 * scale)
        y0 = img.shape[0] - 14 - step * len(last)
        over = img.copy()
        cv2.rectangle(over, (0, y0 - int(28 * scale)), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
        cv2.addWeighted(over, 0.6, img, 0.4, 0, img)
        cv2.putText(img, "Historique :", (10, y0 - 8), font, 0.55 * scale, (0, 200, 255), 1)
        for i, (n, sec, label, _) in enumerate(last):
            cv2.putText(img, f"frame {n}  ({sec:.1f}s)  {label}",
                        (10, y0 + int(16 * scale) + step * i), font, 0.6 * scale, (255, 255, 255), 1)


def open_source(source):
    """Ouvre une video/webcam avec des messages d'erreur clairs."""
    if isinstance(source, str) and not os.path.isfile(source):
        raise SystemExit(f"Fichier introuvable : {source}\n"
                         f"(chemin relatif a {os.getcwd()})")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir '{source}' : format/codec non supporte "
                         f"ou fichier corrompu. Essaie de le convertir en .mp4 (H.264).")
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)    # respecte la rotation des videos de telephone
    except Exception:
        pass
    return cap


def sign_snapshot(frame, det):
    """Crop propre (sans boites) du panneau confirme + marge, largest d'abord.
    Retourne {id,label,confidence,crop,area} ; crop redimensionne a PANEL_CROP_W
    de large en gardant son ratio."""
    x1, y1, x2, y2 = det["box"]
    mx, my = (x2 - x1) * 0.15, (y2 - y1) * 0.15
    X1, Y1 = max(int(x1 - mx), 0), max(int(y1 - my), 0)
    X2, Y2 = min(int(x2 + mx + 0.5), frame.shape[1]), min(int(y2 + my + 0.5), frame.shape[0])
    crop = frame[Y1:Y2, X1:X2]
    if crop.size == 0:
        return None
    s = PANEL_CROP_W / crop.shape[1]
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    crop = cv2.resize(crop, (PANEL_CROP_W, max(int(round(crop.shape[0] * s)), 1)),
                      interpolation=interp)
    return {"id": det["id"], "label": det["label"], "confidence": det["confidence"],
            "crop": crop, "area": (x2 - x1) * (y2 - y1)}


def build_panel(snap, height):
    """Panneau lateral : crop du dernier panneau confirme + label/confiance,
    ou texte neutre si aucun panneau n'a encore ete confirme."""
    panel = np.full((height, PANEL_W, 3), 28, np.uint8)
    cv2.rectangle(panel, (0, 0), (PANEL_W - 1, height - 1), (70, 70, 70), 1)
    top = int(height * 0.20)                     # laisse la place a la banniere du haut
    if snap is None:
        txt = "Aucun panneau detecte"
        s = 0.55
        while s > 0.3 and cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, s, 1)[0][0] > PANEL_W - 16:
            s -= 0.05
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, s, 1)
        cv2.putText(panel, txt, ((PANEL_W - tw) // 2, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, s, (160, 160, 160), 1, cv2.LINE_AA)
        return panel
    crop = snap["crop"]
    max_h = int(height * 0.55)                   # le crop ne depasse jamais ~55% du panneau
    if crop.shape[0] > max_h:
        s = max_h / crop.shape[0]
        crop = cv2.resize(crop, (max(int(crop.shape[1] * s), 1), max_h),
                          interpolation=cv2.INTER_AREA)
    x = (PANEL_W - crop.shape[1]) // 2
    panel[top:top + crop.shape[0], x:x + crop.shape[1]] = crop
    y = min(top + crop.shape[0] + 22, height - 8)
    for text, col in ((snap["label"], (0, 255, 0)),
                      (f"confiance {snap['confidence']:.0%}", (200, 200, 200))):
        s = 0.5
        while s > 0.25 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, 1)[0][0] > PANEL_W - 12:
            s -= 0.05
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, 1)
        if y + 14 > height:
            break
        cv2.putText(panel, text, ((PANEL_W - tw) // 2, y),
                    cv2.FONT_HERSHEY_SIMPLEX, s, col, 1, cv2.LINE_AA)
        y += 16
    return panel


def process(source, display=True, delay=1, ignore_bottom=classical.IGNORE_BOTTOM,
            use_ocr=True, save=None, max_frames=None):
    """Traite TOUTE la video. Retourne les statistiques et les evenements."""
    cap = open_source(source)
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not (0 < src_fps < 1000):
        src_fps = 0.0

    if display:
        try:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        except cv2.error:
            print("[!] Affichage indisponible (opencv sans interface graphique) -> mode --no-display")
            display = False

    tracker = Tracker()
    show_raw = show_masks = paused = placed = quit_requested = False
    announced, events = {}, []
    current = []
    last_sign = None               # dernier panneau CONFIRME (zoom lateral)
    seen = Counter()                  # label -> nb de frames ou il est affiche
    timeline = []                     # labels affiches, frame par frame
    confirmed_frames = 0
    writer = None
    n = 0
    t_proc = 0.0
    fps = 0.0
    while True:
        if not paused:
            if max_frames and n >= max_frames:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            n += 1
            sec = (n - 1) / src_fps if src_fps else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            frame = resize_for_detection(frame)
            t = time.time()
            pre = preprocess(frame)
            raw = detect_classical(pre, ignore_bottom, use_ocr, known=current,
                                   refresh=(n % classical.OCR_REFRESH == 0))   # detection sur CHAQUE frame
            tracker.update(raw)                                    # suivi + vote
            current = tracker.confirmed()
            # zoom "dernier panneau" : nouveau panneau (autre id ou autre label)
            # -> nouveau crop ; meme panneau -> on garde le crop le plus grand
            for d in current:
                if last_sign is None or d["id"] != last_sign["id"] or d["label"] != last_sign["label"]:
                    snap = sign_snapshot(frame, d)
                    if snap:
                        last_sign = snap
                else:
                    area = (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
                    if area > last_sign["area"] * 1.03:
                        snap = sign_snapshot(frame, d)
                        if snap:
                            last_sign = snap
            dt = time.time() - t
            t_proc += dt
            fps = 1 / (dt + 1e-6)

            timeline.append(tuple(d["label"] for d in current))
            if current:
                confirmed_frames += 1
            for d in current:
                seen[d["label"]] += 1
                if announced.get(d["id"]) != d["label"]:
                    announced[d["id"]] = d["label"]
                    events.append((n, sec, d["label"], d["id"]))
                    print(f'[frame {n} | {sec:.1f}s] Panneau detecte : {d["label"]}')
            if n % 200 == 0:
                tot = f"/{expected}" if expected > 0 else ""
                print(f"  ... {n}{tot} frames traitees ({n / max(t_proc, 1e-6):.1f} img/s)")

            view = frame.copy()
            if show_raw:
                for d in raw:
                    put(view, d["box"], d["label"], (0, 165, 255))
            for d in current:
                put(view, d["box"], d["label"], (0, 255, 0))
            view = np.hstack([view, build_panel(last_sign, view.shape[0])])

            if save:
                if writer is None:
                    h, w = view.shape[:2]
                    writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"),
                                             src_fps or 25.0, (w, h))
                out = view.copy()
                draw_panel(out, current, events, scale=out.shape[0] / 640)
                writer.write(out)

            if display:
                disp = fit(view)
                info = f"img {n}  {fps:.0f} img/s  delay {delay}ms  OCR {'on' if classical.OCR_AVAILABLE and use_ocr else 'off'}"
                draw_panel(disp, current, events, info)
                if not placed:
                    cv2.resizeWindow(WIN, disp.shape[1], disp.shape[0])
                    cv2.moveWindow(WIN, 10, 0)
                    placed = True
                cv2.imshow(WIN, disp)
                if show_masks:
                    ms = color_masks(pre, ignore_bottom)
                    cv2.imshow("masques", fit(cv2.merge([ms["bleu"], ms["jaune"], ms["rouge"]])))

        if display:
            k = cv2.waitKey(delay) & 0xFF
            if k == 27:
                quit_requested = True
                break
            elif k == ord(" "):
                paused = not paused
            elif k == ord("+"):
                delay = max(1, delay // 2)
            elif k == ord("-"):
                delay = min(1000, delay * 2 if delay > 1 else 20)
            elif k == ord("d"):
                show_raw = not show_raw
            elif k == ord("m"):
                show_masks = not show_masks
                if not show_masks:
                    cv2.destroyWindow("masques")

    cap.release()
    if writer:
        writer.release()
    if display:
        cv2.destroyAllWindows()
    if n == 0:
        raise SystemExit(f"Aucune frame lue dans '{source}' (fichier vide ou codec non lisible).")
    stopped_early = expected > 0 and n < 0.95 * expected and not max_frames and not quit_requested
    return {"frames": n, "expected": expected, "ips": n / max(t_proc, 1e-6),
            "confirmed_frames": confirmed_frames, "seen": seen, "events": events, "timeline": timeline,
            "interrupted": stopped_early}


def process_image(path, ignore_bottom, use_ocr, display=True):
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Image introuvable ou illisible : {path}")
    frame = resize_for_detection(frame)
    dets = detect_classical(preprocess(frame), ignore_bottom, use_ocr)
    for d in dets:
        print(d)
        put(frame, d["box"], d["label"], (0, 255, 0))
    if display:
        disp = fit(frame)
        draw_panel(disp, dets, [])
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, disp.shape[1], disp.shape[0])
        cv2.imshow(WIN, disp)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return dets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", default="videos/test.mp4", help="video, image, ou 0 (webcam)")
    ap.add_argument("--delay", type=int, default=1, help="ms entre 2 frames (1 = max, 100 = ralenti)")
    ap.add_argument("--ignore-bottom", type=float, default=classical.IGNORE_BOTTOM,
                    help="part du bas de l'image ignoree, 0..0.9 (defaut 0 = toute l'image)")
    ap.add_argument("--no-ocr", action="store_true", help="desactive la lecture de vitesse")
    ap.add_argument("--no-display", action="store_true", help="pas de fenetre (traitement seul)")
    ap.add_argument("--save", default=None, help="enregistre la video annotee (ex: out.mp4)")
    ap.add_argument("--max-frames", type=int, default=None, help="s'arrete apres N frames")
    args = ap.parse_args()
    if not 0.0 <= args.ignore_bottom <= 0.9:
        raise SystemExit("--ignore-bottom doit etre entre 0 et 0.9")

    print(classical.OCR_MESSAGE if not args.no_ocr else "OCR desactive (--no-ocr)")
    src = int(args.source) if args.source.isdigit() else args.source

    if isinstance(src, str) and src.lower().endswith(IMAGE_EXT):
        process_image(src, args.ignore_bottom, not args.no_ocr, not args.no_display)
        return

    res = process(src, not args.no_display, max(args.delay, 1), args.ignore_bottom,
                  not args.no_ocr, args.save, args.max_frames)
    print(f"\n{res['frames']} frames traitees"
          + (f" sur {res['expected']}" if res["expected"] > 0 else "")
          + f" a {res['ips']:.1f} img/s ; panneau affiche sur {res['confirmed_frames']} frames.")
    if res["interrupted"]:
        print("[!] Lecture interrompue avant la fin (codec ou fichier abime ?).")
    print("Resume des panneaux detectes :")
    if not res["events"]:
        print("  (aucun) -> lance debug_frame.py / tune_hsv.py sur une frame avec panneau")
    for n_, sec_, label, uid in res["events"]:
        print(f"  frame {n_:>5} ({sec_:5.1f}s)  {label}   [panneau #{uid}]")


if __name__ == "__main__":
    main()
