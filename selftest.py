"""Auto-test sur donnees SYNTHETIQUES (pas de vraies videos de route).
  python selftest.py
Verifie : compilation, detection par forme, resolutions variees, panneau en bas,
perspective, anneau casse, jour->nuit, suivi (trous/occlusion), lecture des
chiffres active/desactivee,
outils HSV. Affiche rappel / fausses alertes par video.
"""
import os
import py_compile
import sys
import tempfile

import cv2
import numpy as np

import classical as C
import make_test_image as G
import test_classical as T
import tune_hsv
from preprocess import preprocess, resize_for_detection
from tracker import HOLD, MAX_MISSED, Tracker

HERE = os.path.dirname(os.path.abspath(__file__))
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def expected_label(gt, ocr=None):
    """Si l'OCR est absent/desactive, un cercle rouge ne peut pas porter sa valeur."""
    ocr = C.OCR_AVAILABLE if ocr is None else ocr
    if gt and gt.startswith("Limite") and not ocr:
        return C.GENERIC_RED_CIRCLE
    return gt


def test_compile():
    bad = []
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".py"):
            try:
                py_compile.compile(os.path.join(HERE, f), doraise=True)
            except py_compile.PyCompileError as e:
                bad.append(f"{f}: {e}")
    check("tous les .py compilent", not bad, "; ".join(bad))


def test_static_shapes():
    rng = np.random.default_rng(5)
    for kind, text, want in [("speed", "50", "Limite 50 km/h"), ("stop", "", "STOP"), ("danger", "", "Danger"),
                             ("yield", "", "Cedez le passage"), ("blue_round", "", "Obligation"),
                             ("blue_rect", "", "Indication"), ("priority", "", "Priorite")]:
        for pos in ((0.5, 0.40), (0.5, 0.85)):          # milieu ET bas de l'image
            sc = G.make_scene(960, 720, rng)
            G.paste_sign(sc, kind, text, pos[0] * 960, pos[1] * 720, 110)
            labels = [d["label"] for d in C.detect_classical(preprocess(sc))]
            exp = expected_label(want)
            check(f"image fixe {kind} a y={pos[1]}", exp in labels, f"labels={labels}")


def test_sign_on_red_wall():
    """Panneau colle a un mur de briques rouges (anneau fusionne dans le masque)."""
    rng = np.random.default_rng(8)
    for text, size in (("50", 110), ("90", 70)):
        sc = G.make_scene(960, 720, rng)
        cv2.rectangle(sc, (250, 150), (800, 420), (55, 85, 175), -1)
        G.paste_sign(sc, "speed", text, 520, 300, size)
        labels = [d["label"] for d in C.detect_classical(preprocess(sc))]
        exp = expected_label(f"Limite {text} km/h")
        check(f"panneau {text} (d={size}px) devant un mur rouge", exp in labels, f"labels={labels}")


def draw_red_car(sc, x, y, w, h):
    """Arriere de voiture rouge : carrosserie arrondie, vitre sombre, feux, plaque."""
    cv2.ellipse(sc, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, (45, 45, 185), -1)
    cv2.rectangle(sc, (x + w // 5, y + h // 6), (x + 4 * w // 5, y + h // 2), (50, 40, 40), -1)
    cv2.rectangle(sc, (x + w // 12, y + h // 2), (x + w // 5, y + 2 * h // 3), (30, 30, 230), -1)
    cv2.rectangle(sc, (x + 4 * w // 5, y + h // 2), (x + 11 * w // 12, y + 2 * h // 3), (30, 30, 230), -1)
    cv2.rectangle(sc, (x + 2 * w // 5, y + 3 * h // 5), (x + 3 * w // 5, y + 2 * h // 3), (200, 200, 200), -1)


def test_facade_window():
    """Fenetre/element clair sur facade rouge : ne doit PAS devenir un panneau."""
    rng = np.random.default_rng(3)
    for kind in ("rect", "ellipse", "arch"):
        sc = G.make_scene(960, 720, rng)
        cv2.rectangle(sc, (200, 120), (700, 520), (60, 60, 170), -1)   # facade rougeatre
        if kind == "rect":
            cv2.rectangle(sc, (380, 240), (540, 380), (235, 235, 235), -1)
        elif kind == "ellipse":
            cv2.ellipse(sc, (460, 310), (70, 55), 0, 0, 360, (235, 235, 235), -1)
        else:
            cv2.rectangle(sc, (390, 250), (530, 400), (235, 235, 235), -1)
            cv2.circle(sc, (460, 250), 70, (235, 235, 235), -1)
        labels = [d["label"] for d in C.detect_classical(preprocess(sc))]
        check(f"facade rouge + {kind} clair -> pas de panneau", not labels, f"labels={labels}")


def test_red_car():
    rng = np.random.default_rng(9)
    for (w, h) in ((170, 130), (110, 90), (260, 200)):
        sc = G.make_scene(960, 720, rng)
        draw_red_car(sc, 380, 380, w, h)
        labels = [d["label"] for d in C.detect_classical(preprocess(sc))]
        check(f"voiture rouge {w}x{h} -> pas de panneau", not labels, f"labels={labels}")


def test_false_positives_static():
    rng = np.random.default_rng(6)
    sc = G.make_scene(960, 720, rng)                     # decor seul (briques, taxi, feu, ciel)
    labels = [d["label"] for d in C.detect_classical(preprocess(sc))]
    check("decor sans panneau -> aucune detection", not labels, f"labels={labels}")


def run_videos(use_ocr):
    tmp = tempfile.mkdtemp()
    for spec in G.video_specs():
        name = spec[0]
        path = os.path.join(tmp, name + ".mp4")
        truth = G.render_video(path, spec)
        res = T.process(path, display=False, use_ocr=use_ocr)
        tl = res["timeline"]
        vis = [i for i, g in enumerate(truth) if g]
        hit = sum(1 for i in vis if expected_label(truth[i], use_ocr and C.OCR_AVAILABLE) in tl[i])
        near = set()
        for i in vis:
            near.update(range(max(0, i - MAX_MISSED), i + MAX_MISSED + 1))
        far = [i for i in range(len(truth)) if i not in near]
        fp = sum(1 for i in far if tl[i])
        recall = hit / max(len(vis), 1)
        mode = "OCR" if use_ocr else "sans OCR"
        check(f"video {name} [{mode}] {spec[1]}x{spec[2]}@{spec[3]}fps",
              res["frames"] == spec[4] and recall >= 0.75 and fp == 0,
              f"frames lues={res['frames']}/{spec[4]} rappel={recall:.0%} fausses alertes (hors panneau)={fp}/{len(far)} "
              f"vitesse={res['ips']:.1f} img/s")


def test_tracker():
    t = Tracker()
    ids = set()
    for i in range(30):
        miss = i in (10, 11, 12)                          # 3 frames sans detection
        d = [] if miss else [{"box": (100 + 8 * i, 200, 150 + 9 * i, 250 + i), "shape": "cercle", "color": "rouge",
                              "label": "Limite 50 km/h" if i % 4 else "Interdiction", "speed": 50, "confidence": .8}]
        t.update(d)
        for c in t.confirmed():
            ids.add(c["id"])
        if i == 12:
            check("suivi : panneau conserve pendant un trou de 3 frames", len(t.confirmed()) == 1)
    check("suivi : un seul identifiant pour un panneau qui bouge/grossit", len(ids) == 1, f"ids={ids}")
    t2 = Tracker()
    for i in range(12):
        t2.update([{"box": (50, 50, 90, 90), "shape": "cercle", "color": "rouge", "label": "Danger", "speed": None, "confidence": .6}
                   if i in (0, 3, 7) else {"box": (300 + 40 * i, 90, 340 + 40 * i, 130), "shape": "cercle", "color": "rouge",
                                           "label": "Danger", "speed": None, "confidence": .6}])
    check("suivi : detection isolee (<3 votes) jamais affichee",
          all(c["box"][0] != 50 for c in t2.confirmed()))
    t3 = Tracker()
    t3.update([{"box": (10, 10, 50, 50), "shape": "cercle", "color": "rouge", "label": "X", "speed": None, "confidence": .5}])
    for _ in range(MAX_MISSED + 2):
        t3.update([])
    check("suivi : panneau oublie apres MAX_MISSED", not t3.tracks)


def test_errors():
    for bad, what in [("/nonexistent/video.mp4", "fichier absent")]:
        try:
            T.process(bad, display=False)
            check(f"erreur propre : {what}", False)
        except SystemExit as e:
            check(f"erreur propre : {what}", "introuvable" in str(e).lower())
    tmp = tempfile.mkdtemp()
    junk = os.path.join(tmp, "junk.mp4")
    open(junk, "wb").write(b"pas une video")
    try:
        T.process(junk, display=False)
        check("erreur propre : fichier corrompu", False)
    except SystemExit as e:
        check("erreur propre : fichier corrompu", "impossible" in str(e).lower() or "aucune frame" in str(e).lower(), str(e)[:60])


def test_resize():
    for w, h in [(320, 240), (640, 480), (1280, 720), (1080, 1920), (3840, 2160)]:
        out = resize_for_detection(np.zeros((h, w, 3), np.uint8))
        ratio_ok = abs(out.shape[1] / out.shape[0] - w / h) < 0.01
        long_ok = 960 <= max(out.shape[:2]) <= 1280
        check(f"resize {w}x{h} -> {out.shape[1]}x{out.shape[0]} (ratio conserve)", ratio_ok and long_ok)


def test_hsv_tools():
    txt = tune_hsv.format_ranges(C.HSV_RANGES)
    ns = {}
    exec(txt, ns)
    check("tune_hsv : le bloc imprime est du Python valide et identique a HSV_RANGES",
          ns["HSV_RANGES"] == {k: [tuple(map(tuple, r)) for r in v] for k, v in C.HSV_RANGES.items()})
    img = cv2.cvtColor(np.full((20, 20, 3), (0, 0, 220), np.uint8), cv2.COLOR_BGR2HSV)
    check("tune_hsv : masque rouge sur pixel rouge", tune_hsv.union_mask(img, C.HSV_RANGES["rouge"]).all())


if __name__ == "__main__":
    print(C.OCR_MESSAGE, "\n")
    test_compile()
    test_resize()
    test_static_shapes()
    test_sign_on_red_wall()
    test_facade_window()
    test_red_car()
    test_false_positives_static()
    test_tracker()
    test_hsv_tools()
    test_errors()
    run_videos(use_ocr=True)
    run_videos(use_ocr=False)
    print(f"\n{sum(results)}/{len(results)} tests OK")
    sys.exit(0 if all(results) else 1)
