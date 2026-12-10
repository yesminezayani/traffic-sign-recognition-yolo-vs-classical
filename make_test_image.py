"""Genere des images/videos de test SYNTHETIQUES (pas de vraies routes !).
  python make_test_image.py            -> videos/sign.jpg, sign2.jpg, synthetic_*.mp4
Chaque scene contient du bruit, des objets pieges (briques rouges, taxi jaune,
feux arriere, ciel bleu), des panneaux qui bougent / changent de taille, des
variations de lumiere, un anneau casse et une perspective (ellipse).
"""
import os

import cv2
import numpy as np

RED, BLUE, WHITE, BLACK = (30, 30, 205), (190, 80, 10), (240, 240, 240), (25, 25, 25)


def draw_sign(kind, text=""):
    """Panneau sur un canevas 200x200 -> (image BGR, masque uint8)."""
    img = np.full((200, 200, 3), 0, np.uint8)
    m = np.zeros((200, 200), np.uint8)
    c = (100, 100)
    if kind in ("speed", "no_entry_like"):
        cv2.circle(img, c, 98, RED, -1); cv2.circle(m, c, 98, 255, -1)
        cv2.circle(img, c, 70, WHITE, -1)
        if text:
            s = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.4 if len(text) == 2 else 1.7, 8)[0]
            cv2.putText(img, text, (c[0] - s[0] // 2, c[1] + s[1] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.4 if len(text) == 2 else 1.7, BLACK, 8)
        else:
            cv2.line(img, (55, 145), (145, 55), BLACK, 14)
    elif kind == "stop":
        ang = np.deg2rad(22.5 + 45 * np.arange(8))
        pts = np.stack([100 + 98 * np.cos(ang), 100 + 98 * np.sin(ang)], 1).astype(np.int32)
        cv2.fillPoly(img, [pts], RED); cv2.fillPoly(m, [pts], 255)
        cv2.putText(img, "STOP", (30, 122), cv2.FONT_HERSHEY_SIMPLEX, 1.9, WHITE, 6)
    elif kind in ("danger", "yield"):
        s = 1 if kind == "danger" else -1
        pts = np.array([[100, 100 - s * 92], [100 - 98, 100 + s * 70], [100 + 98, 100 + s * 70]], np.int32)
        cv2.fillPoly(img, [pts], RED); cv2.fillPoly(m, [pts], 255)
        inner = ((pts - [100, 100]) * 0.58 + [100, 100 + s * 8]).astype(np.int32)
        cv2.fillPoly(img, [inner], WHITE)
        if kind == "danger":
            cv2.line(img, (100, 85), (100, 125), BLACK, 12); cv2.circle(img, (100, 145), 7, BLACK, -1)
    elif kind == "priority":
        pts = np.array([[100, 2], [198, 100], [100, 198], [2, 100]], np.int32)
        cv2.fillPoly(img, [pts], (0, 200, 240)); cv2.fillPoly(m, [pts], 255)
    elif kind == "blue_round":
        cv2.circle(img, c, 98, BLUE, -1); cv2.circle(m, c, 98, 255, -1)
        cv2.arrowedLine(img, (50, 120), (150, 70), WHITE, 14, tipLength=0.4)
    elif kind == "blue_rect":
        cv2.rectangle(img, (5, 5), (195, 195), BLUE, -1); cv2.rectangle(m, (5, 5), (195, 195), 255, -1)
        cv2.putText(img, "P", (50, 160), cv2.FONT_HERSHEY_SIMPLEX, 4.5, WHITE, 14)
    return img, m


def paste_sign(scene, kind, text, cx, cy, diameter, squeeze=1.0, ring_gap=0):
    """Colle un panneau (diametre en px, perspective 'squeeze', anneau casse)."""
    img, m = draw_sign(kind, text)
    if ring_gap:                                   # efface un secteur de l'anneau rouge
        cv2.ellipse(m, (100, 100), (100, 100), 0, -ring_gap / 2, ring_gap / 2, 0, -1)
    w, h = max(int(diameter * squeeze), 4), max(int(diameter), 4)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, scene.shape[1]), min(y0 + h, scene.shape[0])
    if xb <= xa or yb <= ya:
        return
    sub = img[ya - y0:yb - y0, xa - x0:xb - x0]
    mm = m[ya - y0:yb - y0, xa - x0:xb - x0]
    scene[ya:yb, xa:xb] = (sub * mm + scene[ya:yb, xa:xb] * (1 - mm)).astype(np.uint8)


def make_scene(w, h, rng, shift=0):
    """Decor : ciel, route, batiments + pieges (briques rouges, taxi jaune, feux)."""
    sc = np.zeros((h, w, 3), np.uint8)
    for y in range(h):
        t = y / h
        sc[y] = (np.array([235, 200, 150]) * (1 - t) + np.array([120, 120, 120]) * t) if t < 0.55 else (105, 108, 110)
    cv2.rectangle(sc, (int(w * .60) + shift, int(h * .25)), (int(w * .98) + shift, int(h * .56)), (150, 190, 215), -1)   # mur beige
    cv2.rectangle(sc, (int(w * .02) - shift, int(h * .12)), (int(w * .22) - shift, int(h * .24)), (55, 85, 175), -1)     # briques rouges (loin des panneaux)
    cv2.rectangle(sc, (int(w * .40), int(h * .60)), (int(w * .52), int(h * .66)), (30, 200, 230), -1)                    # taxi jaune
    cv2.circle(sc, (int(w * .45), int(h * .64)), max(int(w * .006), 3), (40, 40, 220), -1)                              # feu arriere
    cv2.rectangle(sc, (int(w * .12), int(h * .80)), (int(w * .22), int(h * .90)), (60, 60, 60), -1)
    noise = rng.normal(0, 3, sc.shape)
    return np.clip(sc + noise, 0, 255).astype(np.uint8)


def apply_light(frame, gain, blur=0):
    out = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    if blur:
        out = cv2.GaussianBlur(out, (blur, blur), 0)
    return out


def lerp(a, b, t):
    return a + (b - a) * t


def video_specs():
    """(nom, largeur, hauteur, fps, nb frames, fonction f(i,n)->liste d'objets)."""
    def v_landscape(i, n):                       # panneau 50 qui s'approche (droite), 3 frames masquees
        t = i / (n - 1)
        vis = not (50 <= i <= 52)
        return [dict(kind="speed", text="50", x=lerp(.68, .93, t), y=lerp(.42, .50, t),
                     d=lerp(.025, .13, t), squeeze=.85, visible=vis, gt="Limite 50 km/h")]

    def v_portrait(i, n):                        # video telephone, panneau 90 en BAS, perspective
        t = i / (n - 1)
        return [dict(kind="speed", text="90", x=lerp(.30, .15, t), y=lerp(.72, .86, t),
                     d=lerp(.07, .22, t), squeeze=.75, visible=True, gt="Limite 90 km/h")]

    def v_lowres_stop(i, n):                     # basse resolution, STOP
        t = i / (n - 1)
        return [dict(kind="stop", text="", x=lerp(.62, .82, t), y=lerp(.40, .48, t),
                     d=lerp(.07, .22, t), squeeze=1.0, visible=True, gt="STOP")]

    def v_night(i, n):                           # jour -> nuit : triangle puis panneau bleu, anneau casse
        t = i / (n - 1)
        if i < n // 2:
            u = i / (n // 2)
            return [dict(kind="danger", text="", x=lerp(.60, .85, u), y=lerp(.40, .46, u),
                         d=lerp(.045, .16, u), squeeze=.9, visible=True, gt="Danger")]
        u = (i - n // 2) / (n - n // 2)
        return [dict(kind="blue_round", text="", x=lerp(.30, .12, u), y=lerp(.45, .52, u),
                     d=lerp(.05, .17, u), squeeze=.9, visible=True, gt="Obligation")]

    def v_4k(i, n):
        return [dict(kind="speed", text="50", x=.75, y=.45, d=.10, squeeze=1, visible=True, gt="Limite 50 km/h")]

    return [
        ("landscape_720p", 1280, 720, 25, 120, v_landscape, lambda i, n: 1.0),
        ("portrait_phone", 1080, 1920, 30, 100, v_portrait, lambda i, n: 1.0),
        ("lowres_360p", 640, 360, 15, 60, v_lowres_stop, lambda i, n: 1.0),
        ("day_to_night_1080p", 1920, 1080, 25, 120, v_night, lambda i, n: lerp(1.0, 0.35, i / (n - 1))),
        ("uhd_4k", 3840, 2160, 10, 8, v_4k, lambda i, n: 1.0),
    ]


def render_video(path, spec, seed=0):
    """Ecrit la video ; retourne la verite terrain : liste (label ou None) par frame."""
    name, w, h, fps, n, objs, gain = spec
    rng = np.random.default_rng(seed)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter impossible : {path}")
    truth = []
    for i in range(n):
        scene = make_scene(w, h, rng, shift=int(i * w * 0.0005))
        label = None
        for o in objs(i, n):
            if o["visible"]:
                paste_sign(scene, o["kind"], o["text"], o["x"] * w, o["y"] * h,
                           o["d"] * w if w >= h else o["d"] * w, o["squeeze"],
                           ring_gap=70 if name == "day_to_night_1080p" and i % 4 == 0 and o["kind"] == "speed" else 0)
                label = o["gt"]
        writer.write(apply_light(scene, gain(i, n), blur=3 if i % 7 == 0 else 0))
        truth.append(label)
    writer.release()
    return truth


def main(out_dir="videos"):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(1)
    a = make_scene(960, 720, rng); paste_sign(a, "speed", "50", 480, 330, 120)
    cv2.imwrite(os.path.join(out_dir, "sign.jpg"), a)
    b = make_scene(960, 720, rng)
    for kind, text, x in (("speed", "90", 150), ("blue_round", "", 300), ("danger", "", 450), ("stop", "", 600), ("yield", "", 750)):
        paste_sign(b, kind, text, x, 330, 100)
    cv2.imwrite(os.path.join(out_dir, "sign2.jpg"), b)
    for spec in video_specs():
        render_video(os.path.join(out_dir, f"synthetic_{spec[0]}.mp4"), spec)
    print(f"OK : images et videos synthetiques ecrites dans {out_dir}/")


if __name__ == "__main__":
    main()
