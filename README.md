# Approche 2 - Vision classique : panneaux routiers (forme + couleur + chiffres + suivi)

## Installation (Windows)
    python -m venv venv
    venv\Scripts\activate
    pip install --default-timeout=100 --retries 10 -r requirements.txt

La lecture de la vitesse est 100% classique (OpenCV + NumPy, templates de chiffres
generes avec cv2.putText) : aucune dependance externe type Tesseract.

## Lancer sur N'IMPORTE QUELLE video
    python test_classical.py --source videos/cv.mp4
    python test_classical.py --source "C:\Users\moi\Videos\route.mp4" --delay 100
    python test_classical.py --source videos/cv.mp4 --no-display --save sortie.mp4
    python test_classical.py --source 0                (webcam)
Options : --delay ms (ralenti) | --ignore-bottom 0..0.9 | --no-ocr | --no-display |
          --save fichier.mp4 | --max-frames N
Touches : Echap quitter | ESPACE pause | + / - vitesse | d detections brutes | m masques

## Si un panneau n'est pas detecte
    python debug_frame.py --source videos/cv.mp4 --frame 190      (raison du rejet de chaque contour)
    python tune_hsv.py --source videos/cv.mp4                       (calibrage HSV, image ou video)
tune_hsv : choisis la frame (slider Frame, touches a/d/j/l), la couleur (slider Couleur),
regle les sliders jusqu'a ce que SEUL le panneau reste blanc, puis p (ou Echap) :
le bloc HSV_RANGES est affiche et ecrit dans hsv_calibration.txt -> a coller dans classical.py.

## Auto-test (donnees synthetiques)
    python selftest.py
    python make_test_image.py            (cree des videos synthetiques dans videos/)

## Fichiers
preprocess.py (resize sans deformation + flou + CLAHE) | classical.py (couleur->forme->chiffres) |
tracker.py (suivi + vote) | test_classical.py | debug_frame.py | tune_hsv.py |
make_test_image.py | selftest.py
