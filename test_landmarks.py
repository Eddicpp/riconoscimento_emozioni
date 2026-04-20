"""
test_landmarks.py

Mostra immagine con landmark MediaPipe disegnati sopra.
Evidenzia in colori diversi: bocca, occhi, sopracciglia.

Usage:
    python test_landmarks.py --image foto.jpg
    python test_landmarks.py --image archive/train/happy/im0.png
    python test_landmarks.py --webcam   (usa webcam live)
"""

import argparse
import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.core import base_options as mp_base

MODEL_PATH = Path("face_landmarker.task")
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# ── Colori BGR ────────────────────────────────────────────────────────────────
COLOR_ALL    = (180, 180, 180)  # grigio — tutti i punti
COLOR_MOUTH  = (0,   200, 255)  # giallo — bocca
COLOR_EYES   = (255, 100,   0)  # blu    — occhi
COLOR_BROWS  = (0,   255, 100)  # verde  — sopracciglia
COLOR_TEXT   = (255, 255, 255)  # bianco — testo

# ── Indici regioni ────────────────────────────────────────────────────────────
MOUTH_IDX  = [0, 13, 14, 17, 61, 78, 87, 91, 95, 146, 178, 181,
              184, 191, 267, 269, 270, 291, 308, 310, 311, 312,
              314, 317, 321, 324, 375, 402, 405, 409, 415]
EYE_L_IDX  = [33, 133, 144, 145, 153, 154, 155, 157, 158, 159,
              160, 161, 163, 173, 246]
EYE_R_IDX  = [249, 263, 362, 373, 374, 380, 381, 382, 384, 385,
              386, 387, 388, 390, 398, 466]
BROW_L_IDX = [46, 52, 53, 55, 65, 66, 70, 107, 336]
BROW_R_IDX = [276, 282, 283, 285, 295, 296, 300, 334, 296]

# ── Indici feature calcolate (per etichette overlay) ─────────────────────────
IDX_CHEEK_L      = 234
IDX_CHEEK_R      = 454
IDX_MOUTH_TOP    = 13
IDX_MOUTH_BOTTOM = 14
IDX_MOUTH_LEFT   = 61
IDX_MOUTH_RIGHT  = 291
IDX_EYE_L_TOP    = 159
IDX_EYE_L_BOT    = 145
IDX_EYE_R_TOP    = 386
IDX_EYE_R_BOT    = 374
IDX_BROW_L_MID   = 52
IDX_BROW_R_MID   = 282
IDX_BROW_L_INNER = 46
IDX_BROW_R_INNER = 276


def dist(p1, p2) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def download_model() -> None:
    if MODEL_PATH.exists():
        return
    print("Download modello MediaPipe (~30MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download completato.")


def build_detector(mode: mp_vision.RunningMode) -> FaceLandmarker:
    download_model()
    options = FaceLandmarkerOptions(
        base_options=mp_base.BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        running_mode=mode,
    )
    return FaceLandmarker.create_from_options(options)


def draw_landmarks(frame: "np.ndarray", landmarks) -> "np.ndarray":
    """
    Disegna tutti i landmark sul frame.
    Colori diversi per regione: bocca=giallo, occhi=blu, sopracciglia=verde.
    """
    h, w = frame.shape[:2]

    def to_px(lm):
        return (int(lm.x * w), int(lm.y * h))

    # Tutti i punti in grigio (piccoli)
    for i, lm in enumerate(landmarks):
        px = to_px(lm)
        cv2.circle(frame, px, 1, COLOR_ALL, -1)

    # Regioni colorate (più grandi)
    for idx in MOUTH_IDX:
        cv2.circle(frame, to_px(landmarks[idx]), 3, COLOR_MOUTH, -1)
    for idx in EYE_L_IDX + EYE_R_IDX:
        cv2.circle(frame, to_px(landmarks[idx]), 3, COLOR_EYES, -1)
    for idx in BROW_L_IDX + BROW_R_IDX:
        cv2.circle(frame, to_px(landmarks[idx]), 3, COLOR_BROWS, -1)

    # ── Linee feature principali ──────────────────────────────────────────────
    def line(i1, i2, color, thickness=1):
        cv2.line(frame, to_px(landmarks[i1]), to_px(landmarks[i2]), color, thickness)

    # Bocca: apertura verticale
    line(IDX_MOUTH_TOP, IDX_MOUTH_BOTTOM, COLOR_MOUTH, 2)
    # Bocca: larghezza
    line(IDX_MOUTH_LEFT, IDX_MOUTH_RIGHT, COLOR_MOUTH, 2)
    # Occhio sx: apertura
    line(IDX_EYE_L_TOP, IDX_EYE_L_BOT, COLOR_EYES, 2)
    # Occhio dx: apertura
    line(IDX_EYE_R_TOP, IDX_EYE_R_BOT, COLOR_EYES, 2)
    # Sopracciglia: altezza sx
    line(IDX_BROW_L_MID, IDX_EYE_L_TOP, COLOR_BROWS, 2)
    # Sopracciglia: altezza dx
    line(IDX_BROW_R_MID, IDX_EYE_R_TOP, COLOR_BROWS, 2)
    # Sopracciglia: aggrottamento
    line(IDX_BROW_L_INNER, IDX_BROW_R_INNER, (0, 180, 255), 2)

    # ── Calcola e mostra feature numeriche ───────────────────────────────────
    fw = dist(to_px(landmarks[IDX_CHEEK_L]), to_px(landmarks[IDX_CHEEK_R]))
    if fw > 1e-3:
        mouth_open  = dist(to_px(landmarks[IDX_MOUTH_TOP]),
                           to_px(landmarks[IDX_MOUTH_BOTTOM])) / fw
        mouth_width = dist(to_px(landmarks[IDX_MOUTH_LEFT]),
                           to_px(landmarks[IDX_MOUTH_RIGHT])) / fw
        eye_l_open  = dist(to_px(landmarks[IDX_EYE_L_TOP]),
                           to_px(landmarks[IDX_EYE_L_BOT])) / fw
        brow_frown  = dist(to_px(landmarks[IDX_BROW_L_INNER]),
                           to_px(landmarks[IDX_BROW_R_INNER])) / fw

        lines = [
            f"mouth_open:  {mouth_open:.3f}",
            f"mouth_width: {mouth_width:.3f}",
            f"eye_l_open:  {eye_l_open:.3f}",
            f"brow_frown:  {brow_frown:.3f}",
        ]
        for i, txt in enumerate(lines):
            cv2.putText(frame, txt, (10, 25 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1, cv2.LINE_AA)

    # Legenda colori
    legend = [
        (COLOR_MOUTH, "bocca"),
        (COLOR_EYES,  "occhi"),
        (COLOR_BROWS, "sopracciglia"),
    ]
    for i, (color, label) in enumerate(legend):
        x, y = w - 160, 20 + i * 22
        cv2.circle(frame, (x, y), 6, color, -1)
        cv2.putText(frame, label, (x + 14, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1, cv2.LINE_AA)

    return frame


def run_image(image_path: Path) -> None:
    detector = build_detector(mp_vision.RunningMode.IMAGE)

    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        print(f"Errore: immagine non trovata: {image_path}")
        return

    # Resize per visualizzazione (mantieni proporzioni)
    h, w = img_bgr.shape[:2]
    scale = min(800 / w, 800 / h)
    img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = detector.detect(mp_image)

    if not result.face_landmarks:
        print("Nessun viso rilevato nell'immagine.")
        cv2.imshow("Landmark", img_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    frame = draw_landmarks(img_bgr, result.face_landmarks[0])
    detector.close()

    cv2.imshow("Landmark — premi un tasto per chiudere", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam() -> None:
    detector = build_detector(mp_vision.RunningMode.IMAGE)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Errore: webcam non disponibile.")
        return

    print("Webcam attiva — premi Q per uscire.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        result = detector.detect(mp_image)

        if result.face_landmarks:
            frame = draw_landmarks(frame, result.face_landmarks[0])
        else:
            cv2.putText(frame, "Nessun viso rilevato", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Landmark live — Q per uscire", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",  type=Path, help="Percorso immagine da testare")
    group.add_argument("--webcam", action="store_true", help="Usa webcam live")
    args = parser.parse_args()

    if args.webcam:
        run_webcam()
    else:
        if not args.image.exists():
            print(f"Immagine non trovata: {args.image}")
            return
        run_image(args.image)


if __name__ == "__main__":
    main()
