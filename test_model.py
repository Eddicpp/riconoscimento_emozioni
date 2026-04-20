"""
test_model.py

Testa il modello finale (stacking_full) su immagine singola o webcam live.
Mostra:
  - Viso rilevato con bounding box
  - Emozione predetta con barra probabilità
  - Predizioni da ogni modello separatamente

Usage:
    python test_model.py --image foto.jpg
    python test_model.py --webcam
"""

import argparse
import logging
import pickle
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.core import base_options as mp_base
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# Aggiunge models/ al path per importare base e FERNet
sys.path.insert(0, str(Path(__file__).parent / "models"))
from base import SAVED_DIR, EMOTION_NAMES, FEATURE_COLS

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = Path("face_landmarker.task")
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "face_landmarker/face_landmarker/float16/1/face_landmarker.task")

# Colori per emozione (BGR)
EMOTION_COLORS = {
    "angry":    (0,   0,   220),
    "disgust":  (0,   140, 0  ),
    "fear":     (180, 0,   180),
    "happy":    (0,   200, 0  ),
    "sad":      (200, 80,  0  ),
    "surprise": (0,   200, 200),
    "neutral":  (160, 160, 160),
}


# ── CNN model ─────────────────────────────────────────────────────────────────

class FERNet(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256*3*3, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ── Feature geometriche (stesso calcolo di extract_landmarks.py) ──────────────

import math

IDX_CHEEK_L, IDX_CHEEK_R       = 234, 454
IDX_FOREHEAD, IDX_CHIN          = 10, 152
IDX_M_TOP, IDX_M_BOT            = 13, 14
IDX_M_LEFT, IDX_M_RIGHT         = 61, 291
IDX_M_TOP_O, IDX_M_BOT_O        = 0, 17
IDX_EL_TOP, IDX_EL_BOT          = 159, 145
IDX_EL_L, IDX_EL_R              = 33, 133
IDX_ER_TOP, IDX_ER_BOT          = 386, 374
IDX_ER_L, IDX_ER_R              = 362, 263
IDX_BL_INN, IDX_BL_MID, IDX_BL_OUT = 46, 52, 55
IDX_BR_INN, IDX_BR_MID, IDX_BR_OUT = 276, 282, 285
IDX_NOSE_L, IDX_NOSE_R          = 129, 358
IDX_NOSE_TIP, IDX_NOSE_BASE     = 1, 2
IDX_CHEEK_TOP_L, IDX_CHEEK_TOP_R = 116, 345
IDX_CHIN_L, IDX_CHIN_R          = 136, 365


def dist(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def get_xy(landmarks, idx):
    lm = landmarks[idx]
    return (lm.x, lm.y)

def midpoint(p1, p2):
    return ((p1[0]+p2[0])/2, (p1[1]+p2[1])/2)


def extract_features(landmarks) -> np.ndarray | None:
    cheek_l    = get_xy(landmarks, IDX_CHEEK_L)
    cheek_r    = get_xy(landmarks, IDX_CHEEK_R)
    face_width = dist(cheek_l, cheek_r)
    if face_width < 1e-6:
        return None
    fw = face_width

    forehead = get_xy(landmarks, IDX_FOREHEAD)
    chin     = get_xy(landmarks, IDX_CHIN)
    fh       = dist(forehead, chin)
    if fh < 1e-6:
        fh = fw

    m_top   = get_xy(landmarks, IDX_M_TOP)
    m_bot   = get_xy(landmarks, IDX_M_BOT)
    m_left  = get_xy(landmarks, IDX_M_LEFT)
    m_right = get_xy(landmarks, IDX_M_RIGHT)
    m_top_o = get_xy(landmarks, IDX_M_TOP_O)
    m_bot_o = get_xy(landmarks, IDX_M_BOT_O)

    mouth_open   = dist(m_top, m_bot) / fw
    mouth_open2  = dist(m_top_o, m_bot_o) / fw
    mouth_width  = dist(m_left, m_right) / fw
    mouth_ar     = mouth_open / (mouth_width + 1e-6)
    center_y     = (m_top[1] + m_bot[1]) / 2
    corner_curve = (center_y - (m_left[1] + m_right[1]) / 2) / fw
    mouth_asym   = abs(m_left[1] - m_right[1]) / fw

    el_top = get_xy(landmarks, IDX_EL_TOP)
    el_bot = get_xy(landmarks, IDX_EL_BOT)
    el_l   = get_xy(landmarks, IDX_EL_L)
    el_r   = get_xy(landmarks, IDX_EL_R)
    er_top = get_xy(landmarks, IDX_ER_TOP)
    er_bot = get_xy(landmarks, IDX_ER_BOT)
    er_l   = get_xy(landmarks, IDX_ER_L)
    er_r   = get_xy(landmarks, IDX_ER_R)

    eye_l_open = dist(el_top, el_bot) / fw
    eye_r_open = dist(er_top, er_bot) / fw
    eye_l_ar   = eye_l_open / (dist(el_l, el_r) / fw + 1e-6)
    eye_r_ar   = eye_r_open / (dist(er_l, er_r) / fw + 1e-6)
    eye_avg_ar = (eye_l_ar + eye_r_ar) / 2
    eye_asym   = abs(eye_l_open - eye_r_open) / fw

    bl_mid = get_xy(landmarks, IDX_BL_MID)
    br_mid = get_xy(landmarks, IDX_BR_MID)
    bl_inn = get_xy(landmarks, IDX_BL_INN)
    br_inn = get_xy(landmarks, IDX_BR_INN)
    bl_out = get_xy(landmarks, IDX_BL_OUT)
    br_out = get_xy(landmarks, IDX_BR_OUT)

    brow_l_height = dist(bl_mid, el_top) / fw
    brow_r_height = dist(br_mid, er_top) / fw
    brow_avg_h    = (brow_l_height + brow_r_height) / 2
    brow_frown    = dist(bl_inn, br_inn) / fw
    brow_asym     = abs(brow_l_height - brow_r_height) / fw
    brow_l_tilt   = (bl_inn[1] - bl_out[1]) / fw
    brow_r_tilt   = (br_inn[1] - br_out[1]) / fw

    nose_l    = get_xy(landmarks, IDX_NOSE_L)
    nose_r    = get_xy(landmarks, IDX_NOSE_R)
    nose_tip  = get_xy(landmarks, IDX_NOSE_TIP)
    nose_base = get_xy(landmarks, IDX_NOSE_BASE)
    nose_width     = dist(nose_l, nose_r) / fw
    nose_tip_raise = (nose_base[1] - nose_tip[1]) / fh

    ct_l = get_xy(landmarks, IDX_CHEEK_TOP_L)
    ct_r = get_xy(landmarks, IDX_CHEEK_TOP_R)
    cheek_l_raise = dist(ct_l, el_bot) / fw
    cheek_r_raise = dist(ct_r, er_bot) / fw
    cheek_avg     = (cheek_l_raise + cheek_r_raise) / 2

    face_center_y = (forehead[1] + chin[1]) / 2
    chin_drop     = (chin[1] - face_center_y) / fh

    eye_center_l   = midpoint(el_l, el_r)
    eye_center_r   = midpoint(er_l, er_r)
    eye_distance   = dist(eye_center_l, eye_center_r) / fw
    mouth_eye_ratio = mouth_width / (eye_distance + 1e-6)
    open_brow_ratio = mouth_open * brow_avg_h

    # tristezza
    lip_bot_l   = get_xy(landmarks, 146)
    lip_bot_r   = get_xy(landmarks, 375)
    lip_pout    = ((lip_bot_l[1] + lip_bot_r[1]) / 2 - m_bot[1]) / fw
    brow_l_peak = get_xy(landmarks, 53)
    brow_r_peak = get_xy(landmarks, 283)
    brow_sad_l  = (bl_mid[1] - brow_l_peak[1]) / fw
    brow_sad_r  = (br_mid[1] - brow_r_peak[1]) / fw
    brow_sad    = (brow_sad_l + brow_sad_r) / 2
    sad_mouth   = ((m_left[1] + m_right[1]) / 2 - ((m_top[1] + m_bot[1]) / 2)) / fw
    lower_lid_l = get_xy(landmarks, 253)
    lower_lid_r = get_xy(landmarks, 380)
    eye_droop_l = (lower_lid_l[1] - el_bot[1]) / fw
    eye_droop_r = (lower_lid_r[1] - er_bot[1]) / fw
    eye_droop   = (eye_droop_l + eye_droop_r) / 2
    sad_score   = sad_mouth + brow_sad * 0.5 + lip_pout * 0.3

    return np.array([
        mouth_open, mouth_open2, mouth_width, mouth_ar,
        corner_curve, mouth_asym,
        eye_l_open, eye_r_open, eye_l_ar, eye_r_ar,
        eye_avg_ar, eye_asym,
        brow_l_height, brow_r_height, brow_avg_h, brow_frown,
        brow_asym, brow_l_tilt, brow_r_tilt,
        nose_width, nose_tip_raise,
        cheek_l_raise, cheek_r_raise, cheek_avg,
        chin_drop,
        mouth_eye_ratio, open_brow_ratio,
        # tristezza
        lip_pout, brow_sad, sad_mouth, eye_droop, sad_score,
    ], dtype=np.float32)


# ── Caricamento modelli ───────────────────────────────────────────────────────

def load_models():
    log.info("Caricamento modelli...")

    def load_pkl(name):
        with open(SAVED_DIR / name, "rb") as f:
            return pickle.load(f)

    rf      = load_pkl("random_forest.pkl")
    xgb     = load_pkl("xgboost.pkl")
    nn_m    = load_pkl("neural_net.pkl")
    scaler  = load_pkl("scaler_rf.pkl")
    meta    = load_pkl("stacking_full.pkl")

    cnn = FERNet().to(DEVICE)
    cnn.load_state_dict(torch.load(SAVED_DIR / "cnn_model.pth", map_location=DEVICE))
    cnn.eval()

    log.info("Modelli caricati.")
    return rf, xgb, nn_m, scaler, cnn, meta


def download_mediapipe_model():
    if MODEL_PATH.exists():
        return
    log.info("Download modello MediaPipe...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def build_detector():
    download_mediapipe_model()
    options = FaceLandmarkerOptions(
        base_options=mp_base.BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        running_mode=mp_vision.RunningMode.IMAGE,
    )
    return FaceLandmarker.create_from_options(options)


# ── Inferenza ─────────────────────────────────────────────────────────────────

CNN_TRANSFORM = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


def predict(frame_bgr, detector, rf, xgb, nn_m, scaler, cnn, meta):
    """
    Ritorna dict con predizioni di ogni modello e finale.
    """
    h, w = frame_bgr.shape[:2]
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result  = detector.detect(mp_img)

    if not result.face_landmarks:
        return None

    landmarks = result.face_landmarks[0]

    # Bounding box viso
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    x1, y1 = max(0, int(min(xs))-10), max(0, int(min(ys))-10)
    x2, y2 = min(w, int(max(xs))+10), min(h, int(max(ys))+10)

    # Crop viso e ri-analizza con MediaPipe su crop 224x224
    # → feature geometriche calcolate su immagine simile a FER2013
    face_crop_bgr = frame_bgr[y1:y2, x1:x2]
    if face_crop_bgr.size == 0:
        return None
    face_crop_bgr = cv2.resize(face_crop_bgr, (224, 224))
    face_crop_rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
    mp_img_crop   = mp.Image(image_format=mp.ImageFormat.SRGB, data=face_crop_rgb)
    result_crop   = detector.detect(mp_img_crop)

    if not result_crop.face_landmarks:
        return None

    # Usa landmark del crop per feature geometriche
    landmarks = result_crop.face_landmarks[0]

    # Feature geometriche → sklearn
    features = extract_features(landmarks)
    if features is None:
        return None
    features_scaled = scaler.transform(features.reshape(1, -1))

    rf_probs  = rf.predict_proba(features_scaled)[0]
    xgb_probs = xgb.predict_proba(features_scaled)[0]
    nn_probs  = nn_m.predict_proba(features_scaled)[0]

    # CNN su crop viso
    face_crop = frame_bgr[y1:y2, x1:x2]
    if face_crop.size == 0:
        return None
    # Preprocessing su crop viso — aumenta contrasto e nitidezza
    face_gray  = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    clahe      = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    face_gray  = clahe.apply(face_gray)
    kernel     = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    face_gray  = cv2.filter2D(face_gray, -1, kernel)
    gamma      = 0.8
    face_gray  = np.power(face_gray / 255.0, gamma) * 255
    face_gray  = np.clip(face_gray, 0, 255).astype(np.uint8)

    pil_face   = Image.fromarray(face_gray)
    cnn_input  = CNN_TRANSFORM(pil_face).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        cnn_probs = torch.softmax(cnn(cnn_input), dim=1).cpu().numpy()[0]

    # Stacking finale
    meta_x      = np.hstack([rf_probs, xgb_probs, nn_probs, cnn_probs]).reshape(1, -1)
    final_probs = meta.predict_proba(meta_x)[0]
    final_idx   = final_probs.argmax()

    return {
        "bbox":        (x1, y1, x2, y2),
        "final_idx":   final_idx,
        "final_probs": final_probs,
        "per_model": {
            "RF":  EMOTION_NAMES[rf_probs.argmax()],
            "XGB": EMOTION_NAMES[xgb_probs.argmax()],
            "NN":  EMOTION_NAMES[nn_probs.argmax()],
            "CNN": EMOTION_NAMES[cnn_probs.argmax()],
        }
    }


# ── Rendering overlay ─────────────────────────────────────────────────────────

def draw_results(frame, pred: dict) -> None:
    if pred is None:
        cv2.putText(frame, "Nessun viso", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return

    x1, y1, x2, y2 = pred["bbox"]
    emotion         = EMOTION_NAMES[pred["final_idx"]]
    color           = EMOTION_COLORS[emotion]

    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Etichetta emozione grande
    label = f"{emotion.upper()}  {pred['final_probs'][pred['final_idx']]*100:.0f}%"
    cv2.putText(frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # Barre probabilità
    bar_x = 10
    bar_y = 30
    for i, name in enumerate(EMOTION_NAMES):
        prob  = pred["final_probs"][i]
        c     = EMOTION_COLORS[name]
        bw    = int(prob * 150)
        cv2.rectangle(frame, (bar_x, bar_y + i*22),
                      (bar_x + bw, bar_y + i*22 + 16), c, -1)
        cv2.putText(frame, f"{name:8s} {prob*100:4.1f}%",
                    (bar_x + 155, bar_y + i*22 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

    # Predizioni singoli modelli
    y_off = bar_y + len(EMOTION_NAMES) * 22 + 15
    cv2.putText(frame, "Modelli:", (bar_x, y_off),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    for i, (mname, mpred) in enumerate(pred["per_model"].items()):
        mc = EMOTION_COLORS[mpred]
        cv2.putText(frame, f"{mname}: {mpred}",
                    (bar_x, y_off + 18 + i*18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, mc, 1)


# ── Modalità immagine ─────────────────────────────────────────────────────────

def run_image(image_path: Path, models) -> None:
    rf, xgb, nn_m, scaler, cnn, meta = models
    detector = build_detector()

    frame = cv2.imread(str(image_path))
    if frame is None:
        log.error(f"Immagine non trovata: {image_path}")
        return

    # Scala per visualizzazione
    h, w = frame.shape[:2]
    scale = min(900/w, 700/h)
    frame = cv2.resize(frame, (int(w*scale), int(h*scale)))

    pred = predict(frame, detector, rf, xgb, nn_m, scaler, cnn, meta)
    draw_results(frame, pred)
    detector.close()

    if pred:
        log.info(f"Emozione: {EMOTION_NAMES[pred['final_idx']].upper()}")
        for m, p in pred["per_model"].items():
            log.info(f"  {m}: {p}")

    cv2.imshow("EmotionMesh — premi tasto per chiudere", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ── Modalità webcam ───────────────────────────────────────────────────────────

def run_webcam(models) -> None:
    rf, xgb, nn_m, scaler, cnn, meta = models
    detector = build_detector()
    cap      = cv2.VideoCapture(0)

    if not cap.isOpened():
        log.error("Webcam non disponibile.")
        return

    log.info("Webcam attiva — premi Q per uscire.")
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Predizione ogni 2 frame per performance
        if frame_count % 2 == 0:
            pred = predict(frame, detector, rf, xgb, nn_m, scaler, cnn, meta)

        draw_results(frame, pred)
        frame_count += 1

        cv2.imshow("EmotionMesh — Q per uscire", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",  type=Path, help="Immagine da analizzare")
    group.add_argument("--webcam", action="store_true", help="Webcam live")
    args = parser.parse_args()

    models = load_models()

    if args.webcam:
        run_webcam(models)
    else:
        if not args.image.exists():
            log.error(f"Immagine non trovata: {args.image}")
            return
        run_image(args.image, models)


if __name__ == "__main__":
    main()
