"""
extract_landmarks.py

Estrae 35 feature geometriche da FER2013 con MediaPipe FaceLandmarker.

Feature aggiunte rispetto alla versione precedente:
  - Naso: arricciamento narici
  - Guance: sollevamento zigomi
  - Mento: posizione relativa
  - Asimmetria bocca, occhi, sopracciglia
  - Rapporti combinati (mouth_aspect_ratio, ecc.)

Usage:
    python extract_landmarks.py --input archive --output features.csv
"""

import argparse
import logging
import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.core import base_options as mp_base
import numpy as np
import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

EMOTION_LABELS = {
    "angry": 0, "disgust": 1, "fear": 2, "happy": 3,
    "sad": 4, "surprise": 5, "neutral": 6,
}

MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = Path("face_landmarker.task")

# ── Indici landmark ───────────────────────────────────────────────────────────
# Riferimento dimensione
IDX_CHEEK_L, IDX_CHEEK_R = 234, 454
IDX_FOREHEAD             = 10
IDX_CHIN                 = 152

# Bocca
IDX_M_TOP, IDX_M_BOT     = 13, 14
IDX_M_LEFT, IDX_M_RIGHT  = 61, 291
IDX_M_TOP_O, IDX_M_BOT_O = 0, 17
IDX_M_TOP_L, IDX_M_BOT_L = 62, 66   # interno sx
IDX_M_TOP_R, IDX_M_BOT_R = 292, 296 # interno dx

# Occhi
IDX_EL_TOP, IDX_EL_BOT   = 159, 145
IDX_EL_L,   IDX_EL_R     = 33,  133
IDX_ER_TOP, IDX_ER_BOT   = 386, 374
IDX_ER_L,   IDX_ER_R     = 362, 263

# Sopracciglia
IDX_BL_INN, IDX_BL_MID, IDX_BL_OUT = 46, 52, 55
IDX_BR_INN, IDX_BR_MID, IDX_BR_OUT = 276, 282, 285

# Naso
IDX_NOSE_TIP    = 1
IDX_NOSE_L      = 129  # narice sinistra
IDX_NOSE_R      = 358  # narice destra
IDX_NOSE_BASE   = 2

# Guance
IDX_CHEEK_TOP_L = 116  # zigomo alto sx
IDX_CHEEK_TOP_R = 345  # zigomo alto dx

# Mento
IDX_CHIN_L = 136
IDX_CHIN_R = 365

# Tristezza — landmark specifici
IDX_LIP_BOT_L   = 146   # labbro inferiore laterale sx (sporge in avanti nel sad)
IDX_LIP_BOT_R   = 375   # labbro inferiore laterale dx
IDX_BROW_L_PEAK = 53    # picco interno sopracciglio sx (si alza nel sad)
IDX_BROW_R_PEAK = 283   # picco interno sopracciglio dx
IDX_LOWER_LID_L = 253   # palpebra inferiore sx (abbassata nel sad)
IDX_LOWER_LID_R = 380   # palpebra inferiore dx
IDX_NOSE_WRINKLE_L = 240  # zona radice naso sx (si corruga nel sad)
IDX_NOSE_WRINKLE_R = 460  # zona radice naso dx


def dist(p1: tuple, p2: tuple) -> float:
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def get_xy(landmarks, idx: int) -> tuple:
    lm = landmarks[idx]
    return (lm.x, lm.y)

def midpoint(p1: tuple, p2: tuple) -> tuple:
    return ((p1[0]+p2[0])/2, (p1[1]+p2[1])/2)


def extract_features(landmarks) -> dict | None:
    """
    Calcola 35 feature geometriche normalizzate.
    Tutte divise per face_width → invarianti a distanza camera.
    """
    cheek_l    = get_xy(landmarks, IDX_CHEEK_L)
    cheek_r    = get_xy(landmarks, IDX_CHEEK_R)
    face_width = dist(cheek_l, cheek_r)
    if face_width < 1e-6:
        return None
    fw = face_width

    # Altezza viso (per normalizzare feature verticali)
    forehead = get_xy(landmarks, IDX_FOREHEAD)
    chin     = get_xy(landmarks, IDX_CHIN)
    face_h   = dist(forehead, chin)
    fh       = face_h if face_h > 1e-6 else fw

    # ── BOCCA ─────────────────────────────────────────────────────────────────
    m_top   = get_xy(landmarks, IDX_M_TOP)
    m_bot   = get_xy(landmarks, IDX_M_BOTTOM := IDX_M_BOT)
    m_left  = get_xy(landmarks, IDX_M_LEFT)
    m_right = get_xy(landmarks, IDX_M_RIGHT)
    m_top_o = get_xy(landmarks, IDX_M_TOP_O)
    m_bot_o = get_xy(landmarks, IDX_M_BOT_O)

    mouth_open     = dist(m_top, m_bot) / fw
    mouth_open_ext = dist(m_top_o, m_bot_o) / fw
    mouth_width    = dist(m_left, m_right) / fw
    mouth_ar       = mouth_open / (mouth_width + 1e-6)  # aspect ratio

    # Curvatura angoli (negativo = sorriso, positivo = tristezza)
    mouth_center_y  = (m_top[1] + m_bot[1]) / 2
    corner_curve    = (mouth_center_y - (m_left[1] + m_right[1]) / 2) / fw

    # Asimmetria bocca (emozioni false tendono a essere simmetriche)
    mouth_asym = abs(m_left[1] - m_right[1]) / fw

    # ── OCCHI ─────────────────────────────────────────────────────────────────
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
    eye_l_w    = dist(el_l, el_r) / fw
    eye_r_w    = dist(er_l, er_r) / fw
    eye_l_ar   = eye_l_open / (eye_l_w + 1e-6)
    eye_r_ar   = eye_r_open / (eye_r_w + 1e-6)
    eye_avg_ar = (eye_l_ar + eye_r_ar) / 2
    eye_asym   = abs(eye_l_open - eye_r_open) / fw   # asimmetria apertura

    # Distanza tra occhi
    eye_center_l = midpoint(el_l, el_r)
    eye_center_r = midpoint(er_l, er_r)
    eye_distance = dist(eye_center_l, eye_center_r) / fw

    # ── SOPRACCIGLIA ──────────────────────────────────────────────────────────
    bl_inn = get_xy(landmarks, IDX_BL_INN)
    bl_mid = get_xy(landmarks, IDX_BL_MID)
    bl_out = get_xy(landmarks, IDX_BL_OUT)
    br_inn = get_xy(landmarks, IDX_BR_INN)
    br_mid = get_xy(landmarks, IDX_BR_MID)
    br_out = get_xy(landmarks, IDX_BR_OUT)

    brow_l_height  = dist(bl_mid, el_top) / fw
    brow_r_height  = dist(br_mid, er_top) / fw
    brow_avg_h     = (brow_l_height + brow_r_height) / 2
    brow_frown     = dist(bl_inn, br_inn) / fw
    brow_asym      = abs(brow_l_height - brow_r_height) / fw

    # Inclinazione sopracciglio (arrabbiato = interno più basso dell'esterno)
    brow_l_tilt = (bl_inn[1] - bl_out[1]) / fw   # positivo = abbassato interno
    brow_r_tilt = (br_inn[1] - br_out[1]) / fw

    # ── NASO ──────────────────────────────────────────────────────────────────
    nose_tip  = get_xy(landmarks, IDX_NOSE_TIP)
    nose_l    = get_xy(landmarks, IDX_NOSE_L)
    nose_r    = get_xy(landmarks, IDX_NOSE_R)
    nose_base = get_xy(landmarks, IDX_NOSE_BASE)

    nose_width     = dist(nose_l, nose_r) / fw       # narici allargate = disgust
    nose_tip_raise = (nose_base[1] - nose_tip[1]) / fh  # punta naso alzata

    # ── GUANCE ────────────────────────────────────────────────────────────────
    ct_l = get_xy(landmarks, IDX_CHEEK_TOP_L)
    ct_r = get_xy(landmarks, IDX_CHEEK_TOP_R)

    # Distanza zigomo-occhio (zigomi alzati = happy genuino)
    cheek_l_raise = dist(ct_l, el_bot) / fw
    cheek_r_raise = dist(ct_r, er_bot) / fw
    cheek_avg     = (cheek_l_raise + cheek_r_raise) / 2

    # ── MENTO ─────────────────────────────────────────────────────────────────
    chin_pt = get_xy(landmarks, IDX_CHIN)
    chin_l  = get_xy(landmarks, IDX_CHIN_L)
    chin_r  = get_xy(landmarks, IDX_CHIN_R)

    # Posizione mento relativa al centro viso (abbassato = sad)
    face_center_y  = (forehead[1] + chin[1]) / 2
    chin_drop      = (chin_pt[1] - face_center_y) / fh

    # ── RAPPORTI COMBINATI ────────────────────────────────────────────────────
    mouth_eye_ratio = mouth_width / (eye_distance + 1e-6)
    open_brow_ratio = mouth_open * brow_avg_h

    # ── TRISTEZZA — feature specifiche ───────────────────────────────────────
    # Labbro inferiore sporgente (lip_pout): distanza verticale labbro inf - mento
    lip_bot_l   = get_xy(landmarks, IDX_LIP_BOT_L)
    lip_bot_r   = get_xy(landmarks, IDX_LIP_BOT_R)
    lip_pout    = ((lip_bot_l[1] + lip_bot_r[1]) / 2 - m_bot[1]) / fw

    # Sopracciglia interne alzate (oblique verso centro = sad)
    # sad: picco interno sopracciglio più alto del centro
    brow_l_peak = get_xy(landmarks, IDX_BROW_L_PEAK)
    brow_r_peak = get_xy(landmarks, IDX_BROW_R_PEAK)
    brow_sad_l  = (bl_mid[1] - brow_l_peak[1]) / fw  # positivo = picco più alto
    brow_sad_r  = (br_mid[1] - brow_r_peak[1]) / fw
    brow_sad    = (brow_sad_l + brow_sad_r) / 2

    # Angoli bocca rispetto al centro bocca (negativo = sad, positivo = happy)
    # Già presente come corner_curve ma aggiungo versione assoluta per sad
    sad_mouth   = (m_left[1] + m_right[1]) / 2 - mouth_center_y
    sad_mouth   = sad_mouth / fw   # positivo = angoli più bassi del centro = sad

    # Palpebra inferiore abbassata (occhi pesanti nel sad)
    lower_lid_l = get_xy(landmarks, IDX_LOWER_LID_L)
    lower_lid_r = get_xy(landmarks, IDX_LOWER_LID_R)
    eye_droop_l = (lower_lid_l[1] - el_bot[1]) / fw  # positivo = palpebra più bassa
    eye_droop_r = (lower_lid_r[1] - er_bot[1]) / fw
    eye_droop   = (eye_droop_l + eye_droop_r) / 2

    # Score composito tristezza (combinazione feature più discriminative)
    sad_score   = sad_mouth + brow_sad * 0.5 + lip_pout * 0.3

    return {
        # Bocca (6)
        "mouth_open":      mouth_open,
        "mouth_open_ext":  mouth_open_ext,
        "mouth_width":     mouth_width,
        "mouth_ar":        mouth_ar,
        "corner_curve":    corner_curve,
        "mouth_asym":      mouth_asym,
        # Occhi (6)
        "eye_l_open":      eye_l_open,
        "eye_r_open":      eye_r_open,
        "eye_l_ar":        eye_l_ar,
        "eye_r_ar":        eye_r_ar,
        "eye_avg_ar":      eye_avg_ar,
        "eye_asym":        eye_asym,
        # Sopracciglia (7)
        "brow_l_height":   brow_l_height,
        "brow_r_height":   brow_r_height,
        "brow_avg_h":      brow_avg_h,
        "brow_frown":      brow_frown,
        "brow_asym":       brow_asym,
        "brow_l_tilt":     brow_l_tilt,
        "brow_r_tilt":     brow_r_tilt,
        # Naso (2)
        "nose_width":      nose_width,
        "nose_tip_raise":  nose_tip_raise,
        # Guance (3)
        "cheek_l_raise":   cheek_l_raise,
        "cheek_r_raise":   cheek_r_raise,
        "cheek_avg":       cheek_avg,
        # Mento (1)
        "chin_drop":       chin_drop,
        # Rapporti combinati (2)
        "mouth_eye_ratio": mouth_eye_ratio,
        "open_brow_ratio": open_brow_ratio,
        # Tristezza (5)
        "lip_pout":        lip_pout,
        "brow_sad":        brow_sad,
        "sad_mouth":       sad_mouth,
        "eye_droop":       eye_droop,
        "sad_score":       sad_score,
    }


def download_model() -> None:
    if MODEL_PATH.exists():
        return
    log.info("Download modello MediaPipe (~30MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    log.info("Download completato.")


def process_folder(archive_path: Path, output_csv: Path, target_size: int = 224) -> None:
    download_model()

    options = FaceLandmarkerOptions(
        base_options=mp_base.BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_faces=1,
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        running_mode=mp_vision.RunningMode.IMAGE,
    )
    detector = FaceLandmarker.create_from_options(options)

    all_files = []
    for split in ["train", "test"]:
        split_path = archive_path / split
        if not split_path.exists():
            log.warning(f"Cartella non trovata: {split_path}")
            continue
        for emotion_name, label_id in EMOTION_LABELS.items():
            emotion_path = split_path / emotion_name
            if not emotion_path.exists():
                continue
            images = (list(emotion_path.glob("*.jpg")) +
                      list(emotion_path.glob("*.png")) +
                      list(emotion_path.glob("*.jpeg")))
            for img_path in images:
                all_files.append((img_path, label_id, emotion_name, split))

    log.info(f"Immagini trovate: {len(all_files)}")
    if not all_files:
        log.error("Nessuna immagine. Verifica: archive/train/happy/*.jpg")
        return

    records = []
    skipped = 0

    for img_path, label_id, emotion_name, split in tqdm(all_files, desc="Estrazione"):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            skipped += 1
            continue

        img_bgr = cv2.resize(img_bgr, (target_size, target_size),
                              interpolation=cv2.INTER_CUBIC)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        result   = detector.detect(mp_image)

        if not result.face_landmarks:
            skipped += 1
            continue

        features = extract_features(result.face_landmarks[0])
        if features is None:
            skipped += 1
            continue

        features["label"]      = label_id
        features["label_name"] = emotion_name
        features["split"]      = split
        records.append(features)

    detector.close()

    total = len(all_files)
    ok    = len(records)
    log.info(f"Successo: {ok}/{total} ({100*ok/total:.1f}%)")
    log.info(f"Scartate: {skipped}")

    out_df = pd.DataFrame(records)
    out_df.to_csv(output_csv, index=False)
    log.info(f"Salvato: {output_csv}  ({len(out_df.columns)-3} feature)")

    log.info("\nDistribuzione classi:")
    for name, lid in EMOTION_LABELS.items():
        count = (out_df["label"] == lid).sum()
        pct   = 100 * count / len(out_df) if len(out_df) > 0 else 0
        log.info(f"  {name:10s}: {count:5d} ({pct:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  type=Path, default=Path("archive"))
    parser.add_argument("--output", type=Path, default=Path("features.csv"))
    parser.add_argument("--size",   type=int,  default=224)
    args = parser.parse_args()

    if not args.input.exists():
        log.error(f"Cartella non trovata: {args.input}")
        return

    process_folder(args.input, args.output, args.size)


if __name__ == "__main__":
    main()