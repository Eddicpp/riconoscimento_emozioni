"""
models/base.py

Funzioni condivise da tutti i modelli:
  - caricamento features.csv
  - normalizzazione
  - salvataggio/caricamento artefatti
  - plot confusion matrix
"""

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.utils.class_weight import compute_sample_weight

log = logging.getLogger(__name__)

EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

FEATURE_COLS = [
    "mouth_open", "mouth_open_ext", "mouth_width", "mouth_ar",
    "corner_curve", "mouth_asym",
    "eye_l_open", "eye_r_open", "eye_l_ar", "eye_r_ar",
    "eye_avg_ar", "eye_asym",
    "brow_l_height", "brow_r_height", "brow_avg_h", "brow_frown",
    "brow_asym", "brow_l_tilt", "brow_r_tilt",
    "nose_width", "nose_tip_raise",
    "cheek_l_raise", "cheek_r_raise", "cheek_avg",
    "chin_drop",
    "mouth_eye_ratio", "open_brow_ratio",
    # tristezza
    "lip_pout", "brow_sad", "sad_mouth", "eye_droop", "sad_score",
]

SAVED_DIR = Path("models/saved")


def load_data(csv_path: Path, scale: bool = True):
    """
    Carica features.csv, separa train/test, normalizza.

    Returns:
        X_train, y_train, X_test, y_test, scaler, feature_cols
    """
    df = pd.read_csv(csv_path)
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing   = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        log.warning(f"Feature mancanti: {missing}")

    train_df = df[df["split"] == "train"].copy()
    test_df  = df[df["split"] == "test"].copy()

    log.info(f"Train: {len(train_df)}  Test: {len(test_df)}  Feature: {len(available)}")

    X_train = train_df[available].values.astype(np.float32)
    y_train = train_df["label"].values.astype(int)
    X_test  = test_df[available].values.astype(np.float32)
    y_test  = test_df["label"].values.astype(int)

    scaler = StandardScaler()
    if scale:
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

    return X_train, y_train, X_test, y_test, scaler, available


def get_sample_weights(y_train: np.ndarray) -> np.ndarray:
    return compute_sample_weight("balanced", y_train)


def evaluate(model, X_test, y_test, model_name: str) -> float:
    """Stampa report e salva confusion matrix. Ritorna accuracy."""
    y_pred = model.predict(X_test)
    acc    = (y_pred == y_test).mean()

    log.info(f"\n{model_name} — Test accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=EMOTION_NAMES))

    cm  = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=EMOTION_NAMES).plot(
        ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"{model_name} — accuracy: {acc*100:.1f}%")
    plt.tight_layout()
    out = SAVED_DIR / f"confusion_{model_name.lower().replace(' ','_')}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"Salvato: {out}")
    return acc


def save_artifact(obj, filename: str) -> None:
    SAVED_DIR.mkdir(parents=True, exist_ok=True)
    path = SAVED_DIR / filename
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    log.info(f"Salvato: {path}")


def load_artifact(filename: str):
    path = SAVED_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Artefatto non trovato: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)