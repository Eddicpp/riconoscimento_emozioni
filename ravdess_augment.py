"""
ravdess_augment.py

Applica augmentation leggera sui frame RAVDESS estratti.
Per ogni immagine genera 3 versioni aumentate:
  1. Alta esposizione (luminosità aumentata)
  2. Bassa esposizione (luminosità ridotta)
  3. Blur leggero + contrasto aumentato

Non esagera — simula solo condizioni webcam reali.

Usage:
    python ravdess_augment.py --input ravdess_frames --output ravdess_augmented
"""

import argparse
import logging
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def adjust_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    """
    Aumenta o riduce luminosità moltiplicando per factor.
    factor > 1 = più luminoso, factor < 1 = più scuro.
    """
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def add_blur(img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Blur gaussiano leggero — simula webcam economica."""
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)


def adjust_contrast(img: np.ndarray, factor: float) -> np.ndarray:
    """
    Aumenta contrasto — fa emergere dettagli sottili.
    factor > 1 = più contrasto.
    """
    mean = np.mean(img)
    return np.clip((img.astype(np.float32) - mean) * factor + mean,
                   0, 255).astype(np.uint8)


def augment_image(img: np.ndarray, aug_type: int) -> np.ndarray:
    """
    Applica uno dei 3 tipi di augmentation.
    aug_type: 0=alta esposizione, 1=bassa esposizione, 2=blur+contrasto
    """
    if aug_type == 0:
        # Alta esposizione — simula luce forte o webcam sovraesposta
        return adjust_brightness(img, factor=1.4)

    elif aug_type == 1:
        # Bassa esposizione — simula luce scarsa
        return adjust_brightness(img, factor=0.65)

    elif aug_type == 2:
        # Blur leggero + contrasto aumentato — simula webcam compressa
        blurred = add_blur(img, kernel_size=3)
        return adjust_contrast(blurred, factor=1.3)

    return img


def process_split(input_split: Path, output_split: Path) -> dict:
    """
    Processa tutte le immagini in un split (train o test).
    Per ogni immagine originale salva 3 versioni aumentate.
    Copia anche l'originale.
    """
    stats = {}

    for emotion in EMOTION_NAMES:
        input_emotion  = input_split / emotion
        output_emotion = output_split / emotion

        if not input_emotion.exists():
            continue

        output_emotion.mkdir(parents=True, exist_ok=True)
        images = (list(input_emotion.glob("*.png")) +
                  list(input_emotion.glob("*.jpg")) +
                  list(input_emotion.glob("*.jpeg")))

        saved = 0
        for img_path in tqdm(images, desc=f"{input_split.name}/{emotion}",
                              leave=False):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            # Copia originale
            out_orig = output_emotion / img_path.name
            cv2.imwrite(str(out_orig), img)
            saved += 1

            # 3 versioni aumentate
            for aug_type in range(1):
                aug_img  = augment_image(img, aug_type)
                aug_name = f"{img_path.stem}_aug{aug_type}{img_path.suffix}"
                cv2.imwrite(str(output_emotion / aug_name), aug_img)
                saved += 1

        stats[emotion] = saved

    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  type=Path, default=Path("ravdess_frames"),
                        help="Cartella frame estratti da ravdess_extract.py")
    parser.add_argument("--output", type=Path, default=Path("ravdess_augmented"),
                        help="Cartella output con augmentation")
    args = parser.parse_args()

    if not args.input.exists():
        log.error(f"Cartella non trovata: {args.input}")
        log.error("Prima esegui: python ravdess_extract.py")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    total = 0

    for split in ["train", "test"]:
        input_split  = args.input  / split
        output_split = args.output / split
        if not input_split.exists():
            log.warning(f"Split non trovato: {input_split}")
            continue

        log.info(f"\nProcesso {split}...")
        stats = process_split(input_split, output_split)

        log.info(f"{split.upper()}:")
        for emotion, count in sorted(stats.items()):
            log.info(f"  {emotion:10s}: {count:5d} immagini (orig + aug)")
            total += count

    log.info(f"\nTotale immagini salvate: {total}")
    log.info(f"Output: {args.output}")


if __name__ == "__main__":
    main()
