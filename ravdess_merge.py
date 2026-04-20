"""
ravdess_merge.py

Combina FER2013 (archive/) con RAVDESS frames (ravdess_frames/)
in un unico dataset (combined_dataset/).

Usa hardlink invece di copie — zero spazio extra su disco.
Un hardlink è un secondo percorso che punta allo stesso file fisico.

Struttura output:
    combined_dataset/
        train/
            angry/ happy/ sad/ ...
        test/
            angry/ ...

Usage:
    python ravdess_merge.py --fer archive --ravdess ravdess_frames --output combined_dataset
"""

import argparse
import logging
import os
from pathlib import Path

from tqdm import tqdm

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def link_images(src_dir: Path, dst_dir: Path, prefix: str) -> int:
    """
    Crea hardlink da src_dir a dst_dir — zero spazio extra.
    Se hardlink fallisce (es. cross-drive) fa copia normale.
    """
    if not src_dir.exists():
        return 0

    dst_dir.mkdir(parents=True, exist_ok=True)
    images = (list(src_dir.glob("*.png")) +
              list(src_dir.glob("*.jpg")) +
              list(src_dir.glob("*.jpeg")))

    linked = 0
    for img_path in images:
        dst_path = dst_dir / f"{prefix}_{img_path.name}"
        try:
            os.link(str(img_path), str(dst_path))
        except (OSError, NotImplementedError):
            # Fallback a copia se hardlink non supportato (es. cross-drive)
            import shutil
            shutil.copy2(str(img_path), str(dst_path))
        linked += 1

    return linked


def merge_datasets(fer_path: Path, ravdess_path: Path,
                   output_path: Path) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    stats = {"train": {}, "test": {}}

    for split in ["train", "test"]:
        log.info(f"\nProcesso {split}...")

        for emotion in tqdm(EMOTION_NAMES, desc=split):
            out_dir = output_path / split / emotion
            out_dir.mkdir(parents=True, exist_ok=True)
            total = 0

            # FER2013
            fer_dir = fer_path / split / emotion
            n = link_images(fer_dir, out_dir, prefix="fer")
            total += n

            # RAVDESS frames
            rav_dir = ravdess_path / split / emotion
            n = link_images(rav_dir, out_dir, prefix="rav")
            total += n

            stats[split][emotion] = total

    log.info("\n=== DATASET COMBINATO ===")
    grand_total = 0
    for split in ["train", "test"]:
        log.info(f"\n{split.upper()}:")
        for emotion, count in sorted(stats[split].items()):
            log.info(f"  {emotion:10s}: {count:6d}")
            grand_total += count
    log.info(f"\nTotale: {grand_total}")
    log.info(f"Salvato in: {output_path}")
    log.info("Nota: hardlink usati — zero spazio extra su disco")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fer",     type=Path, default=Path("archive"),
                        help="Cartella FER2013 (default: ./archive)")
    parser.add_argument("--ravdess", type=Path, default=Path("ravdess_frames"),
                        help="Cartella frame RAVDESS (default: ./ravdess_frames)")
    parser.add_argument("--output",  type=Path, default=Path("combined_dataset"),
                        help="Cartella output dataset combinato")
    args = parser.parse_args()

    if not args.fer.exists():
        log.error(f"FER2013 non trovato: {args.fer}")
        return
    if not args.ravdess.exists():
        log.error(f"RAVDESS frames non trovato: {args.ravdess}")
        log.error("Prima esegui: python ravdess_extract.py")
        return

    merge_datasets(args.fer, args.ravdess, args.output)


if __name__ == "__main__":
    main()