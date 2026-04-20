"""
ravdess_extract.py

Estrae frame dai video RAVDESS, esclude classe "calm",
mappa label verso FER2013 e salva in struttura cartelle compatibile.

Struttura output:
    ravdess_frames/
        train/
            angry/ happy/ sad/ fear/ disgust/ surprise/ neutral/
        test/
            angry/ ...

Split: 80% train, 20% test per attore (non per frame)

Usage:
    python ravdess_extract.py --input archive --output ravdess_frames
"""

import argparse
import logging
import random
from pathlib import Path

import cv2
from tqdm import tqdm

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# Mapping RAVDESS emotion code → FER2013 label name
# 02=calm escluso
RAVDESS_TO_FER = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}

# Estrai 1 frame ogni N (evita frame troppo simili consecutivi)
FRAME_STEP = 5


def parse_filename(filename: str) -> dict | None:
    """
    Parsa nome file RAVDESS: 03-01-06-01-01-01-12.mp4
    Posizione 3 (indice 2) = emotion code.
    Ritorna None se calm (02) o formato non valido.
    """
    parts = Path(filename).stem.split("-")
    if len(parts) != 7:
        return None

    emotion_code = parts[2]

    if emotion_code == "02":  # calm — escludi
        return None

    emotion_name = RAVDESS_TO_FER.get(emotion_code)
    if emotion_name is None:
        return None

    actor_id = int(parts[6])
    return {
        "emotion_code": emotion_code,
        "emotion_name": emotion_name,
        "actor_id":     actor_id,
    }


def extract_frames(video_path: Path, output_dir: Path,
                   emotion_name: str, frame_step: int = 5) -> int:
    """
    Estrae frame ogni frame_step dal video.
    Salva come PNG in output_dir/emotion_name/.
    Ritorna numero frame salvati.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.warning(f"Impossibile aprire: {video_path}")
        return 0

    out_dir = output_dir / emotion_name
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_idx  = 0
    saved      = 0
    stem       = video_path.stem

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step == 0:
            out_path = out_dir / f"{stem}_f{frame_idx:04d}.png"
            cv2.imwrite(str(out_path), frame)
            saved += 1

        frame_idx += 1

    cap.release()
    return saved


def cleanup_actor_frames(output_path: Path, actor_dir: Path) -> None:
    """
    Rimuove tutti i frame estratti da un attore specifico.
    Cerca file che iniziano con il nome dei video dell'attore.
    """
    videos = list(actor_dir.glob("*.mp4"))
    stems  = {v.stem for v in videos}
    removed = 0

    for split in ["train", "test"]:
        for emotion_dir in (output_path / split).glob("*"):
            if not emotion_dir.is_dir():
                continue
            for png in emotion_dir.glob("*.png"):
                # nome file: {video_stem}_f{frame_idx}.png
                video_stem = "_".join(png.stem.split("_")[:-1])
                if video_stem in stems:
                    png.unlink()
                    removed += 1

    log.info(f"Rimossi {removed} frame da {actor_dir.name}")


def process_ravdess(input_path: Path, output_path: Path,
                    frame_step: int = 5, test_ratio: float = 0.2,
                    start_from: int = 0) -> None:
    """
    Processa tutti i video RAVDESS in Video_Speech_Actor_*/Actor_*/.
    Split train/test per attore — evita che stesso attore sia in train e test.

    Args:
        start_from: indice attore da cui ricominciare (0-based).
                    Gli attori precedenti vengono saltati.
                    L'attore start_from viene pulito e rielaborato.
    """
    # Trova tutte le cartelle attore
    actor_dirs = sorted(input_path.glob("Video_Speech_Actor_*/Actor_*"))
    if not actor_dirs:
        log.error(f"Nessuna cartella Video_Speech_Actor_* trovata in {input_path}")
        log.error("Struttura attesa: archive/Video_Speech_Actor_01/Actor_01/*.mp4")
        return

    log.info(f"Trovate {len(actor_dirs)} cartelle attore")
    if start_from > 0:
        log.info(f"Riprendo dall'attore {start_from+1} (indice {start_from})")

    # Split attori in train/test — stesso seed → stesso split di prima
    actor_ids  = list(range(len(actor_dirs)))
    random.seed(42)
    random.shuffle(actor_ids)
    n_test     = max(1, int(len(actor_ids) * test_ratio))
    test_set   = set(actor_ids[:n_test])
    train_set  = set(actor_ids[n_test:])

    log.info(f"Attori train: {len(train_set)}  test: {len(test_set)}")

    stats      = {"train": {}, "test": {}, "skipped": 0}
    total_saved = 0

    for i, actor_dir in enumerate(tqdm(actor_dirs, desc="Attori")):

        # Salta attori già completati
        if i < start_from:
            log.info(f"Salto attore {i+1} (già completato)")
            continue

        # Pulisce frame parziali dell'attore di ripartenza
        if i == start_from and start_from > 0:
            log.info(f"Pulizia frame parziali attore {i+1}...")
            cleanup_actor_frames(output_path, actor_dir)

        split    = "test" if i in test_set else "train"
        out_dir  = output_path / split
        videos   = list(actor_dir.glob("*.mp4"))

        for video_path in videos:
            info = parse_filename(video_path.name)
            if info is None:
                stats["skipped"] += 1
                continue

            emotion = info["emotion_name"]
            saved   = extract_frames(video_path, out_dir, emotion, frame_step)
            total_saved += saved

            stats[split][emotion] = stats[split].get(emotion, 0) + saved

    log.info(f"\nFrame totali salvati: {total_saved}")
    log.info(f"Video esclusi (calm/invalidi): {stats['skipped']}")

    for split in ["train", "test"]:
        log.info(f"\n{split.upper()}:")
        for emotion, count in sorted(stats[split].items()):
            log.info(f"  {emotion:10s}: {count:5d} frame")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",      type=Path, default=Path("archive"),
                        help="Cartella archive con Video_Speech_Actor_*")
    parser.add_argument("--output",     type=Path, default=Path("ravdess_frames"),
                        help="Cartella output frame estratti")
    parser.add_argument("--frame_step", type=int,  default=5,
                        help="Estrai 1 frame ogni N (default: 5)")
    parser.add_argument("--test_ratio", type=float, default=0.2,
                        help="Percentuale attori per test set (default: 0.2)")
    parser.add_argument("--start_from", type=int, default=0,
                        help="Indice attore da cui ricominciare 0-based (default: 0 = dall'inizio). "
                             "Es: --start_from 12 riprende dal 13° attore")
    args = parser.parse_args()

    if not args.input.exists():
        log.error(f"Cartella non trovata: {args.input}")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    process_ravdess(args.input, args.output, args.frame_step,
                    args.test_ratio, args.start_from)
    log.info(f"\nFrame salvati in: {args.output}")


if __name__ == "__main__":
    main()