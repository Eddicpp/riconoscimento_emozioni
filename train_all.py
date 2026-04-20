"""
train_all.py

Lancia tutti i modelli in sequenza:
  1. Random Forest
  2. XGBoost
  3. Neural Network
  4. Stacking Ensemble

Usage:
    python train_all.py --input features.csv

    # oppure salta modelli già allenati:
    python train_all.py --input features.csv --skip rf xgb
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MODELS = [
    ("rf",  "models/random_forest.py",   "Random Forest"),
    ("xgb", "models/xgboost_model.py",   "XGBoost"),
    ("nn",  "models/neural_net.py",      "Neural Network"),
    ("stk", "models/stacking.py",        "Stacking Ensemble"),
]


def run_model(script: str, input_csv: Path) -> bool:
    """Esegue script modello come sottoprocesso. Ritorna True se successo."""
    cmd = [sys.executable, script, "--input", str(input_csv)]
    log.info(f"Lancio: {' '.join(cmd)}")

    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    if result.returncode != 0:
        log.error(f"ERRORE in {script} (exit code {result.returncode})")
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("features.csv"),
                        help="features.csv generato da extract_landmarks.py")
    parser.add_argument("--skip", nargs="*", default=[],
                        choices=["rf", "xgb", "nn", "stk"],
                        help="Modelli da saltare (già allenati)")
    parser.add_argument("--only", nargs="*", default=None,
                        choices=["rf", "xgb", "nn", "stk"],
                        help="Allena solo questi modelli")
    args = parser.parse_args()

    if not args.input.exists():
        log.error(f"File non trovato: {args.input}")
        log.error("Prima esegui: python extract_landmarks.py")
        return

    results = {}

    for key, script, name in MODELS:
        # Filtra se --only o --skip specificati
        if args.only is not None and key not in args.only:
            log.info(f"Salto {name} (non in --only)")
            continue
        if key in args.skip:
            log.info(f"Salto {name} (--skip)")
            continue

        log.info(f"\n{'='*50}")
        log.info(f"  {name}")
        log.info(f"{'='*50}")

        ok = run_model(script, args.input)
        results[name] = "OK" if ok else "ERRORE"

    # Riepilogo finale
    log.info(f"\n{'='*50}")
    log.info("  RIEPILOGO")
    log.info(f"{'='*50}")
    for name, status in results.items():
        log.info(f"  {name:25s}: {status}")
    log.info(f"\nModelli salvati in: models/saved/")


if __name__ == "__main__":
    main()
