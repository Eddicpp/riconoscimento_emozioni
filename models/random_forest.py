"""
models/random_forest.py

Allena Random Forest su features.csv.
Salva: models/saved/random_forest.pkl
       models/saved/scaler_rf.pkl

Usage:
    python models/random_forest.py --input features.csv
"""

import argparse
import logging
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from base import load_data, get_sample_weights, evaluate, save_artifact

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def train(X_train, y_train) -> RandomForestClassifier:
    """
    Random Forest con 500 alberi.
    Non scala le feature (RF non ne ha bisogno) ma le accetta scalate.
    class_weight bilancia classi sbilanciate FER2013.
    """
    log.info("Training Random Forest (500 alberi)...")

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,          # usa tutti i core CPU
        random_state=42,
        verbose=1,
    )

    sample_weights = get_sample_weights(y_train)
    model.fit(X_train, y_train, sample_weight=sample_weights)
    log.info("Training completato.")
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("features.csv"))
    args = parser.parse_args()

    if not args.input.exists():
        log.error(f"File non trovato: {args.input}")
        log.error("Prima esegui: python extract_landmarks.py")
        return

    X_train, y_train, X_test, y_test, scaler, _ = load_data(args.input)
    model = train(X_train, y_train)
    acc   = evaluate(model, X_test, y_test, "Random Forest")

    save_artifact(model,  "random_forest.pkl")
    save_artifact(scaler, "scaler_rf.pkl")

    log.info(f"\nRandom Forest accuracy finale: {acc*100:.2f}%")


if __name__ == "__main__":
    main()
