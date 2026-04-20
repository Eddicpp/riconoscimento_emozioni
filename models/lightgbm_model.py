"""
models/lightgbm_model.py

LightGBM su feature geometriche.
Più veloce di XGBoost, spesso più accurato su dati tabellari.

Salva: models/saved/lightgbm.pkl
       models/saved/scaler_lgbm.pkl

Usage:
    python models/lightgbm_model.py --input features.csv

Dipendenza:
    pip install lightgbm
"""

import argparse
import logging
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier

from base import load_data, evaluate, save_artifact

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def get_class_weights(y_train: np.ndarray) -> np.ndarray:
    from sklearn.utils.class_weight import compute_sample_weight
    return compute_sample_weight("balanced", y_train)


def train(X_train, y_train) -> LGBMClassifier:
    """
    LightGBM con early stopping su validation set interno.
    num_leaves e min_child_samples controllano overfitting.
    """
    log.info("Training LightGBM...")

    split      = int(len(X_train) * 0.9)
    X_tr, X_val = X_train[:split], X_train[split:]
    y_tr, y_val = y_train[:split], y_train[split:]
    sw_tr       = get_class_weights(y_tr)

    model = LGBMClassifier(
        n_estimators=500,
        max_depth=8,
        num_leaves=63,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=10,
        reg_alpha=0.1,
        reg_lambda=1.0,
        objective="multiclass",
        num_class=7,
        metric="multi_logloss",
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )

    model.fit(
        X_tr, y_tr,
        sample_weight=sw_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            __import__("lightgbm").early_stopping(stopping_rounds=20, verbose=True),
            __import__("lightgbm").log_evaluation(period=20),
        ],
    )

    log.info(f"Training completato — best iteration: {model.best_iteration_}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("features.csv"))
    args = parser.parse_args()

    if not args.input.exists():
        log.error(f"File non trovato: {args.input}")
        return

    X_train, y_train, X_test, y_test, scaler, _ = load_data(args.input)
    model = train(X_train, y_train)
    acc   = evaluate(model, X_test, y_test, "LightGBM")

    save_artifact(model,  "lightgbm.pkl")
    save_artifact(scaler, "scaler_lgbm.pkl")

    log.info(f"\nLightGBM accuracy finale: {acc*100:.2f}%")


if __name__ == "__main__":
    main()
