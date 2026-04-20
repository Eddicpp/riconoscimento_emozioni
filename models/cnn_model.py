"""
models/cnn_model.py

CNN custom progettata per FER2013 (immagini 48x48 grayscale).
NON usa MobileNetV2 — le immagini FER2013 sono troppo piccole
per modelli pretrained su ImageNet (224x224).

Architettura:
  Conv(32) → Conv(64) → Conv(128) → Conv(256)
  → GlobalAvgPool → Dense(512) → Dense(7)

Usage:
    python models/cnn_model.py --input archive
"""

import argparse
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

EMOTION_LABELS = {
    "angry": 0, "disgust": 1, "fear": 2, "happy": 3,
    "sad": 4, "surprise": 5, "neutral": 6,
}
EMOTION_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
SAVED_DIR     = Path("models/saved")
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Dataset ───────────────────────────────────────────────────────────────────

class FERDataset(Dataset):
    def __init__(self, archive_path: Path, split: str, transform=None):
        self.transform = transform
        self.samples   = []

        split_path = archive_path / split
        for emotion_name, label_id in EMOTION_LABELS.items():
            emotion_path = split_path / emotion_name
            if not emotion_path.exists():
                continue
            images = (list(emotion_path.glob("*.jpg")) +
                      list(emotion_path.glob("*.png")) +
                      list(emotion_path.glob("*.jpeg")))
            for img_path in images:
                self.samples.append((img_path, label_id))

        log.info(f"Dataset {split}: {len(self.samples)} immagini")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        # Grayscale — FER2013 è già grigio
        img = Image.open(img_path).convert("L")
        if self.transform:
            img = self.transform(img)
        return img, label


def get_transforms(phase: str):
    if phase == "train":
        return transforms.Compose([
            transforms.Resize((48, 48)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])


# ── Modello ───────────────────────────────────────────────────────────────────

class FERNet(nn.Module):
    """
    CNN custom per immagini 48x48 grayscale.
    4 blocchi conv con BatchNorm + MaxPool + Dropout progressivo.
    """

    def __init__(self, num_classes: int = 7):
        super().__init__()

        self.features = nn.Sequential(
            # Blocco 1: 48x48 → 24x24
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),

            # Blocco 2: 24x24 → 12x12
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),

            # Blocco 3: 12x12 → 6x6
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),

            # Blocco 4: 6x6 → 3x3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 3 * 3, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ── Training ──────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total


def eval_epoch(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            out  = model(imgs)
            loss = criterion(out, labels)
            total_loss += loss.item() * imgs.size(0)
            correct    += (out.argmax(1) == labels).sum().item()
            total      += imgs.size(0)
    return total_loss / total, correct / total


def train_model(model, train_loader, val_loader, criterion,
                epochs: int = 100) -> dict:
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, verbose=True)

    history = {"train_loss": [], "val_loss": [],
               "train_acc":  [], "val_acc":  []}
    best_val_acc   = 0.0
    patience_count = 0
    patience       = 15
    best_state     = None

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion)
        vl_loss, vl_acc = eval_epoch(model, val_loader, criterion)
        scheduler.step(vl_loss)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        log.info(f"Epoch {epoch:3d}/{epochs} | "
                 f"loss {tr_loss:.4f} | val_loss {vl_loss:.4f} | "
                 f"train_acc {tr_acc*100:.1f}% | val_acc {vl_acc*100:.1f}% | "
                 f"{time.time()-t0:.1f}s")

        if vl_acc > best_val_acc:
            best_val_acc   = vl_acc
            best_state     = {k: v.cpu().clone()
                               for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                log.info(f"Early stopping a epoca {epoch}")
                break

    model.load_state_dict(best_state)
    log.info(f"Miglior val_acc: {best_val_acc*100:.2f}%")
    return history


# ── Valutazione ───────────────────────────────────────────────────────────────

def evaluate_model(model, test_loader) -> float:
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            preds = model(imgs.to(DEVICE)).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = (all_preds == all_labels).mean()

    log.info(f"\nTest accuracy: {acc*100:.2f}%")
    print(classification_report(all_labels, all_preds, target_names=EMOTION_NAMES))

    SAVED_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=EMOTION_NAMES).plot(
        ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"CNN FERNet — accuracy: {acc*100:.1f}%")
    plt.tight_layout()
    plt.savefig(SAVED_DIR / "confusion_cnn.png", dpi=150)
    plt.close()
    return acc


def plot_history(history: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="train")
    ax1.plot(history["val_loss"],   label="val", linestyle="--")
    ax1.set_title("Loss")
    ax1.legend()
    ax2.plot(history["train_acc"], label="train")
    ax2.plot(history["val_acc"],   label="val", linestyle="--")
    ax2.set_title("Accuracy")
    ax2.legend()
    plt.suptitle("CNN FERNet — training curve")
    plt.tight_layout()
    plt.savefig(SAVED_DIR / "training_curve_cnn.png", dpi=150)
    plt.close()
    log.info(f"Salvato: {SAVED_DIR}/training_curve_cnn.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  type=Path, default=Path("archive"))
    parser.add_argument("--batch",  type=int,  default=64)
    parser.add_argument("--epochs", type=int,  default=100)
    args = parser.parse_args()

    if not args.input.exists():
        log.error(f"Cartella non trovata: {args.input}")
        return

    log.info(f"Device: {DEVICE}")
    SAVED_DIR.mkdir(parents=True, exist_ok=True)

    train_ds = FERDataset(args.input, "train", get_transforms("train"))
    test_ds  = FERDataset(args.input, "test",  get_transforms("test"))

    # Class weights per bilanciare FER2013
    labels_all = [s[1] for s in train_ds.samples]
    counts     = np.bincount(labels_all)
    cw         = torch.tensor(1.0 / counts, dtype=torch.float32).to(DEVICE)
    criterion  = nn.CrossEntropyLoss(weight=cw)

    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=args.batch,
                              shuffle=False, num_workers=2, pin_memory=True)

    model   = FERNet(num_classes=7).to(DEVICE)
    total_p = sum(p.numel() for p in model.parameters())
    log.info(f"Parametri totali: {total_p:,}")

    history = train_model(model, train_loader, test_loader,
                          criterion, args.epochs)
    acc = evaluate_model(model, test_loader)
    plot_history(history)

    torch.save(model.state_dict(), SAVED_DIR / "cnn_model.pth")
    with open(SAVED_DIR / "cnn_model_meta.pkl", "wb") as f:
        pickle.dump({"emotion_names": EMOTION_NAMES, "img_size": 48}, f)

    log.info(f"\nCNN accuracy finale: {acc*100:.2f}%")
    log.info(f"Salvato: {SAVED_DIR}/cnn_model.pth")


if __name__ == "__main__":
    main()