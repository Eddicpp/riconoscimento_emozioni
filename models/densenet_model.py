"""
models/densenet_model.py

DenseNet121 fine-tuned su FER2013.
Ogni layer riceve feature da TUTTI i layer precedenti →
gradiente fluisce meglio → ottimo per immagini piccole.

Training in 2 fasi:
  Fase 1: solo classifier, lr=1e-3, 20 epoche
  Fase 2: unfreeze ultimi 30 layer, lr=1e-5, 40 epoche

Salva: models/saved/densenet.pth

Usage:
    python models/densenet_model.py --input archive
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import densenet121, DenseNet121_Weights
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
        # Grayscale → RGB triplicando canali
        img = Image.open(img_path).convert("L").convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def get_transforms(phase: str):
    # DenseNet121 lavora bene con 48x48 — non serve upscale
    mean = [0.5, 0.5, 0.5]
    std  = [0.5, 0.5, 0.5]

    if phase == "train":
        return transforms.Compose([
            transforms.Resize((48, 48)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ── Modello ───────────────────────────────────────────────────────────────────

def build_model(freeze_base: bool = True) -> nn.Module:
    """
    DenseNet121 pretrained ImageNet.
    Modifica primo conv layer per immagini piccole (stride 1, kernel 3).
    Sostituisce classifier finale con Dense(256) → Dense(7).
    """
    model = densenet121(weights=DenseNet121_Weights.DEFAULT)

    # Adatta primo layer per immagini 48x48
    # Default: Conv(7x7, stride=2) → dimezza risoluzione subito → troppo aggressivo
    model.features.conv0 = nn.Conv2d(3, 64, kernel_size=3,
                                      stride=1, padding=1, bias=False)
    # Rimuove maxpool iniziale
    model.features.pool0 = nn.Identity()

    if freeze_base:
        for param in model.parameters():
            param.requires_grad = False

    # Sostituisce classifier
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 7),
    )

    # Sblocca sempre classifier e primo conv
    for param in model.classifier.parameters():
        param.requires_grad = True
    for param in model.features.conv0.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Parametri trainabili (fase 1): {trainable:,}")
    return model.to(DEVICE)


def unfreeze_last_n(model: nn.Module, n: int = 30) -> None:
    params = list(model.parameters())
    for param in params[-n:]:
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Parametri trainabili (fase 2): {trainable:,}")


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


def train_phase(model, train_loader, val_loader, optimizer, scheduler,
                criterion, epochs: int, phase_name: str) -> dict:
    history        = {"train_loss": [], "val_loss": [],
                      "train_acc":  [], "val_acc":  []}
    best_val_acc   = 0.0
    patience_count = 0
    patience       = 10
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

        log.info(f"[{phase_name}] Epoch {epoch:3d}/{epochs} | "
                 f"loss {tr_loss:.4f} | val_loss {vl_loss:.4f} | "
                 f"val_acc {vl_acc*100:.1f}% | {time.time()-t0:.1f}s")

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

    if best_state:
        model.load_state_dict(best_state)
    log.info(f"Miglior val_acc [{phase_name}]: {best_val_acc*100:.2f}%")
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
    ax.set_title(f"DenseNet121 — accuracy: {acc*100:.1f}%")
    plt.tight_layout()
    plt.savefig(SAVED_DIR / "confusion_densenet.png", dpi=150)
    plt.close()
    return acc


def plot_history(h1: dict, h2: dict) -> None:
    e1    = list(range(1, len(h1["train_loss"]) + 1))
    e2    = list(range(len(e1) + 1, len(e1) + len(h2["train_loss"]) + 1))
    all_e = e1 + e2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    ax1.plot(all_e, h1["train_loss"] + h2["train_loss"], label="train")
    ax1.plot(all_e, h1["val_loss"]   + h2["val_loss"],   label="val", ls="--")
    ax1.axvline(len(e1), color="gray", ls=":", label="unfreeze")
    ax1.set_title("Loss"); ax1.legend()

    ax2.plot(all_e, h1["train_acc"] + h2["train_acc"], label="train")
    ax2.plot(all_e, h1["val_acc"]   + h2["val_acc"],   label="val", ls="--")
    ax2.axvline(len(e1), color="gray", ls=":", label="unfreeze")
    ax2.set_title("Accuracy"); ax2.legend()

    plt.suptitle("DenseNet121 — training curve")
    plt.tight_layout()
    plt.savefig(SAVED_DIR / "training_curve_densenet.png", dpi=150)
    plt.close()
    log.info(f"Salvato: {SAVED_DIR}/training_curve_densenet.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",   type=Path, default=Path("archive"))
    parser.add_argument("--batch",   type=int,  default=64)
    parser.add_argument("--epochs1", type=int,  default=20)
    parser.add_argument("--epochs2", type=int,  default=40)
    args = parser.parse_args()

    if not args.input.exists():
        log.error(f"Cartella non trovata: {args.input}")
        return

    log.info(f"Device: {DEVICE}")
    SAVED_DIR.mkdir(parents=True, exist_ok=True)

    train_ds = FERDataset(args.input, "train", get_transforms("train"))
    test_ds  = FERDataset(args.input, "test",  get_transforms("test"))

    # CrossEntropyLoss senza class weights — DenseNet converge meglio
    criterion    = nn.CrossEntropyLoss()

    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch,
                              shuffle=False, num_workers=2, pin_memory=True)

    log.info("\n=== FASE 1: training classifier (base frozen) ===")
    model     = build_model(freeze_base=True)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5)
    h1 = train_phase(model, train_loader, test_loader, optimizer,
                     scheduler, criterion, args.epochs1, "Fase1")

    log.info("\n=== FASE 2: fine-tuning ultimi 30 layer ===")
    unfreeze_last_n(model, n=30)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5)
    h2 = train_phase(model, train_loader, test_loader, optimizer,
                     scheduler, criterion, args.epochs2, "Fase2")

    acc = evaluate_model(model, test_loader)
    plot_history(h1, h2)

    torch.save(model.state_dict(), SAVED_DIR / "densenet.pth")
    log.info(f"\nDenseNet121 accuracy finale: {acc*100:.2f}%")
    log.info(f"Salvato: {SAVED_DIR}/densenet.pth")


if __name__ == "__main__":
    main()
