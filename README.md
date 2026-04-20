[README.md](https://github.com/user-attachments/files/26886507/README.md)
# EmotionMesh — Multimodal Emotion Detection

Riconoscimento emozioni in tempo reale da webcam usando feature geometriche del viso + CNN su pixel. Stacking ensemble di 4 modelli.

---

## Struttura progetto

```
riconoscimento_emozioni/
  archive/                        ← dataset FER2013 (NON incluso nel repo)
    train/
      angry/ disgust/ fear/ happy/ sad/ surprise/ neutral/
    test/
      angry/ ...
  models/
    base.py                       ← funzioni condivise
    random_forest.py              ← Random Forest
    xgboost_model.py              ← XGBoost
    neural_net.py                 ← MLP scikit-learn
    cnn_model.py                  ← CNN custom FERNet (48x48 grayscale)
    efficientnet_model.py         ← EfficientNet-B0 (in sviluppo)
    resnet_model.py               ← ResNet18 (in sviluppo)
    stacking.py                   ← stacking RF+XGB+NN
    stacking_full.py              ← stacking RF+XGB+NN+CNN
  models/saved/                   ← modelli allenati (NON inclusi nel repo)
  extract_landmarks.py            ← estrae 32 feature geometriche da FER2013
  test_landmarks.py               ← visualizza landmark su immagine/webcam
  test_model.py                   ← testa modello finale su immagine/webcam
  train_all.py                    ← lancia tutti i modelli in sequenza
  face_landmarker.task            ← modello MediaPipe (scaricato automaticamente)
  features.csv                    ← feature estratte (generato da extract_landmarks.py)
  README.md
```

---

## Setup

### 1. Requisiti
- Python 3.11
- GPU NVIDIA con CUDA (consigliato) — funziona anche su CPU ma lento

### 2. Clona repo
```bash
git clone https://github.com/TUO_USERNAME/riconoscimento_emozioni.git
cd riconoscimento_emozioni
```

### 3. Crea environment
```bash
python -m venv .emozioni311
# Windows
.emozioni311\Scripts\activate
# Mac/Linux
source .emozioni311/bin/activate
```

### 4. Installa dipendenze
```bash
pip install mediapipe opencv-python pandas numpy tqdm scikit-learn xgboost matplotlib
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 5. Scarica FER2013
- Vai su https://www.kaggle.com/datasets/msambare/fer2013
- Scarica e decomprimi in `archive/`
- Struttura attesa: `archive/train/happy/*.png`, `archive/test/angry/*.jpg` ecc.

---

## Pipeline completa

### Step 1 — Estrai feature geometriche
```bash
python extract_landmarks.py --input archive --output features.csv
```
Produce `features.csv` con 32 feature geometriche per ogni immagine.
Dura ~15-20 minuti. Scarica automaticamente il modello MediaPipe (~30MB).

### Step 2 — Allena modelli sklearn
```bash
python models/random_forest.py --input features.csv
python models/xgboost_model.py --input features.csv
python models/neural_net.py --input features.csv
```

### Step 3 — Allena CNN
```bash
python models/cnn_model.py --input archive
```
Dura ~30-40 minuti su GPU. Produce `models/saved/cnn_model.pth`.

### Step 4 — Stacking finale
```bash
python models/stacking_full.py --input features.csv --archive archive
```

### Oppure tutto in una volta
```bash
python train_all.py --input features.csv
# poi CNN separatamente
python models/cnn_model.py --input archive
# poi stacking con CNN
python models/stacking_full.py --input features.csv --archive archive
```

---

## Test

### Visualizza landmark MediaPipe
```bash
# su immagine
python test_landmarks.py --image archive/test/happy/im0.png
# su webcam live
python test_landmarks.py --webcam
```

### Testa modello finale
```bash
# su immagine
python test_model.py --image archive/test/happy/im0.png
# su webcam live
python test_model.py --webcam
```

---

## Risultati attuali

| Modello | Accuracy | Note |
|---------|----------|------|
| Neural Network | 54.2% | 32 feature geometriche |
| XGBoost | 55.1% | 32 feature geometriche |
| Random Forest | 55.8% | 32 feature geometriche |
| CNN FERNet | 67.0% | pixel 48x48 grayscale |
| Stacking Full | 68.0% | RF+XGB+NN+CNN |

---

## Architettura

```
Frame webcam
      ↓
MediaPipe FaceMesh (478 landmark)
      ↓
┌─────────────────────┬──────────────────────┐
│  32 feature         │  Crop viso 48x48     │
│  geometriche        │  grayscale           │
│                     │                      │
│  Random Forest ─┐   │  CNN FERNet ─────┐  │
│  XGBoost ───────┤   │                  │  │
│  Neural Net ────┘   └──────────────────┘  │
│       prob[7]              prob[7]         │
└──────────────┬─────────────────┬───────────┘
               └────────┬────────┘
                  Stacking meta-model
                  (Logistic Regression)
                         ↓
                   emozione finale
```

---

## Feature geometriche (32)

**Bocca (6):** apertura, larghezza, aspect ratio, curvatura angoli, asimmetria

**Occhi (6):** apertura palpebra sx/dx, aspect ratio, asimmetria

**Sopracciglia (7):** altezza, aggrottamento, asimmetria, inclinazione

**Naso (2):** larghezza narici, alzata punta

**Guance (3):** sollevamento zigomi sx/dx

**Mento (1):** posizione relativa

**Rapporti combinati (2):** bocca/occhi, apertura×sopracciglia

**Tristezza (5):** labbro sporgente, sopracciglia oblique, angoli bocca, palpebra pesante, score composito

---

## Stato sviluppo

- [x] Estrazione landmark MediaPipe
- [x] Feature geometriche 32 dimensioni
- [x] Random Forest + XGBoost + Neural Net
- [x] CNN custom FERNet 67%
- [x] Stacking ensemble 68%
- [x] Test su webcam live con preprocessing CLAHE
- [ ] EfficientNet-B0 (in corso — convergenza lenta su FER2013)
- [ ] ResNet18 (da testare)
- [ ] RNN temporale per contesto sequenziale
- [ ] Fine-tuning su dati webcam personali

---

## Prossimi step

1. **RNN temporale** — GRU su sequenza 30 frame per contesto temporale
2. **Dataset video** — RAVDESS o CK+ per training RNN
3. **Domain adaptation** — raccogliere dati webcam personali per fine-tuning
4. **CNN ensemble** — combinare FERNet + ResNet + EfficientNet

---

## Note tecniche

- **Python 3.11** richiesto — PyTorch non supporta ancora 3.13
- **MediaPipe 0.10.33** — versioni più recenti hanno API incompatibile
- I modelli in `models/saved/` non sono inclusi nel repo (troppo grandi)
- Rigenera tutto seguendo la pipeline da Step 1

---

## .gitignore consigliato

```
archive/
models/saved/
features.csv
face_landmarker.task
.emozioni311/
__pycache__/
*.pyc
```
