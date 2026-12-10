# Indian Rosewood Leaf Health Classifier

A PyTorch transfer-learning image classifier that detects **healthy** vs. **unhealthy** leaves of the Indian Rosewood (*Dalbergia sissoo*) tree.

## Project Structure

- `data/` — Labeled image folders (`healthy/`, `unhealthy/`)
- `train.py` — 5-fold stratified cross-validation + final ResNet18/MobileNetV3 training with class-weighted loss and data augmentation
- `predict.py` — Inference CLI for single images or folders
- `artifacts/` — Saved model checkpoint (`best_model.pt`), metrics (`metrics.json`), confusion matrix, and training curves

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

```bash
python train.py --data-dir data --out-dir artifacts --backbone resnet18 --epochs 25 --folds 5
```

## Prediction

```bash
# Single image
python predict.py path/to/leaf.jpeg

# Folder of images
python predict.py path/to/folder/
```

## Web interface

```bash
streamlit run app.py --server.address localhost --server.port 8501
```

Then open `http://localhost:8501`.
