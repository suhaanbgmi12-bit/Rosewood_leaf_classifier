"""Train and evaluate an Indian Rosewood (Dalbergia sissoo) leaf health classifier."""

import argparse
import copy
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def discover_samples(data_dir: Path) -> tuple[list[tuple[Path, int]], list[str]]:
    """Scan class subdirectories and return (samples, class_names)."""
    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith(".")])
    if len(class_dirs) < 2:
        raise ValueError(f"Expected at least 2 class folders in {data_dir}, found {len(class_dirs)}")

    class_names = [d.name for d in class_dirs]
    samples: list[tuple[Path, int]] = []
    for idx, cdir in enumerate(class_dirs):
        files = sorted([p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])
        for f in files:
            samples.append((f, idx))

    if not samples:
        raise ValueError(f"No valid images found under {data_dir}")
    return samples, class_names


class LeafDataset(Dataset):
    """Image dataset from explicit (path, label) pairs."""

    def __init__(self, samples: list[tuple[Path, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_transforms(img_size: int = 224):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def build_model(backbone: str, num_classes: int, dropout: float = 0.3, pretrained: bool = True) -> nn.Module:
    if backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        for name, param in model.named_parameters():
            # Freeze early layers to reduce overfitting on small datasets
            if not (name.startswith("layer3") or name.startswith("layer4") or name.startswith("fc")):
                param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if backbone == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        for param in model.features[:8].parameters():
            param.requires_grad = False
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )
        return model

    raise ValueError(f"Unsupported backbone: {backbone}")


def compute_class_weights(labels: list[int], num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one_split(
    train_samples: list[tuple[Path, int]],
    val_samples: list[tuple[Path, int]],
    num_classes: int,
    backbone: str,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    img_size: int = 224,
):
    train_tf, eval_tf = build_transforms(img_size)
    train_ds = LeafDataset(train_samples, transform=train_tf)
    val_ds = LeafDataset(val_samples, transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(backbone, num_classes).to(device)
    train_labels = [lbl for _, lbl in train_samples]
    class_weights = compute_class_weights(train_labels, num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1.0
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_preds: list[int] = []
    best_targets: list[int] = []
    history = {"train_loss": [], "val_loss": [], "val_bal_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        scheduler.step()
        train_loss = running_loss / len(train_ds)

        model.eval()
        val_running_loss = 0.0
        preds, trues = [], []
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                logits = model(imgs)
                loss = criterion(logits, targets)
                val_running_loss += loss.item() * imgs.size(0)
                preds.extend(logits.argmax(dim=1).cpu().tolist())
                trues.extend(targets.cpu().tolist())

        val_loss = val_running_loss / len(val_ds)
        bal_acc = balanced_accuracy_score(trues, preds)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_bal_acc"].append(bal_acc)

        # Select best checkpoint by balanced accuracy, breaking ties with lower val loss
        if (bal_acc > best_score) or (np.isclose(bal_acc, best_score) and val_loss < best_loss):
            best_score = bal_acc
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_preds = preds
            best_targets = trues

    model.load_state_dict(best_state)
    return model, history, best_targets, best_preds


def save_plots(
    cm: np.ndarray,
    class_names: list[str],
    history: dict[str, list[float]],
    out_dir: Path,
) -> None:
    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="5-Fold CV Confusion Matrix",
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Training curves plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    epochs_range = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs_range, history["train_loss"], label="Train Loss")
    ax1.plot(epochs_range, history["val_loss"], label="Val Loss")
    ax1.set_title("Final Model Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(epochs_range, history["val_bal_acc"], label="Val Balanced Acc", color="green")
    ax2.set_title("Validation Balanced Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Balanced Accuracy")
    ax2.set_ylim(0.0, 1.05)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train Indian Rosewood leaf health classifier")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--backbone", choices=["resnet18", "mobilenet_v3_small"], default="resnet18")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    samples, class_names = discover_samples(args.data_dir)
    labels = [lbl for _, lbl in samples]
    counts = {class_names[i]: labels.count(i) for i in range(len(class_names))}
    print(f"Device: {device}")
    print(f"Dataset: {len(samples)} images -> {counts}")

    # Cap folds by minority class count
    min_count = min(counts.values())
    n_splits = min(args.folds, min_count)
    print(f"\nRunning {n_splits}-fold Stratified Cross-Validation ({args.backbone}, {args.epochs} epochs/fold)...")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
    oof_targets, oof_preds = [], []
    fold_bal_accs = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(samples, labels), start=1):
        train_split = [samples[i] for i in train_idx]
        val_split = [samples[i] for i in val_idx]
        _, _, trues, preds = train_one_split(
            train_split, val_split, len(class_names),
            args.backbone, args.epochs, args.batch_size, args.lr, device,
        )
        fold_bal = balanced_accuracy_score(trues, preds)
        fold_bal_accs.append(fold_bal)
        oof_targets.extend(trues)
        oof_preds.extend(preds)
        print(f"  Fold {fold_idx}/{n_splits}: balanced_acc = {fold_bal:.3f} (val={len(val_split)})")

    cm = confusion_matrix(oof_targets, oof_preds)
    oof_bal_acc = balanced_accuracy_score(oof_targets, oof_preds)
    oof_acc = np.mean(np.array(oof_targets) == np.array(oof_preds))
    report = classification_report(oof_targets, oof_preds, target_names=class_names, digits=3)

    print("\n=== Cross-Validation Out-of-Fold Results ===")
    print(f"Overall Accuracy:  {oof_acc:.3f}")
    print(f"Balanced Accuracy: {oof_bal_acc:.3f} (mean fold: {np.mean(fold_bal_accs):.3f} ± {np.std(fold_bal_accs):.3f})")
    print("Confusion Matrix (rows=true, cols=pred):")
    print(cm)
    print("\nClassification Report:")
    print(report)

    # Train final model on an 80/20 stratified split for early-stopping checkpoint
    print("Training final model on 80/20 stratified split...")
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    train_idx, val_idx = next(sss.split(samples, labels))
    final_train = [samples[i] for i in train_idx]
    final_val = [samples[i] for i in val_idx]

    final_model, history, _, _ = train_one_split(
        final_train, final_val, len(class_names),
        args.backbone, args.epochs, args.batch_size, args.lr, device,
    )

    checkpoint = {
        "model_state_dict": final_model.state_dict(),
        "class_names": class_names,
        "backbone": args.backbone,
        "img_size": 224,
        "imagenet_mean": IMAGENET_MEAN,
        "imagenet_std": IMAGENET_STD,
    }
    ckpt_path = args.out_dir / "best_model.pt"
    torch.save(checkpoint, ckpt_path)

    metrics = {
        "dataset_counts": counts,
        "backbone": args.backbone,
        "n_splits": n_splits,
        "oof_accuracy": float(oof_acc),
        "oof_balanced_accuracy": float(oof_bal_acc),
        "fold_balanced_accuracies": [float(x) for x in fold_bal_accs],
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    save_plots(cm, class_names, history, args.out_dir)

    print(f"\nSaved model checkpoint to {ckpt_path}")
    print(f"Saved metrics and plots to {args.out_dir}")


if __name__ == "__main__":
    main()
