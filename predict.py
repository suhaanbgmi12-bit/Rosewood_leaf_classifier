"""Run inference on Indian Rosewood leaf images using a trained checkpoint."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from train import IMAGE_EXTENSIONS, build_model, get_device


def load_checkpoint(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    class_names = ckpt["class_names"]
    backbone = ckpt["backbone"]
    img_size = ckpt["img_size"]

    model = build_model(backbone, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["imagenet_mean"], ckpt["imagenet_std"]),
    ])
    return model, class_names, tf


def predict_image(model, img_path: Path, class_names: list[str], tf, device: torch.device):
    with Image.open(img_path) as img:
        tensor = tf(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1).squeeze(0).cpu().tolist()
    best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    return class_names[best_idx], probs


def main():
    parser = argparse.ArgumentParser(description="Predict healthy vs unhealthy Indian Rosewood leaves")
    parser.add_argument("input_path", type=Path, help="Path to an image file or directory of images")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/best_model.pt"))
    args = parser.parse_args()

    device = get_device()
    model, class_names, tf = load_checkpoint(args.checkpoint, device)

    if args.input_path.is_dir():
        paths = sorted([p for p in args.input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])
    else:
        paths = [args.input_path]

    if not paths:
        raise ValueError(f"No valid images found at {args.input_path}")

    for p in paths:
        pred, probs = predict_image(model, p, class_names, tf, device)
        prob_str = ", ".join(f"{name}: {prob:.1%}" for name, prob in zip(class_names, probs))
        print(f"{p.name}: {pred} ({prob_str})")


if __name__ == "__main__":
    main()
