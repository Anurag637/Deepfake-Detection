"""Fine-tune a modern vision backbone (timm) for binary deepfake detection.

Expected dataset structure:
    dataset/
      train/
        real/   (*.jpg, *.png, *.webp)
        fake/   (*.jpg, *.png, *.webp)
      val/      (optional — auto-splits 80/20 from dataset/real & dataset/fake if absent)
        real/
        fake/

Example:
    python src/train.py --dataset ./dataset --model efficientnet_b2 --epochs 12 --batch-size 32
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class RandomJPEGCompression:
    """Simulate social-media re-compression so detectors stay robust outside lab conditions."""

    def __init__(self, p: float = 0.4, q_min: int = 45, q_max: int = 92) -> None:
        self.p = p
        self.q_min = q_min
        self.q_max = q_max

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=random.randint(self.q_min, self.q_max))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomGaussianBlur:
    def __init__(self, p: float = 0.25) -> None:
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.4)))


class DeepfakeDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform=None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        if self.transform:
            rgb = self.transform(rgb)
        return rgb, torch.tensor(label, dtype=torch.float32)


def _collect_folder(root: Path) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for label_name, label_val in (("real", 0), ("fake", 1)):
        for candidate in (root / label_name, root / label_name.capitalize()):
            if candidate.exists() and candidate.is_dir():
                for p in candidate.rglob("*"):
                    if p.suffix.lower() in IMAGE_EXTS:
                        samples.append((p, label_val))
    return samples


def load_splits(dataset_dir: Path, val_split: float, seed: int):
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    if train_dir.exists() and val_dir.exists():
        return _collect_folder(train_dir), _collect_folder(val_dir)
    all_samples = _collect_folder(dataset_dir)
    if not all_samples:
        raise FileNotFoundError(
            f"No real/fake images found in {dataset_dir}. Create real/ and fake/ subfolders."
        )
    labels = [y for _, y in all_samples]
    train_s, val_s = train_test_split(
        all_samples, test_size=val_split, stratify=labels, random_state=seed
    )
    return train_s, val_s


def build_transforms(img_size: int):
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            RandomJPEGCompression(p=0.4),
            RandomGaussianBlur(p=0.25),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15, hue=0.04),
            transforms.ToTensor(),
            norm,
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.12)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            norm,
        ]
    )
    return train_tf, val_tf


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a timm backbone for deepfake detection.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=str,
        default="efficientnet_b2",
        help="Any timm architecture (e.g. efficientnet_b2, convnext_small, resnet50, xception, vit_small_patch16_224)",
    )
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_samples, val_samples = load_splits(args.dataset, args.val_split, args.seed)
    print(f"Device: {device} | Train: {len(train_samples)} | Val: {len(val_samples)} | Model: {args.model}")

    train_tf, val_tf = build_transforms(args.img_size)
    train_loader = DataLoader(
        DeepfakeDataset(train_samples, train_tf),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        DeepfakeDataset(val_samples, val_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = timm.create_model(args.model, pretrained=True, num_classes=1, drop_rate=0.2).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_loss = float("inf")
    stale_epochs = 0
    history: list[dict[str, float]] = []
    ckpt_path = args.output_dir / f"best_{args.model}.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(imgs)
                # Mild label smoothing (0.05) improves calibration
                smooth_labels = labels * 0.95 + 0.025
                loss = criterion(logits, smooth_labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.item()) * imgs.size(0)
        scheduler.step()
        train_loss = train_loss_sum / max(1, len(train_samples))

        model.eval()
        val_loss_sum = 0.0
        correct = 0
        with torch.inference_mode():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True).unsqueeze(1)
                logits = model(imgs)
                loss = criterion(logits, labels)
                val_loss_sum += float(loss.item()) * imgs.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                correct += int((preds == labels).sum().item())
        val_loss = val_loss_sum / max(1, len(val_samples))
        val_acc = correct / max(1, len(val_samples))
        dt = time.perf_counter() - t0
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | {dt:.1f}s"
        )
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc}
        )

        if val_loss < best_loss:
            best_loss = val_loss
            stale_epochs = 0
            torch.save(
                {
                    "model_name": args.model,
                    "img_size": args.img_size,
                    "state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                },
                ckpt_path,
            )
            print(f"  ↳ Saved new best checkpoint to {ckpt_path}")
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    hist_path = args.output_dir / f"history_{args.model}.json"
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training finished. History saved to {hist_path}")


if __name__ == "__main__":
    main()
