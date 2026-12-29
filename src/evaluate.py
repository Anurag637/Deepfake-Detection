"""Evaluate a trained VeriLens timm checkpoint with real forensic metrics.

Outputs Accuracy, Precision, Recall, F1, ROC-AUC, Equal Error Rate (EER),
confusion matrix PNG, ROC curve PNG, and JSON report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import timm
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class EvalDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        return self.transform(rgb), label


def collect_samples(root: Path) -> list[tuple[Path, int]]:
    out: list[tuple[Path, int]] = []
    for name, val in (("real", 0), ("fake", 1)):
        for cand in (root / name, root / name.capitalize()):
            if cand.exists() and cand.is_dir():
                for p in cand.rglob("*"):
                    if p.suffix.lower() in IMAGE_EXTS:
                        out.append((p, val))
    return out


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained deepfake detection checkpoint.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=Path("eval_reports"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location=device)
    model_name = ckpt["model_name"]
    img_size = int(ckpt.get("img_size", 256))

    model = timm.create_model(model_name, pretrained=False, num_classes=1)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.12)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    samples = collect_samples(args.dataset)
    if not samples:
        raise FileNotFoundError(f"No real/fake images found in {args.dataset}")

    loader = DataLoader(EvalDataset(samples, tf), batch_size=args.batch_size, shuffle=False)
    y_true_list: list[int] = []
    y_prob_list: list[float] = []

    with torch.inference_mode():
        for imgs, labels in loader:
            logits = model(imgs.to(device))
            probs = torch.sigmoid(logits).view(-1).cpu().tolist()
            y_prob_list.extend(probs)
            y_true_list.extend(int(x) for x in labels.tolist())

    y_true = np.array(y_true_list)
    y_prob = np.array(y_prob_list)
    y_pred = (y_prob >= args.threshold).astype(int)

    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else 0.0
    eer = compute_eer(y_true, y_prob) if len(np.unique(y_true)) == 2 else 0.0
    cm = confusion_matrix(y_true, y_pred).tolist()

    report = {
        "model_name": model_name,
        "samples": len(y_true),
        "threshold": args.threshold,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(auc, 4),
        "eer": round(eer, 4),
        "confusion_matrix": cm,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ROC curve plot
    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        fig, ax = plt.subplots(figsize=(6, 5), dpi=130)
        ax.plot(fpr, tpr, color="#0ea5e9", linewidth=2, label=f"AUC = {auc:.4f} | EER = {eer:.4f}")
        ax.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve — {model_name}")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(args.output_dir / "roc_curve.png")
        plt.close(fig)

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(5, 4.5), dpi=130)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Real", "Fake"])
    ax.set_yticks([0, 1], labels=["Real", "Fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    for i in range(2):
        for j in range(2):
            if i < len(cm) and j < len(cm[i]):
                ax.text(j, i, str(cm[i][j]), ha="center", va="center", color="#0f172a", fontsize=12)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(args.output_dir / "confusion_matrix.png")
    plt.close(fig)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
