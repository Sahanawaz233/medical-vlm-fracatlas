#!/usr/bin/env python3
"""
FracAtlas Visual Fracture Classifier Training Pipeline
======================================================
Trains a DenseNet-121 musculoskeletal radiograph fracture detector on
data/processed/train.json with validation checkpointing on val.json and
held-out evaluation on test.json.

Saves best weights to models/fracture_classifier.pt.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

PROJECT_DIR = Path(__file__).resolve().parent.parent


class FracAtlasDataset(Dataset):
    """Dataset wrapper loading unique radiograph paths and fracture labels."""

    def __init__(self, json_path, transform=None):
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        # Deduplicate by image path if multiple conversations exist per image
        seen = set()
        self.samples = []
        for item in raw:
            img_rel = item["image"]
            if img_rel in seen:
                continue
            full_path = PROJECT_DIR / img_rel
            if full_path.exists():
                seen.add(img_rel)
                self.samples.append((str(full_path), 1 if item.get("is_fractured") else 0))

        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32)


def build_classifier(pretrained=True):
    """Create DenseNet-121 binary fracture classifier."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.25),
        nn.Linear(in_features, 1)
    )
    return model


def evaluate_loader(model, loader, device, threshold=0.5):
    """Compute loss and diagnostic classification metrics."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    tp = fp = tn = fn = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)

            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).long()
            targets = labels.long()

            tp += int(((preds == 1) & (targets == 1)).sum().item())
            tn += int(((preds == 0) & (targets == 0)).sum().item())
            fp += int(((preds == 1) & (targets == 0)).sum().item())
            fn += int(((preds == 0) & (targets == 1)).sum().item())

    total = max(1, tp + tn + fp + fn)
    acc = (tp + tn) / total
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0

    return {
        "loss": total_loss / total,
        "accuracy": acc,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1": f1,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "total": total,
    }


def main():
    parser = argparse.ArgumentParser(description="Train FracAtlas DenseNet-121 Fracture Classifier")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--img_size", type=int, default=320)
    parser.add_argument("--output", type=str, default="models/fracture_classifier.pt")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Classifier] Training DenseNet-121 on {device} (img_size={args.img_size}, epochs={args.epochs})")

    train_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = FracAtlasDataset(PROJECT_DIR / "data/processed/train.json", transform=train_tf)
    val_ds = FracAtlasDataset(PROJECT_DIR / "data/processed/val.json", transform=eval_tf)
    test_ds = FracAtlasDataset(PROJECT_DIR / "data/processed/test.json", transform=eval_tf)

    print(f"[Data] Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_classifier(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=(device == "cuda"))

    output_path = PROJECT_DIR / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', enabled=(device == "cuda")):
                logits = model(images).squeeze(1)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, len(train_ds))
        val_metrics = evaluate_loader(model, val_loader, device)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | TrainLoss={train_loss:.4f} | "
            f"ValAcc={val_metrics['accuracy']*100:.1f}% | ValSens={val_metrics['sensitivity']*100:.1f}% | "
            f"ValSpec={val_metrics['specificity']*100:.1f}% | ValF1={val_metrics['f1']*100:.1f}%"
        )

        score = (val_metrics["f1"] + val_metrics["accuracy"]) / 2.0
        if score > best_f1:
            best_f1 = score
            best_epoch = epoch
            torch.save({
                "arch": "densenet121",
                "img_size": args.img_size,
                "state_dict": model.state_dict(),
                "val_metrics": val_metrics,
                "best_epoch": best_epoch,
            }, output_path)

    elapsed = time.time() - start_time
    print(f"\n[Training Complete] Best checkpoint from epoch {best_epoch} saved to {output_path} in {elapsed:.1f}s")

    # Evaluate best checkpoint on held-out test set
    ckpt = torch.load(output_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_metrics = evaluate_loader(model, test_loader, device)

    print("\n" + "=" * 65)
    print("  HELD-OUT TEST SET EVALUATION (126 Radiographs)")
    print("=" * 65)
    print(f"  Accuracy    : {test_metrics['accuracy']*100:.2f}%")
    print(f"  Sensitivity : {test_metrics['sensitivity']*100:.2f}%")
    print(f"  Specificity : {test_metrics['specificity']*100:.2f}%")
    print(f"  Precision   : {test_metrics['precision']*100:.2f}%")
    print(f"  F1-Score    : {test_metrics['f1']*100:.2f}%")
    print(f"  Confusion   : TP={test_metrics['tp']} FP={test_metrics['fp']} TN={test_metrics['tn']} FN={test_metrics['fn']}")
    print("=" * 65)

    # Persist test metrics alongside checkpoint
    ckpt["test_metrics"] = test_metrics
    torch.save(ckpt, output_path)


if __name__ == "__main__":
    main()
