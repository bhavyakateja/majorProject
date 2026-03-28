"""
Training Runner for KrishiDrishti AI
Orchestrates dataset loading, model creation, and training pipeline
"""

import os
import sys
import json
import torch
import argparse
import time
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.vit_model import create_model
from training.dataset import PlantDiseaseDataset, create_dataloaders
from training.train import Trainer
from utils.config import Config


def get_device(preference: str = "auto") -> str:
    """Auto-detect best available device"""
    if preference == "auto":
        if torch.cuda.is_available():
            device = "cuda"
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = preference
    return device


def main():
    parser = argparse.ArgumentParser(description="Train KrishiDrishti AI Model")
    parser.add_argument("--stage", type=int, default=0, choices=[0, 1, 2],
                        help="Training stage: 0=both, 1=linear probing, 2=fine-tuning")
    parser.add_argument("--epochs1", type=int, default=None, help="Override stage 1 epochs")
    parser.add_argument("--epochs2", type=int, default=None, help="Override stage 2 epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu, mps")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--data-dir", type=str, default="data", help="Dataset root directory")
    args = parser.parse_args()

    print("=" * 70)
    print("  KrishiDrishti AI - Model Training")
    print("=" * 70)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ── Device ──────────────────────────────────────────────────────────
    device = get_device(args.device)
    print(f"  Device:  {device}")

    # ── Config ──────────────────────────────────────────────────────────
    config = Config()
    config.device = device
    config.num_workers = args.num_workers

    # Paths
    train_dir = os.path.join(args.data_dir, "train")
    val_dir   = os.path.join(args.data_dir, "val")
    test_dir  = os.path.join(args.data_dir, "test")

    for d in [train_dir, val_dir]:
        if not os.path.exists(d):
            print(f"\n  ERROR: Directory not found: {d}")
            print("  Run 'python prepare_dataset.py' first and add images.")
            return 1

    # ── Dataset ─────────────────────────────────────────────────────────
    print("\n[1/4] Loading datasets...")

    # Auto-detect number of classes from train directory
    class_dirs = sorted([
        d for d in os.listdir(train_dir)
        if os.path.isdir(os.path.join(train_dir, d))
    ])
    num_classes = len(class_dirs)
    config.num_classes = num_classes
    print(f"  Classes detected: {num_classes}")
    for i, c in enumerate(class_dirs):
        count = len([f for f in os.listdir(os.path.join(train_dir, c))
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        print(f"    {i:2d}. {c} ({count} images)")

    # Override batch size for CPU training (smaller batches for memory)
    if args.batch_size:
        config.batch_size = args.batch_size
    elif device == "cpu":
        config.batch_size = 8
    else:
        config.batch_size = 32

    if args.epochs1 is not None:
        config.epochs_stage1 = args.epochs1
    if args.epochs2 is not None:
        config.epochs_stage2 = args.epochs2
    if args.lr is not None:
        config.lr_stage1 = args.lr

    print(f"  Batch size: {config.batch_size}")
    print(f"  Image size: {config.image_size}")
    print(f"  Workers:    {config.num_workers}")

    # Create dataloaders
    train_loader, val_loader, test_loader, metadata = create_dataloaders(
        train_dir=train_dir,
        val_dir=val_dir,
        test_dir=test_dir,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        image_size=config.image_size,
        augment_train=True
    )

    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")
    if test_loader:
        print(f"  Test batches:  {len(test_loader)}")

    # Save class mapping
    os.makedirs("weights", exist_ok=True)
    class_mapping_path = os.path.join("weights", "class_mapping.json")
    with open(class_mapping_path, "w") as f:
        json.dump({
            "class_to_idx": metadata["class_to_idx"],
            "idx_to_class": metadata["idx_to_class"],
            "num_classes": metadata["num_classes"]
        }, f, indent=2)
    print(f"  Class mapping saved: {class_mapping_path}")

    # ── Model ───────────────────────────────────────────────────────────
    print("\n[2/4] Creating model...")
    model = create_model(
        model_name=config.model_name,
        num_classes=num_classes,
        pretrained=True,
        dropout_rate=config.dropout_rate
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model:      {config.model_name}")
    print(f"  Parameters: {total_params:,} total, {trainable_params:,} trainable")

    # ── Directories ─────────────────────────────────────────────────────
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs("weights", exist_ok=True)

    # ── Training ────────────────────────────────────────────────────────
    print("\n[3/4] Starting training...")
    print(f"  Stage 1 epochs: {config.epochs_stage1} (linear probing)")
    print(f"  Stage 2 epochs: {config.epochs_stage2} (fine-tuning)")
    print(f"  Early stopping patience: {config.early_stopping_patience}")
    print()

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device
    )

    start_time = time.time()

    if args.stage == 0:
        trainer.train()  # Both stages
    elif args.stage == 1:
        trainer.train_stage1()
    elif args.stage == 2:
        trainer.train_stage2()

    elapsed = time.time() - start_time

    # ── Summary ─────────────────────────────────────────────────────────
    print("\n[4/4] Training Complete!")
    print("=" * 70)
    print(f"  Duration:        {elapsed/3600:.2f} hours ({elapsed:.0f} seconds)")
    print(f"  Best Val Acc:    {trainer.best_val_acc:.2f}%")
    print(f"  Best Val Loss:   {trainer.best_val_loss:.4f}")
    print(f"  Checkpoints:     {config.checkpoint_dir}/")
    print(f"  Class mapping:   weights/class_mapping.json")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Start API:     uvicorn backend.main:app --reload")
    print("  2. Start UI:      streamlit run frontend/app.py")
    print("  3. Evaluate:      python training/evaluate.py")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
