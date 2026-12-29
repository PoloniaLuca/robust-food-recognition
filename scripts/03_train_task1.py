import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.datasets import FoodDataset, get_transforms, compute_ingr_pos_weight
from src.models import FoodClassifier
from src.metrics import compute_single_label_metrics, compute_multi_label_metrics


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    task: str,
    criterion_food,
    criterion_ingr,
    lambda_ingr: float,
    is_train: bool,
):
    model.train(is_train)
    total_loss = 0.0
    all_logits_food, all_targets_food = [], []
    all_logits_ingr, all_targets_ingr = [], []

    use_amp = device.type == "cuda"

    for imgs, class_ids, ingr_vecs in tqdm(loader, leave=False, desc="Train" if is_train else "Eval"):
        imgs = imgs.to(device, non_blocking=True)
        class_ids = class_ids.to(device, non_blocking=True)
        ingr_vecs = ingr_vecs.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(imgs)
                loss = 0.0
                if task in ("single", "multitask"):
                    loss_f = criterion_food(out["logits_food"], class_ids)
                    loss = loss + loss_f
                if task in ("multi", "multitask"):
                    loss_i = criterion_ingr(out["logits_ingr"], ingr_vecs)
                    loss = loss + (lambda_ingr * loss_i if task == "multitask" else loss_i)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += float(loss.item()) * imgs.size(0)
        if "logits_food" in out:
            all_logits_food.append(out["logits_food"].detach().cpu().numpy())
            all_targets_food.append(class_ids.detach().cpu().numpy())
        if "logits_ingr" in out:
            all_logits_ingr.append(out["logits_ingr"].detach().cpu().numpy())
            all_targets_ingr.append(ingr_vecs.detach().cpu().numpy())

    n = len(loader.dataset)
    metrics = {"loss": total_loss / n}
    raw_outputs = {}

    if all_logits_food:
        lf = np.concatenate(all_logits_food, axis=0)
        tf = np.concatenate(all_targets_food, axis=0)
        metrics.update({f"food_{k}": v for k, v in compute_single_label_metrics(lf, tf).items()})
        raw_outputs["logits_food"] = lf
        raw_outputs["targets_food"] = tf

    if all_logits_ingr:
        li = np.concatenate(all_logits_ingr, axis=0)
        ti = np.concatenate(all_targets_ingr, axis=0)
        metrics.update({f"ingr_{k}": v for k, v in compute_multi_label_metrics(li, ti).items()})
        raw_outputs["logits_ingr"] = li
        raw_outputs["targets_ingr"] = ti

    return metrics, raw_outputs


def plot_curves(history: list[dict], out_dir: Path, task: str):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [h["train"]["loss"] for h in history], label="Train Loss")
    axes[0].plot(epochs, [h["val"]["loss"] for h in history], label="Val Loss")
    axes[0].set_title("Learning Curve - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    key = "food_top1_acc" if task in ("single", "multitask") else "ingr_mAP"
    label_metric = "Top-1 Accuracy" if task in ("single", "multitask") else "mAP"
    axes[1].plot(epochs, [h["train"][key] for h in history], label=f"Train {label_metric}")
    axes[1].plot(epochs, [h["val"][key] for h in history], label=f"Val {label_metric}")
    axes[1].set_title(f"Learning Curve - {label_metric}")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "learning_curves.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="resnet50",
                        choices=["resnet50", "convnext_tiny", "efficientnet_b2", "mobilenet_v3_large"])
    parser.add_argument("--task", type=str, default="single",
                        choices=["single", "multi", "multitask"])
    parser.add_argument("--freeze", action="store_true", help="Congela il backbone (Feature Extractor)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lambda-ingr", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--data-root", type=str, default=str(PROJECT_ROOT / "data" / "my_food-101"))
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    data_root = Path(args.data_root)
    splits_dir = PROJECT_ROOT / "splits"
    vocab_json = splits_dir / "ingredients_vocab.json"

    mode_str = "frozen" if args.freeze else "finetune"
    run_name = args.run_name or f"{args.arch}_{args.task}_{mode_str}"
    out_dir = PROJECT_ROOT / "outputs" / "task1" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = FoodDataset(splits_dir / "train.csv", data_root, vocab_json, transform=get_transforms(True))
    val_ds = FoodDataset(splits_dir / "val.csv", data_root, vocab_json, transform=get_transforms(False))
    test_ds = FoodDataset(splits_dir / "test_clean.csv", data_root, vocab_json, transform=get_transforms(False))

    pw = args.num_workers > 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, persistent_workers=pw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True, persistent_workers=pw)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True, persistent_workers=pw)

    model = FoodClassifier(
        arch=args.arch,
        task=args.task,
        num_classes=len(train_ds.classes),
        num_ingredients=len(train_ds.vocab),
        freeze_backbone=args.freeze,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Modello: {args.arch} | Task: {args.task} | Parametri totali: {total_params:,} | Trainabili: {trainable_params:,}")

    # Differential Learning Rate (Cap. 6.15.2)
    param_groups = []
    if not args.freeze:
        param_groups.append({"params": model.backbone.parameters(), "lr": args.lr_backbone})
    head_params = []
    if hasattr(model, "head_food"):
        head_params += list(model.head_food.parameters())
    if hasattr(model, "head_ingr"):
        head_params += list(model.head_ingr.parameters())
    param_groups.append({"params": head_params, "lr": args.lr_head})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    criterion_food = nn.CrossEntropyLoss(label_smoothing=0.1)
    pos_weight = compute_ingr_pos_weight(splits_dir / "train.csv", vocab_json).to(device)
    criterion_ingr = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    monitor_key = "food_top1_acc" if args.task in ("single", "multitask") else "ingr_mAP"
    best_val_score = -1.0
    no_improve = 0
    history = []
    ckpt_path = out_dir / "best_model.pt"

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_m, _ = run_epoch(model, train_loader, optimizer, scaler, device,
                            args.task, criterion_food, criterion_ingr, args.lambda_ingr, is_train=True)
        val_m, _ = run_epoch(model, val_loader, None, None, device,
                             args.task, criterion_food, criterion_ingr, args.lambda_ingr, is_train=False)
        scheduler.step()

        history.append({"epoch": epoch, "train": tr_m, "val": val_m})
        print(f"Epoch {epoch:02d}/{args.epochs} | Train: {tr_m} | Val: {val_m}")

        if val_m[monitor_key] > best_val_score:
            best_val_score = val_m[monitor_key]
            no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "best_val_score": best_val_score,
                "epoch": epoch,
            }, ckpt_path)
            print(f"  -> Nuovo best model salvato ({monitor_key}={best_val_score:.4f})")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping attivato all'epoca {epoch} (patience={args.patience}).")
                break

    elapsed = time.time() - t0
    plot_curves(history, out_dir, args.task)

    # Valutazione finale UNA SOLA VOLTA sul Test Set pulito (Cap. 6.13.3)
    print("\n=== VALUTAZIONE FINALE SU TEST_CLEAN (best checkpoint) ===")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_m, test_raw = run_epoch(model, test_loader, None, None, device,
                                 args.task, criterion_food, criterion_ingr, args.lambda_ingr, is_train=False)
    print(f"Test Clean Metrics: {test_m}")

    np.savez_compressed(out_dir / "test_clean_outputs.npz", **test_raw)
    summary = {
        "run_name": run_name,
        "args": vars(args),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "train_time_sec": elapsed,
        "best_epoch": ckpt["epoch"],
        "best_val_score": best_val_score,
        "test_clean_metrics": test_m,
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Salvato tutto in {out_dir}")


if __name__ == "__main__":
    main()