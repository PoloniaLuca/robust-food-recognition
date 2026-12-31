import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.datasets import FoodDataset, get_transforms


@torch.no_grad()
def extract_split(model, loader, device, desc: str) -> tuple[np.ndarray, np.ndarray]:
    embs = []
    targets = []
    use_amp = device.type == "cuda"

    for imgs, class_ids, _ in tqdm(loader, desc=desc):
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            feats = model(imgs)  # (B, 768)
        feats = F.normalize(feats.float(), p=2, dim=1)
        embs.append(feats.cpu().numpy().astype(np.float16))
        targets.append(class_ids.numpy().astype(np.int64))

    return np.concatenate(embs, axis=0), np.concatenate(targets, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=str(PROJECT_ROOT / "data" / "my_food-101"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--out-name", type=str, default="dinov2_vitb14_raw.npz")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Carica DINOv2 ViT-B/14 pre-addestrato (nessun fine-tuning su food!)
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    model = model.to(device).eval()

    data_root = Path(args.data_root)
    splits_dir = PROJECT_ROOT / "splits"
    vocab_json = splits_dir / "ingredients_vocab.json"
    out_dir = PROJECT_ROOT / "outputs" / "task3" / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    tfm = get_transforms(is_train=False, img_size=224)
    pw = args.num_workers > 0

    results = {}
    for split_key, csv_name in [
        ("train10", "task3_10shot.csv"),
        ("test_deg", "test_degraded.csv"),
        ("test_clean", "test_clean.csv"),
    ]:
        ds = FoodDataset(splits_dir / csv_name, data_root, vocab_json, transform=tfm)
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=pw,
        )
        X, y = extract_split(model, loader, device, desc=f"DINOv2 [{split_key}]")
        results[f"X_{split_key}"] = X
        results[f"y_{split_key}"] = y
        print(f"  -> {split_key}: X={X.shape}, y={y.shape}")

    out_path = out_dir / args.out_name
    np.savez_compressed(out_path, **results)
    print(f"Salvato in: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()